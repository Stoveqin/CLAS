"""Anomaly generation: the main branch of the pipeline.

For a source normal image and one anomaly type this module:

1. samples an editing instruction from the prompt library (filling ``{color}`` /
   ``{count}`` placeholders);
2. calls the instruction-following editor (Eq. 1);
3. hands the candidate to the VLM judge and regenerates on failure, up to
   ``K`` extra attempts (Eq. 2);
4. writes the accepted image plus a JSONL record holding the prompt, the judge
   verdict and per-attempt timings.

Records are what the mask builder and the evaluation consume, so the schema is
stable and versioned.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..config import CLASConfig
from ..prompts.library import PromptLibrary
from ..quality.judge import QualityJudge
from ..quality.retry import RetryOutcome, run_with_retry
from ..utils.image import load_rgb
from ..utils.io import append_jsonl, ensure_dir, safe_name
from ..utils.log import detail, info, warn, error
from .dataset import TaskDir
from .editor import InstructionEditor

RECORD_VERSION = 1


@dataclass
class SampleRecord:
    """One generated sample and its provenance."""

    dataset: str
    scene: str
    task_dir: str
    anomaly_type: str
    constraint: Optional[str]
    source: str
    output: str
    prompt: str
    anomaly_desc: str
    normal_desc: str
    passed: bool
    attempts: int
    judge: Optional[Dict] = None
    geometry: Optional[Dict] = None
    record_version: int = RECORD_VERSION

    def to_dict(self) -> Dict[str, object]:
        return {
            "record_version": self.record_version,
            "dataset": self.dataset,
            "scene": self.scene,
            "task_dir": self.task_dir,
            "anomaly_type": self.anomaly_type,
            "constraint": self.constraint,
            "source": self.source,
            "output": self.output,
            "prompt": self.prompt,
            "anomaly_desc": self.anomaly_desc,
            "normal_desc": self.normal_desc,
            "passed": self.passed,
            "attempts": self.attempts,
            "judge": self.judge,
            "geometry": self.geometry,
        }


class AnomalyGenerator:
    """Generates anomalous images and their provenance records."""

    def __init__(
        self,
        config: CLASConfig,
        library: PromptLibrary,
        *,
        editor: Optional[InstructionEditor] = None,
        judge: Optional[QualityJudge] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.config = config
        self.library = library
        self.editor = editor or InstructionEditor(config.edit)
        self.judge = judge or QualityJudge(config.judge)
        self.rng = rng or random.Random(config.generation.seed)

    # -- single sample -----------------------------------------------------
    def generate_one(
        self,
        source_path: str | Path,
        task: TaskDir,
        anomaly_type: str,
        index: int,
        *,
        out_dir: str | Path,
        use_judge: bool = True,
    ) -> Optional[SampleRecord]:
        """Generate one sample for ``anomaly_type`` and write it to ``out_dir``."""
        source_path = Path(source_path)
        spec = self.library.spec(task.scene, anomaly_type)
        prompt = spec.render(rng=self.rng, language=self.library.language)

        stem = source_path.stem
        out_path = Path(out_dir) / f"{stem}_v{index}.png"
        gen_cfg = self.config.generation

        if out_path.exists() and not gen_cfg.force:
            detail(f"skip existing {out_path.name}")
            return None

        ensure_dir(out_dir)
        label = f"{task.scene}/{anomaly_type}/{stem}_v{index}"

        source_image = load_rgb(source_path)

        def _generate():
            result = self.editor.edit(
                source_image, prompt,
                max_side=gen_cfg.max_side, quality=gen_cfg.jpeg_quality,
            )
            if not result.ok:
                warn(f"{label}: {result.error}")
            return result.image

        def _judge(image):
            return self.judge.check_anomaly(
                source_image, image,
                scene=task.scene,
                normal_desc=self.library.normal_desc(task.scene),
                anomaly_desc=spec.anomaly_desc,
            )

        outcome: RetryOutcome = run_with_retry(
            _generate,
            _judge if use_judge else None,
            max_attempts=gen_cfg.n_attempts(judge_enabled=use_judge),
            keep_failures=True,
            label=label,
        )

        if outcome.image is None:
            error(f"{label}: no image produced ({'; '.join(outcome.errors) or 'unknown'})")
            return None

        outcome.image.save(out_path)
        record = SampleRecord(
            dataset=self.library.dataset,
            scene=task.scene,
            task_dir=task.name,
            anomaly_type=anomaly_type,
            constraint=spec.constraint,
            source=str(source_path),
            output=str(out_path),
            prompt=prompt,
            anomaly_desc=spec.anomaly_desc,
            normal_desc=self.library.normal_desc(task.scene),
            passed=outcome.passed,
            attempts=outcome.attempts,
            judge=outcome.verdict.to_dict() if outcome.verdict else None,
            geometry={"width": outcome.image.width, "height": outcome.image.height},
        )
        info(f"{label}: saved ({'pass' if outcome.passed else 'fail'}, "
             f"{outcome.attempts} attempt(s))")
        return record

    # -- a whole anomaly type ---------------------------------------------
    def generate_type(
        self,
        task: TaskDir,
        anomaly_type: str,
        *,
        max_images: Optional[int] = None,
        start_at: int = 0,
        samples_per_image: Optional[int] = None,
        use_judge: bool = True,
        metadata_path: Optional[str | Path] = None,
    ) -> List[SampleRecord]:
        """Generate every requested sample of one anomaly type."""
        images = task.images()
        if start_at:
            images = images[start_at:]
        if max_images is not None:
            images = images[:max_images]
        per_image = samples_per_image or self.config.generation.samples_per_image
        out_dir = Path(self.config.output_root) / safe_name(task.name) / safe_name(anomaly_type)
        meta = metadata_path or (Path(self.config.output_root) / safe_name(task.name)
                                 / "metadata.jsonl")

        records: List[SampleRecord] = []
        for position, image_path in enumerate(images, start=1):
            for index in range(per_image):
                record = self.generate_one(
                    image_path, task, anomaly_type, index,
                    out_dir=out_dir, use_judge=use_judge,
                )
                if record is not None:
                    records.append(record)
                    append_jsonl(meta, record.to_dict())
            info(f"[{position}/{len(images)}] {task.name}/{anomaly_type}")
        return records

    # -- a whole task directory -------------------------------------------
    def generate_task(
        self,
        task: TaskDir,
        *,
        anomaly_types: Optional[Sequence[str]] = None,
        samples_per_image: Optional[int] = None,
        max_images: Optional[int] = None,
        use_judge: bool = True,
        cycle_types: bool = True,
    ) -> Dict[str, int]:
        """Generate anomalies for every type of one task directory.

        Returns a mapping ``anomaly_type -> number of accepted samples``.
        """
        available = self.library.types(task.scene)
        wanted = list(anomaly_types) if anomaly_types else available
        missing = [t for t in wanted if t not in available]
        if missing:
            warn(f"{task.name}: skipping unknown anomaly types {missing}")
        wanted = [t for t in wanted if t in available]

        per_image = samples_per_image or self.config.generation.samples_per_image
        summary: Dict[str, int] = {}
        for anomaly_type in wanted:
            records = self.generate_type(
                task, anomaly_type,
                max_images=max_images,
                samples_per_image=per_image,
                use_judge=use_judge,
            )
            summary[anomaly_type] = sum(1 for r in records if r.passed)
        return summary


__all__ = ["RECORD_VERSION", "SampleRecord", "AnomalyGenerator"]
