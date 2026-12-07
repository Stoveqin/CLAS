"""Normal-sample generation branch.

Produces logically *valid* variants of source scenes. These are used two ways in
the paper: as extra negative training data ("training enrichment"), and as the
source images from which the anomaly branch is then derived.

The difference from the anomaly branch is entirely in the prompt and in the
judging criteria — the transport, retry policy and record schema are shared.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

from ..config import CLASConfig
from ..prompts.library import PromptLibrary
from ..quality.judge import QualityJudge
from ..quality.retry import RetryOutcome, run_with_retry
from ..utils.image import load_rgb
from ..utils.io import append_jsonl, ensure_dir, safe_name
from ..utils.log import error, info, warn
from .anomaly import SampleRecord
from .dataset import TaskDir
from .editor import InstructionEditor
from .prompts import build_normal_prompt


class NormalGenerator:
    """Generates normal variants of a scene."""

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

    def generate_one(
        self,
        source_path: str | Path,
        task: TaskDir,
        index: int,
        *,
        out_dir: str | Path,
        use_judge: bool = True,
    ) -> Optional[SampleRecord]:
        source_path = Path(source_path)
        gen_cfg = self.config.generation
        normal_desc = self.library.normal_desc(task.scene)
        prompt = build_normal_prompt(
            scene=task.scene,
            normal_desc=normal_desc,
            variation_mode=gen_cfg.normal_variation,
            dataset=self.library.dataset,
            condition=task.condition,
            rng=self.rng,
        )

        stem = source_path.stem
        out_path = Path(out_dir) / f"{stem}_normal_v{index}.png"
        if out_path.exists() and not gen_cfg.force:
            return None

        ensure_dir(out_dir)
        label = f"{task.scene}/normal/{stem}_v{index}"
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
            return self.judge.check_normal(
                source_image, image, scene=task.scene, normal_desc=normal_desc
            )

        outcome: RetryOutcome = run_with_retry(
            _generate,
            _judge if use_judge else None,
            max_attempts=gen_cfg.n_attempts(judge_enabled=use_judge),
            keep_failures=True,
            label=label,
        )

        if outcome.image is None:
            error(f"{label}: no image produced")
            return None

        outcome.image.save(out_path)
        record = SampleRecord(
            dataset=self.library.dataset,
            scene=task.scene,
            task_dir=task.name,
            anomaly_type="normal",
            constraint=None,
            source=str(source_path),
            output=str(out_path),
            prompt=prompt,
            anomaly_desc="",
            normal_desc=normal_desc,
            passed=outcome.passed,
            attempts=outcome.attempts,
            judge=outcome.verdict.to_dict() if outcome.verdict else None,
            geometry={"width": outcome.image.width, "height": outcome.image.height},
        )
        info(f"{label}: saved ({'pass' if outcome.passed else 'fail'})")
        return record

    def generate_task(
        self,
        task: TaskDir,
        *,
        max_images: Optional[int] = None,
        start_at: int = 0,
        samples_per_image: Optional[int] = None,
        use_judge: bool = True,
    ) -> List[SampleRecord]:
        images = task.images()
        if start_at:
            images = images[start_at:]
        if max_images is not None:
            images = images[:max_images]
        per_image = samples_per_image or self.config.generation.samples_per_image
        out_dir = Path(self.config.output_root) / safe_name(task.name)
        meta = Path(self.config.output_root) / safe_name(task.name) / "metadata_normal.jsonl"

        records: List[SampleRecord] = []
        for position, image_path in enumerate(images, start=1):
            for index in range(per_image):
                record = self.generate_one(
                    image_path, task, index, out_dir=out_dir, use_judge=use_judge
                )
                if record is not None:
                    records.append(record)
                    append_jsonl(meta, record.to_dict())
            info(f"[{position}/{len(images)}] {task.name} normal")
        return records


__all__ = ["NormalGenerator"]
