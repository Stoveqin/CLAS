"""``clas ablate`` -- run one ablation arm over a matched case set.

Three arms share the same matched cases, so only the factor under test differs:

======  =====================================================================
arm     configuration
======  =====================================================================
full    original prompt, VLM judge, bounded retry (K = 2)
noneg   negative-constraint clauses removed, otherwise identical
noqc    original prompt, single attempt, no judge
======  =====================================================================

A *case* is one JSON object with at least ``case_id``, ``dataset``, ``category``
(equivalently ``scene``), ``anomaly_type``, ``source`` and ``prompt``. Cases are
matched because all three arms must run on the same source images and the same
intended anomaly; otherwise the paired tests are meaningless.

Records are appended to ``records/{arm}.jsonl`` and are resumable: a case already
saved by that arm is skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from ..config import load_config
from ..generation.dataset import TaskDir
from ..generation.editor import InstructionEditor
from ..prompts.negative import strip_negative
from ..quality.judge import QualityJudge
from ..quality.retry import run_with_retry
from ..utils.image import load_rgb
from ..utils.io import append_jsonl, load_jsonl, safe_name
from ..utils.log import error, info, section, warn

ARMS = {
    "full": {"max_attempts": 3, "use_judge": True, "strip": False},
    "noneg": {"max_attempts": 3, "use_judge": True, "strip": True},
    "noqc": {"max_attempts": 1, "use_judge": False, "strip": False},
}

_LOCK = threading.Lock()


def load_cases(path: str | Path) -> List[Dict]:
    """Load and normalise cases from JSONL or JSON."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        cases = load_jsonl(path)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases = payload if isinstance(payload, list) else payload.get("cases", [])
    normalised = []
    for case in cases:
        if not case.get("case_id"):
            raise ValueError(f"case without case_id: {str(case)[:120]}")
        case.setdefault("scene", case.get("category", ""))
        case.setdefault("category", case.get("scene", ""))
        normalised.append(case)
    return normalised


def _task_for(case: Dict, config) -> TaskDir:
    scene = str(case.get("scene") or case.get("category") or "")
    task_dir = str(case.get("task_dir") or scene)
    from ..generation.dataset import split_condition

    base, condition = split_condition(task_dir)
    return TaskDir(name=task_dir, scene=base or scene, condition=condition,
                   root=Path(config.normal_root))


def run_case(case: Dict, arm: str, config, out_root: Path,
             editor: InstructionEditor, judge: QualityJudge,
             rng: random.Random) -> Dict:
    """Execute one (case, arm) unit and return its record."""
    settings = ARMS[arm]
    case_id = case["case_id"]
    prompt = case["prompt"]
    stripped_info = None
    if settings["strip"]:
        result = strip_negative(prompt)
        prompt = result.stripped or prompt
        stripped_info = {"stripped_prompt": prompt, "removed_clauses": result.removed}

    scene = str(case.get("scene") or case.get("category") or "")
    dataset = str(case.get("dataset") or "")
    anomaly_type = str(case.get("anomaly_type") or "")
    constraint = case.get("constraint")

    out_dir = out_root / "outputs" / arm / safe_name(dataset) / safe_name(scene) / safe_name(anomaly_type)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{case_id}.png"

    record: Dict = {
        "case_id": case_id, "arm": arm, "dataset": dataset,
        "scene": scene, "category": scene, "anomaly_type": anomaly_type,
        "constraint": constraint, "source": case.get("source"),
        "prompt": prompt, "orig_prompt": case["prompt"],
        "base_image": case.get("base_image"), "base_mask": case.get("base_mask"),
        "output": str(out_path), "attempts": [],
    }
    if stripped_info:
        record.update(stripped_info)

    source = case.get("source")
    if not source or not Path(source).exists():
        record["saved"] = False
        record["error"] = "missing source image"
        return record

    source_image = load_rgb(source)
    normal_desc = str(case.get("normal_desc") or "")
    anomaly_desc = str(case.get("anomaly_desc") or anomaly_type)

    def _generate():
        result = editor.edit(
            source_image, prompt,
            max_side=config.generation.max_side,
            quality=config.generation.jpeg_quality,
        )
        if not result.ok:
            warn(f"{case_id}: {result.error}")
        return result.image

    def _judge(image):
        return judge.check_anomaly(
            source_image, image,
            scene=scene, normal_desc=normal_desc, anomaly_desc=anomaly_desc,
        )

    started = time.perf_counter()
    outcome = run_with_retry(
        _generate,
        _judge if settings["use_judge"] else None,
        max_attempts=settings["max_attempts"],
        keep_failures=True,
        label=f"{arm}/{case_id}",
    )
    elapsed = time.perf_counter() - started

    record["t_case_s"] = round(elapsed, 2)
    record["attempts"] = [
        {"attempt": index + 1, "pass": verdict.passed,
         "judge_latency_s": round(verdict.latency_s, 2),
         "criteria": verdict.criteria}
        for index, verdict in enumerate(outcome.history)
    ]
    record["n_attempts"] = max(1, outcome.attempts)
    record["passed"] = bool(outcome.passed)
    if outcome.verdict is not None:
        record["judge"] = outcome.verdict.to_dict()

    if outcome.image is not None:
        outcome.image.save(out_path)
        record["saved"] = True
        record["gen_size"] = list(outcome.image.size)
    else:
        record["saved"] = False
    return record


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cases = load_cases(args.cases)
    datasets = {item.strip() for item in (args.datasets or "").split(",") if item.strip()}
    if datasets:
        cases = [case for case in cases if case.get("dataset") in datasets]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        error("no cases to run")
        return 1

    out_root = Path(args.out_root)
    records_dir = out_root / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    record_path = records_dir / f"{args.arm}.jsonl"

    done = {row["case_id"] for row in load_jsonl(record_path) if row.get("saved")}
    pending = [case for case in cases if case["case_id"] not in done]

    section(f"ablation arm={args.arm}  cases={len(cases)}  pending={len(pending)} "
            f"workers={args.workers}")
    if not pending:
        info("nothing to do; all cases already have a saved output")
        return 0

    editor = InstructionEditor(config.edit)
    judge = QualityJudge(config.judge)
    rng = random.Random(config.generation.seed)

    completed = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(run_case, case, args.arm, config, out_root,
                        editor, judge, rng): case
            for case in pending
        }
        for future in as_completed(futures):
            case = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001 - keep the run alive
                error(f"{case['case_id']}: {exc}")
                continue
            with _LOCK:
                append_jsonl(record_path, record)
            completed += 1
            info(f"[{completed}/{len(pending)}] {record['case_id']} "
                 f"pass={record.get('passed')} attempts={record.get('n_attempts')} "
                 f"t={record.get('t_case_s')}s ({time.time() - started:.0f}s elapsed)")

    info(f"done arm={args.arm} in {time.time() - started:.0f}s -> {record_path}")
    return 0


__all__ = ["ARMS", "load_cases", "run_case", "run"]
