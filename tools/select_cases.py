"""Build the matched case set used by the ablation.

All three arms must run on the *same* source images with the *same* intended
anomaly, so cases are drawn from samples that already exist (image + mask) and
are balanced across categories and constraint buckets. Drawing from existing
samples costs no API calls and gives the ablation a common baseline.

Usage::

    python tools/select_cases.py --records outputs/loco/metadata.jsonl \\
                                 --per-scene 6 --out cases.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clas.prompts.library import PromptLibrary  # noqa: E402
from clas.taxonomy import default_taxonomy  # noqa: E402
from clas.utils.io import load_jsonl, write_jsonl  # noqa: E402
from clas.utils.log import info, warn  # noqa: E402

#: Coarse buckets so a case set covers several mechanism types per scene.
BUCKETS = (
    ("missing", ("missing", "fewer", "absent", "缺失", "少", "减少", "空")),
    ("extra", ("more", "extra", "additional", "增加", "多余", "多")),
    ("position", ("misplaced", "moved", "placement", "位置", "放错", "挪", "下置", "上置")),
    ("relation", ("swap", "order", "relation", "pairing", "asymmetric",
                  "左右", "顺序", "对调", "关系", "配对", "反", "不对称")),
    ("replace", ("replaced", "wrong_color", "wrong_icon", "type",
                 "替换", "贴错", "换成", "颜色")),
    ("proportion", ("proportion", "ratio", "比例", "分量")),
)


def bucket_of(anomaly_type: str) -> str:
    lowered = anomaly_type.lower()
    for name, keywords in BUCKETS:
        if any(keyword in lowered for keyword in keywords):
            return name
    return "other"


def enrich(record: Dict, library: PromptLibrary) -> Dict:
    """Fill in the descriptions the judge needs, from the prompt library."""
    scene = record.get("scene") or record.get("category")
    anomaly_type = record.get("anomaly_type", "")
    if not record.get("normal_desc"):
        try:
            record["normal_desc"] = library.normal_desc(scene)
        except KeyError:
            record["normal_desc"] = ""
    if not record.get("anomaly_desc"):
        try:
            record["anomaly_desc"] = library.spec(scene, anomaly_type).anomaly_desc
        except KeyError:
            record["anomaly_desc"] = anomaly_type
    return record


def usable(record: Dict) -> bool:
    """A case needs a source image and a mask that both exist."""
    if not record.get("passed", True):
        return False
    for key in ("source", "output"):
        if not record.get(key) or not Path(record[key]).exists():
            return False
    return True


def select(records: Sequence[Dict], per_scene: int, rng: random.Random,
           library: PromptLibrary) -> List[Dict]:
    """Stratified pick: balance buckets within each scene."""
    by_scene: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        if usable(record):
            by_scene[record.get("scene") or record.get("category")].append(record)

    cases: List[Dict] = []
    for scene in sorted(by_scene):
        items = by_scene[scene]
        by_bucket: Dict[str, List[Dict]] = defaultdict(list)
        for item in items:
            by_bucket[bucket_of(item.get("anomaly_type", ""))].append(item)

        order = sorted(by_bucket, key=lambda name: -len(by_bucket[name]))
        picked: List[Dict] = []
        cursor = {name: 0 for name in order}
        while len(picked) < per_scene:
            progressed = False
            for name in order:
                if len(picked) >= per_scene:
                    break
                bucket = by_bucket[name]
                if cursor[name] < len(bucket):
                    picked.append(bucket[cursor[name]])
                    cursor[name] += 1
                    progressed = True
            if not progressed:
                break
        rng.shuffle(picked)

        for index, record in enumerate(picked):
            case = {
                "case_id": f"{record.get('dataset', 'x').lower().replace('-', '')}"
                           f"_{scene}_{index:03d}",
                "dataset": record.get("dataset"),
                "scene": scene,
                "category": scene,
                "task_dir": record.get("task_dir", scene),
                "anomaly_type": record.get("anomaly_type"),
                "constraint": record.get("constraint"),
                "source": record["source"],
                "prompt": record.get("prompt", ""),
                "base_image": record.get("output"),
                "base_mask": record.get("mask"),
                "base_judge_pass": bool(record.get("passed")),
                "anomaly_desc": record.get("anomaly_desc", ""),
                "normal_desc": record.get("normal_desc", ""),
            }
            cases.append(enrich(case, library))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True,
                        help="comma-separated metadata/mask JSONL files")
    parser.add_argument("--per-scene", type=int, default=6)
    parser.add_argument("--out", default="cases.jsonl")
    parser.add_argument("--library", default="mvtec_loco",
                        choices=["mvtec_loco", "vid_ad"])
    parser.add_argument("--language", default="en", choices=["en", "zh"])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    records: List[Dict] = []
    for path in args.records.split(","):
        if path.strip():
            if not Path(path).exists():
                warn(f"missing {path}")
                continue
            records.extend(load_jsonl(path))
    if not records:
        warn("no records loaded")
        return 1

    library = PromptLibrary.bundled(args.library, language=args.language,
                                    taxonomy=default_taxonomy())
    cases = select(records, args.per_scene, random.Random(args.seed), library)
    write_jsonl(args.out, cases)
    info(f"{len(cases)} cases -> {args.out}")

    counts: Dict[str, int] = defaultdict(int)
    for case in cases:
        counts[case["scene"]] += 1
    info(f"per scene: {dict(sorted(counts.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
