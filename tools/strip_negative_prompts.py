"""Inspect and export the negative-constraint stripped prompt library.

The ablation needs the prompts with part 4 removed, and a reviewer needs to see
exactly what was removed before the arm is run. This tool writes both: the
stripped library (JSON) and a review table (Markdown).

Usage::

    python tools/strip_negative_prompts.py --library mvtec_loco \\
        --out-json outputs/prompts/loco_noneg.json \\
        --out-review outputs/prompts/loco_noneg_review.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clas.prompts.library import PromptLibrary  # noqa: E402
from clas.prompts.negative import review_markdown, strip_library  # noqa: E402
from clas.taxonomy import default_taxonomy  # noqa: E402
from clas.utils.log import info  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="mvtec_loco",
                        choices=["mvtec_loco", "vid_ad"])
    parser.add_argument("--language", default="en", choices=["en", "zh"])
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-review", default=None)
    parser.add_argument("--show", type=int, default=0,
                        help="print the first N rows to stdout")
    args = parser.parse_args()

    library = PromptLibrary.bundled(args.library, language=args.language,
                                    taxonomy=default_taxonomy())
    stripped, rows = strip_library(library, output=args.out_json)

    total = len(rows)
    removed = sum(row["n_removed"] for row in rows)
    emptied = sum(1 for row in rows if not row["stripped"].strip())
    info(f"{total} prompts, {removed} clauses removed "
         f"({removed / max(1, total):.2f} per prompt), {emptied} emptied")

    if args.out_review:
        path = Path(args.out_review)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(review_markdown(rows, title=f"{args.library} without "
                                                       f"negative constraints"),
                        encoding="utf-8")
        info(f"review table -> {path}")
    if args.out_json:
        info(f"stripped library -> {args.out_json}")

    for row in rows[: args.show]:
        print(f"\n[{row['scene']}/{row['anomaly_type']}]")
        print(f"  original: {row['original']}")
        print(f"  stripped: {row['stripped']}")
        print(f"  removed : {row['removed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
