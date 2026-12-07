"""Command line interface entry point.

Sub-commands
------------
``gen``       generate anomalies (and/or normal variants) for a dataset
``mask``      build pixel-level masks for generated samples
``eval``      mask agreement, constraint fidelity, locality, screening rates
``quality``   LPIPS / FID / KID between a synthetic and a real set
``prompts``   inspect the prompt library and the constraint taxonomy
``ablate``    run one ablation arm over matched cases
``report``    turn records into markdown tables

Every sub-command accepts ``--config`` pointing at a YAML file; credentials are
read from the environment, never from the file.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .. import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clas",
        description="CLAS: constraint-guided logical anomaly synthesis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"clas {__version__}")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="suppress per-sample progress output")
    sub = parser.add_subparsers(dest="command", required=True)

    # -- gen ---------------------------------------------------------------
    gen = sub.add_parser("gen", help="generate anomalies and/or normal variants")
    gen.add_argument("--config", default=None, help="YAML config file")
    gen.add_argument("--library", default="mvtec_loco",
                     choices=["mvtec_loco", "vid_ad", "custom"],
                     help="bundled prompt library, or 'custom' with --prompts")
    gen.add_argument("--prompts", default=None, help="path to a prompt library JSON")
    gen.add_argument("--language", default="en", choices=["en", "zh"])
    gen.add_argument("--normal-root", default=None)
    gen.add_argument("--output-root", default=None)
    gen.add_argument("--scenes", default=None,
                     help="comma-separated base scenes (default: all)")
    gen.add_argument("--conditions", default="all",
                     help="'all', '' for none, or an exact suffix such as _Low-light_CD")
    gen.add_argument("--types", default=None,
                     help="comma-separated anomaly types (default: all of the scene)")
    gen.add_argument("--mode", default="anomaly", choices=["anomaly", "normal", "both"])
    gen.add_argument("--samples-per-image", type=int, default=None)
    gen.add_argument("--max-images", type=int, default=None)
    gen.add_argument("--no-judge", action="store_true",
                     help="ablation arm: generate once, skip the VLM check")
    gen.add_argument("--normal-variation", default=None,
                     choices=["conservative", "relayout", "diverse"])
    gen.add_argument("--force", action="store_true", help="regenerate existing files")
    gen.add_argument("--seed", type=int, default=None)
    gen.add_argument("--dry-run", action="store_true",
                     help="print prompts and planned work without calling the API")
    gen.set_defaults(func=_cmd_gen)

    # -- mask --------------------------------------------------------------
    mask = sub.add_parser("mask", help="build masks for generated samples")
    mask.add_argument("--config", default=None)
    mask.add_argument("--metadata", default=None,
                      help="metadata.jsonl to consume (default: under output-root)")
    mask.add_argument("--dataset", default=None, choices=["LOCO", "VID-AD"])
    mask.add_argument("--normal-root", default=None)
    mask.add_argument("--mask-root", default=None)
    mask.add_argument("--checkpoint", default=None)
    mask.add_argument("--device", default=None)
    mask.add_argument("--max-images", type=int, default=None)
    mask.add_argument("--only-passed", action="store_true")
    mask.add_argument("--condition", default="",
                      help="capture-condition suffix, selects the change-hint profile")
    mask.add_argument("--no-overlay", action="store_true")
    mask.add_argument("--no-enhance", action="store_true",
                      help="disable CLAHE preprocessing before SAM 3")
    mask.set_defaults(func=_cmd_mask)

    # -- eval --------------------------------------------------------------
    evaluate = sub.add_parser("eval", help="evaluate masks, fidelity and screening")
    evaluate.add_argument("--config", default=None)
    evaluate.add_argument("--records", default=None,
                          help="comma-separated metadata/mask JSONL files")
    evaluate.add_argument("--reference-root", default=None,
                          help="directory with independently annotated reference masks")
    evaluate.add_argument("--out", default=None, help="output JSON path")
    evaluate.add_argument("--lpips", action="store_true")
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.set_defaults(func=_cmd_eval)

    # -- quality -----------------------------------------------------------
    quality = sub.add_parser("quality", help="LPIPS / FID / KID against a real set")
    quality.add_argument("--synthetic", required=True,
                         help="directory of generated images")
    quality.add_argument("--real", required=True, help="directory of real images")
    quality.add_argument("--out", default=None)
    quality.add_argument("--resolution", type=int, default=256)
    quality.add_argument("--device", default="cuda")
    quality.add_argument("--limit", type=int, default=0)
    quality.set_defaults(func=_cmd_quality)

    # -- prompts -----------------------------------------------------------
    prompts = sub.add_parser("prompts", help="inspect the prompt library")
    prompts.add_argument("--library", default="mvtec_loco",
                         choices=["mvtec_loco", "vid_ad"])
    prompts.add_argument("--language", default="en", choices=["en", "zh"])
    prompts.add_argument("--scene", default=None)
    prompts.add_argument("--json", action="store_true", help="dump JSON")
    prompts.set_defaults(func=_cmd_prompts)

    # -- ablate ------------------------------------------------------------
    ablate = sub.add_parser("ablate", help="run one ablation arm over matched cases")
    ablate.add_argument("--config", default=None)
    ablate.add_argument("--cases", required=True, help="cases JSONL")
    ablate.add_argument("--arm", required=True,
                        choices=["full", "noneg", "noqc"])
    ablate.add_argument("--out-root", default="outputs/ablation")
    ablate.add_argument("--workers", type=int, default=4)
    ablate.add_argument("--limit", type=int, default=0)
    ablate.add_argument("--datasets", default="LOCO,VID-AD")
    ablate.set_defaults(func=_cmd_ablate)

    # -- report ------------------------------------------------------------
    report = sub.add_parser("report", help="render markdown tables from records")
    report.add_argument("--records", required=True,
                        help="comma-separated metadata JSONL files")
    report.add_argument("--out", default="REPORT.md")
    report.add_argument("--title", default="CLAS results")
    report.set_defaults(func=_cmd_report)

    return parser


# -- dispatch ---------------------------------------------------------------
def _cmd_gen(args) -> int:
    from .gen import run as run_gen

    return run_gen(args)


def _cmd_mask(args) -> int:
    from .mask import run as run_mask

    return run_mask(args)


def _cmd_eval(args) -> int:
    from .evaluate import run as run_eval

    return run_eval(args)


def _cmd_quality(args) -> int:
    from .quality import run as run_quality

    return run_quality(args)


def _cmd_prompts(args) -> int:
    from .prompts_cmd import run as run_prompts

    return run_prompts(args)


def _cmd_ablate(args) -> int:
    from .ablate import run as run_ablate

    return run_ablate(args)


def _cmd_report(args) -> int:
    from .report import run as run_report

    return run_report(args)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "quiet", False):
        from ..utils import log

        log.set_quiet(True)

    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
