"""Evaluation: mask agreement, constraint fidelity, generation quality, locality.

The modules are importable on their own, so a user who only needs IoU never has
to install torch::

    from clas.evaluation.masks import overlap
    from clas.evaluation.fidelity import fidelity_score   # needs scipy/skimage
    from clas.evaluation.quality import set_metrics       # needs torch/torchvision
    from clas.evaluation.locality import locality         # needs scipy
"""

from .masks import OverlapScore, aggregate, aggregate_by, overlap  # noqa: F401
from .screening import (  # noqa: F401
    PassRate,
    criterion_rates,
    first_round_pass_rates,
    pass_rates,
    screening_table,
)
from .stats import (  # noqa: F401
    PairedBinaryResult,
    PairedResult,
    compare_arms,
    paired_binary,
    paired_wilcoxon,
    summarise,
    win_rate,
)

__all__ = [
    "OverlapScore",
    "aggregate",
    "aggregate_by",
    "overlap",
    "PassRate",
    "criterion_rates",
    "first_round_pass_rates",
    "pass_rates",
    "screening_table",
    "PairedBinaryResult",
    "PairedResult",
    "compare_arms",
    "paired_binary",
    "paired_wilcoxon",
    "summarise",
    "win_rate",
]
