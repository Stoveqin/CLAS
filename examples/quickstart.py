"""A ten-second tour of the library API, with no network calls.

Run it on a fresh clone to see the pieces fit together::

    python examples/quickstart.py

Everything here is deterministic and offline. The generation and judging calls
need credentials, so they are shown as commented snippets rather than executed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from clas.evaluation.masks import overlap
from clas.masking.backends import ConstantSegmenter
from clas.masking.postprocess import clean, solid_fill
from clas.masking.strategies import StrategyContext, symmetric_difference
from clas.prompts import StructuredPrompt
from clas.prompts.library import PromptLibrary
from clas.prompts.negative import strip_negative
from clas.taxonomy import CONSTRAINT_CLASSES, default_taxonomy


def rule(title: str) -> None:
    print(f"\n{'─' * 68}\n{title}\n{'─' * 68}")


# ---------------------------------------------------------------------------
rule("1. The seven constraint classes")
taxonomy = default_taxonomy()
print("classes:", ", ".join(CONSTRAINT_CLASSES))
for scene, anomaly_type in (
    ("breakfast_box", "almonds_missing"),
    ("breakfast_box", "banana_slices_misplaced"),
    ("breakfast_box", "fruit_replaced"),
    ("juice_bottle", "wrong_liquid_color"),
):
    print(f"  {scene}/{anomaly_type:<26} -> {taxonomy.of('LOCO', scene, anomaly_type)}")

# ---------------------------------------------------------------------------
rule("2. The prompt library")
library = PromptLibrary.bundled("mvtec_loco", language="en", taxonomy=taxonomy)
print(f"scenes: {len(library)}  types: {sum(len(s) for s in library)}")
scene = library.scene("breakfast_box")
print(f"\n{scene.name}: {scene.normal_desc[:96]}...")
spec = scene.get("almonds_missing")
print(f"\nanomaly type : {spec.type}  [{spec.constraint}]")
print(f"anomaly desc : {spec.anomaly_desc[:90]}...")
print(f"edit prompt  : {spec.prompts[0][:90]}...")

# ---------------------------------------------------------------------------
rule("3. The five-part prompt")
prompt = StructuredPrompt(
    instruction="Remove",
    target="the mixed area in the lower part of the right compartment",
    change="all almonds",
    negative=["do not add oatmeal or any other ingredient",
              "keep the fruit and the upper cereal unchanged"],
).render()
print(prompt)

# ---------------------------------------------------------------------------
rule("4. Stripping the negative constraints (the ablation arm)")
original = spec.prompts[0]
stripped = strip_negative(original)
print(f"original : {original[:100]}...")
print(f"stripped : {stripped.stripped}")
print(f"removed  : {len(stripped.removed)} clause(s)")
for clause in stripped.removed:
    print(f"           - {clause}")

# ---------------------------------------------------------------------------
rule("5. A mask, with a stub segmenter (no GPU needed)")
width = height = 96
normal_array = np.full((height, width, 3), 60, dtype=np.uint8)
normal_array[24:64, 24:64] = 180
normal = Image.fromarray(normal_array)

edited_array = normal_array.copy()
edited_array[24:64, 24:64] = 70          # the object vanished
edited = Image.fromarray(edited_array)


class VanishingAlmonds(ConstantSegmenter):
    """Segments the almonds in the source image but not in the edit.

    This is what a real segmenter does for a "missing" anomaly: the object is
    detected before the edit and absent afterwards, so the symmetric difference
    of the two segmentation unions is exactly the vanished region.
    """

    def union(self, image, prompt):
        source_is_normal = np.asarray(image)[30, 30, 0] > 100
        if not source_is_normal:
            return np.zeros((image.height, image.width), dtype=bool)
        return super().union(image, prompt)


context = StrategyContext(
    normal=normal,
    generated=edited,
    prompts=["almonds"],
    segmenter=VanishingAlmonds({"almonds": (24, 24, 64, 64)}),
    min_area=20,
)
mask = symmetric_difference(context)
print(f"mask pixels: {int(mask.sum())}  (the vanished object, 40x40 = 1600)")

# ---------------------------------------------------------------------------
rule("6. Overlap against a reference")
reference = np.zeros((height, width), dtype=bool)
reference[24:64, 24:64] = True
score = overlap(solid_fill(mask), reference)
print(f"IoU={score.iou:.4f}  Dice={score.dice:.4f}  "
      f"precision={score.precision:.4f}  recall={score.recall:.4f}")

# ---------------------------------------------------------------------------
rule("7. What a real run looks like")
print(
    """
  from clas.config import load_config
  from clas.generation import AnomalyGenerator, discover_task_dirs
  from clas.prompts.library import PromptLibrary

  config  = load_config("configs/loco.yaml")
  library = PromptLibrary.bundled("mvtec_loco", taxonomy=taxonomy)
  task    = discover_task_dirs(config.normal_root, scenes=["breakfast_box"])[0]
  gen     = AnomalyGenerator(config, library)

  summary = gen.generate_task(task, anomaly_types=["almonds_missing"],
                              max_images=2)
  print(summary)   # {'almonds_missing': <accepted samples>}

  # then:  python -m clas mask  --config configs/loco.yaml
  #        python -m clas report --records outputs/loco/images/*/metadata.jsonl
"""
)

print("done.")
