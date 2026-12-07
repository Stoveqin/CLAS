"""Normal-sample prompting.

A normal sample is a logically *valid* variant of a source scene: same object
quantity, same categories, same region assignments, only benign re-arrangement
inside the allowed regions. This is the branch that enriches training data in
the paper's downstream experiment, so the prompt must never invite a logical
violation.

The scene-specific variation hints below encode what "benign" means for each
MVTec LOCO AD category and each VID-AD scene. They are the reason a generic
prompt does not work: without them the model happily re-colours a block or
empties a compartment and calls it a normal variant.
"""

from __future__ import annotations

import random
from typing import Dict, Optional, Sequence

#: Per-scene benign variation hints (MVTec LOCO AD categories).
LOCO_VARIATIONS: Dict[str, Sequence[str]] = {
    "breakfast_box": (
        "The order and relative position of the fruit inside the left compartment "
        "may change slightly, but the number, the category and the compartment must "
        "stay normal.",
        "The oranges and nectarines in the left compartment may be re-ordered "
        "within that compartment, but no fruit may be replaced by another category.",
        "Banana slices, almonds and cereal may sit slightly differently inside "
        "their correct regions, but nothing may cross regions, disappear or appear.",
    ),
    "juice_bottle": (
        "Capture details, label edges and the texture of the liquid surface may "
        "vary slightly, but the fruit label, the text label, the liquid level and "
        "the liquid colour must stay normal.",
        "Labels may shift very slightly but must remain inside their correct "
        "top/bottom regions; a placement error is not allowed.",
    ),
    "pushpins": (
        "The angle or orientation of the pushpins may change slightly inside each "
        "cell, but the number of pushpins per cell must stay correct and the "
        "dividers must stay intact.",
        "Pushpins may rotate or shift slightly within their own cell, but may not "
        "cross cells, and no pushpin may be added or removed.",
    ),
    "screw_bag": (
        "Screws, hex nuts and washers may shift and rotate slightly inside the bag, "
        "but their count, their category and the long/short relation must stay "
        "normal.",
        "The parts may be scattered a little differently, but no part may be "
        "added, removed or replaced.",
    ),
    "splicing_connectors": (
        "The cable curvature and the connector details may change slightly, but the "
        "cable count, the connector count, the left/right symmetry and the "
        "connections must stay normal.",
        "The cables may bend a little differently, but they may not be broken, "
        "misaligned, too short, or of a wrong colour.",
    ),
}

#: Per-scene benign variation hints (VID-AD scenes).
VIDAD_VARIATIONS: Dict[str, Sequence[str]] = {
    "Sticks": (
        "The spacing, angle and relative position of the sticks may change "
        "slightly, but it must still be two long blue sticks and one short red one.",
        "The three sticks may translate or rotate slightly, but their length "
        "relation, colour and count must stay normal.",
    ),
    "Fruits": (
        "The positions of the five fruits may be re-ordered in the scene, but it "
        "must still be three oranges and two kiwis.",
        "Spacing, orientation and order may change slightly, but no fruit may be "
        "added, removed or replaced by another category.",
    ),
    "Tools": (
        "Parts may be slightly re-arranged inside their correct compartments: bolts "
        "stay in the left box, washers in the middle, nuts in the right. Each part "
        "category must still have two items.",
        "The angle, position and orientation of the parts inside each compartment "
        "may vary naturally, but no part may cross into a wrong compartment.",
    ),
    "Cookies": (
        "The cookies may shift slightly on their own plates: two yellow cookies "
        "stay on the square plate and one black cookie stays on the round plate.",
        "The relative position and angle of the cookies on the plates may change "
        "slightly, but the colour-to-plate pairing must stay correct.",
    ),
    "Tapes": (
        "The relative position, angle and edge details of the two tape rolls may "
        "change slightly, but the green tape must still be the longer one and sit "
        "above the red one.",
        "Benign positional variation is allowed, but the colours, the stacking "
        "order and the length relation must stay normal.",
    ),
    "Stationery": (
        "Long pencils and erasers may be re-ordered inside the left box and short "
        "ones inside the right box, but the length and the left/right assignment "
        "must stay correct.",
        "The items may shift or rotate slightly inside their correct boxes, but "
        "long items must remain in the left box and short ones in the right box.",
    ),
    "Ropes": (
        "The natural curve and capture details of the rope may change slightly, but "
        "its length must stay normal and its colour must still match the text "
        "label.",
        "Normal rope-shape variation is allowed, but the colour-to-label relation "
        "must not change and the rope may not become obviously too long or too "
        "short.",
    ),
    "Blocks": (
        "Blocks may shift, rotate or change spacing slightly within their own "
        "layer. Their colours must stay exactly as in the source image, and blue "
        "circles stay on top, blue triangles in the middle, blue squares at the "
        "bottom.",
        "Only small translations, rotations and spacing changes within a row are "
        "allowed. Do not re-colour, do not change shape, count or layer.",
    ),
    "Dishes": (
        "The spacing and angle of the fork, plate and spoon may change slightly, "
        "but the left-to-right order must still be fork, plate, spoon.",
        "Small arrangement variation is allowed, but the utensil categories and "
        "their left-to-right order must stay normal.",
    ),
    "Balls": (
        "The balls may shift slightly inside their own compartments: orange balls "
        "stay in the two upper compartments and white balls in the two lower ones.",
        "The offset and spacing of the balls inside their compartments may change "
        "slightly, but no ball may leave the box and the colour-to-layer pairing "
        "must stay intact.",
    ),
}

DEFAULT_VARIATION = (
    "A slight, natural change is allowed, such as object pose, angle, surface "
    "detail, or a small positional change inside the same region."
)

MODE_TEXT = {
    "conservative": (
        "Keep the change small. The overall composition, object count, object "
        "categories, region assignments and logical relations should stay as close "
        "to the source image as possible; only slight natural variation is allowed."
    ),
    "relayout": (
        "Prefer a benign re-arrangement: the order, angle, orientation and slight "
        "position of objects may change *inside the same region*, but crossing "
        "regions, changing counts or changing categories is not allowed."
    ),
    "diverse": (
        "A clearly visible but still logically valid variation is allowed, such as "
        "re-ordering objects inside the same region, changing their angle, or a "
        "slight position change. A logical violation is never allowed."
    ),
}

NORMAL_TEMPLATE = """\
Generate a new NORMAL sample from the input image.

Scene: {scene}{condition_line}
Normal state that must hold: {normal_desc}

GOAL
The output must look like another normal sample of the same product or scene,
not like an anomaly.

HOW MUCH MAY CHANGE
{mode_text}
{variation}

MUST STAY NORMAL
1. The count of every key object must be correct; nothing may appear or vanish.
2. The category of every key object must be correct; nothing may be replaced.
3. Every key object must stay in its correct region, cell, plate, side or layer.
4. Colour, length, liquid level, label placement, order and pairing must stay correct.
5. No extra object, no missing object, no misplaced object, no wrong colour, no
   broken relation and no damaged structure.
6. Do not return a black-and-white mask, do not return a side-by-side composite,
   and do not add text, borders, arrows or annotations.

ALLOWED NATURAL PERTURBATION
Slight lighting, texture, sensor noise, edge detail, object angle and benign
in-compartment re-ordering are allowed, as long as a human would still call the
result a normal sample.

Return exactly one ordinary RGB image.
"""

CONDITION_NOTES = {
    "_Cable_BG": "The image uses the cable-background capture condition; keep that "
                 "background style, do not replace it with another one.",
    "_Mesh_BG": "The image uses the mesh-background capture condition; keep that "
                "background style, do not replace it with another one.",
    "_Low-light_CD": "The image uses the low-light capture condition; keep the "
                     "low-light look, but the key objects must remain discernible.",
    "_Blurry_CD": "The image uses the blurry capture condition; keep the slight "
                  "blur, but the logical relations must remain identifiable.",
}


def variation_hints(dataset: str = "LOCO") -> Dict[str, Sequence[str]]:
    """Variation hints for a dataset (``"LOCO"`` or ``"VID-AD"``)."""
    return VIDAD_VARIATIONS if dataset.upper().startswith("VID") else LOCO_VARIATIONS


def build_normal_prompt(
    *,
    scene: str,
    normal_desc: str,
    variation_mode: str = "relayout",
    dataset: str = "LOCO",
    condition: str = "",
    rng: Optional[random.Random] = None,
) -> str:
    """Compose the normal-sample instruction for one source image."""
    rng = rng or random
    hints = variation_hints(dataset).get(scene, (DEFAULT_VARIATION,))
    variation = rng.choice(list(hints))
    mode_text = MODE_TEXT.get(variation_mode, MODE_TEXT["relayout"])
    condition_line = f"\nCapture condition: {condition}" if condition else ""
    note = CONDITION_NOTES.get(condition, "")
    if note:
        variation = f"{variation} {note}"

    return NORMAL_TEMPLATE.format(
        scene=scene,
        condition_line=condition_line,
        normal_desc=normal_desc,
        mode_text=mode_text,
        variation=variation,
    )


__all__ = [
    "LOCO_VARIATIONS",
    "VIDAD_VARIATIONS",
    "DEFAULT_VARIATION",
    "MODE_TEXT",
    "NORMAL_TEMPLATE",
    "CONDITION_NOTES",
    "variation_hints",
    "build_normal_prompt",
]
