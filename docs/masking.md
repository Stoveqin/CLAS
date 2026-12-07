# Mask construction in detail

The paper's Sec. 3.3 in operational form: which strategy a type gets, how the
scene rules work, and what to do when a mask comes back empty or wrong.

## Choosing a strategy

The paper defines **four** strategies — SRS, SDS, PUS and CIS. The code adds a
fifth, `OBJ`, which is not a new method but the *degenerate case* of the
segmentation union: label the object in the source image and stop. It exists
because a "missing object" anomaly has no region in the edited image to segment,
so every other rule would return empty. Recording it as its own entry keeps that
decision explicit and auditable instead of hidden in a fallback branch.

The choice is per anomaly type, and the working rule is "what does the
annotation have to express?"

| The annotation must cover… | Strategy | Why not the others |
|---|---|---|
| the region that is present in one image and not the other | **SDS** | PUS would also cover the unchanged rest of the object |
| both ends of a displacement | **PUS** | SDS would return empty when the object merely moved |
| the instance that was edited, when segmentation is unreliable | **CIS** | object union would cover every instance of that class |
| a container, a cell, or a region defined by a structural prior | **SRS** | a text prompt cannot name a grid cell |
| just the object, when segmentation is reliable (paper: the `Φ` part of Eq. 3) | **OBJ** | a missing-object anomaly has no "after" region |

### How the built-in libraries are distributed

| Dataset | SDS | PUS | CIS | SRS | OBJ |
|---|---|---|---|---|---|
| MVTec LOCO AD (51 types) | 5 | 8 | 0 | 25 | 13 |
| VID-AD (30 types) | 0 | 0 | 29 | 1 | 0 |

Two entries change the reported numbers and are easy to get wrong:

* **`screw_bag/screw_too_short`** is `SDS`, not `OBJ`. The anomaly *is* the part
  of the screw the normal image has and the edit does not, so a difference is the
  correct annotation. Labelling the whole screw would include the unchanged
  remainder.
* **every VID-AD type except `Cookies/Relation` is `CIS`**, including the count
  and length ones. Under low light and cluttered backgrounds a plain object union
  picks up every instance of the class, so the original pipeline anchors on the
  change hint for all of them. `Cookies/Relation` instead unions every cookie:
  a colour-to-plate pairing error moves nothing, so the hint is weak and any
  cookie may be the one on the wrong plate.

The map is [`clas/masking/data/strategy_map.json`](../clas/masking/data/strategy_map.json):

```json
{
  "strategy": "SDS",
  "objects": ["liquid"]
}
```

`objects` are the SAM 3 text prompts, and they determine mask quality more than
any threshold: `"liquid"` works, `"juice"` does not; `"ring_washer"` separates washers
from nuts, `"washer"` does not. When a mask is wrong, check what the prompt
actually segments before touching any threshold.

## Where each strategy lives

For a code review the question is usually "which function actually runs for this
type". The dispatch is two-level: the strategy map picks a strategy name, and an
`SRS` entry additionally names a concrete rule.

| Strategy | Function | File | Line |
|---|---|---|---|
| **SDS** Eq. 5 | `symmetric_difference` | `clas/masking/strategies.py` | 99 |
| **PUS** Eq. 6 | `position_union` | `clas/masking/strategies.py` | 110 |
| **CIS** Eq. 12 | `instance_selection` | `clas/masking/strategies.py` | 121 |
| **SRS** Eq. 4 | `bag_minus_parts` | `clas/masking/strategies.py` | 157 |
| **SRS** (pushpins count) | `pushpins_count_mask` | `clas/masking/strategies.py` | 231 |
| **SRS** (pushpins divider) | `pushpins_divider_mask` | `clas/masking/strategies.py` | 267 |
| **SRS** (breakfast box) | `compartment_ratio`, `compartment_solid`, `extra_object` | `clas/masking/prior_rules.py` | 58, 89, 94 |
| **SRS** (splicing) | `cable_break`, `between_connectors`, `whole_assembly`, `connector_asymmetry`, `connector_missing`, `connector_area_selected` | `clas/masking/prior_rules.py` | 116–214 |
| **SRS** (cookies) | `cookies_relation` | `clas/masking/prior_rules.py` | 225 |
| OBJ (degenerate `Φ`) | inline in `MaskBuilder._dispatch` | `clas/masking/builder.py` | ~330 |

Shared machinery every strategy uses:

| Piece | Function | File | Line |
|---|---|---|---|
| `Φ(I, T)` segmentation union, Eq. 3 | `StrategyContext.phi` | `clas/masking/strategies.py` | 68 |
| `Clean(·)` | `clean` | `clas/masking/postprocess.py` | 23 |
| change score `H`, Eq. 7–10 | `change_score` | `clas/masking/change_hint.py` | 101 |
| binarised hint, Eq. 11 | `change_hint` | `clas/masking/change_hint.py` | 133 |
| overlap test, Eq. 12 | `overlap_ratio` | `clas/masking/change_hint.py` | 147 |
| per-condition τ / θ_h | `profile_for` | `clas/masking/change_hint.py` | 61 |
| `Fill(·)` for Eq. 4 | `convex_hull_fill` | `clas/masking/postprocess.py` | 92 |
| single entry point | `MaskBuilder._dispatch` | `clas/masking/builder.py` | — |

The dispatch order is: a named rule from the map wins; otherwise a registry rule
for the exact `(scene, anomaly_type)`; otherwise the generic strategy; `SRS`
without a rule warns and falls back to `OBJ`. The rule label stored in each mask
record names the concrete function (`pushpins_increase`, `bag_decrease`,
`part_increase[screw]`, …) rather than the family, so a mask record says which
prior actually ran.

## Strategy details

### SDS — symmetric difference

```python
Φ_norm = union of SAM3 instances for every prompt, on the source image
Φ_gen  = the same, on the generated image
mask   = Clean(Φ_norm XOR Φ_gen)
```

Correct for quantity, colour and liquid-level changes, where the change *is* a
set difference. Wrong for displacement: if an object moves without changing
appearance, the XOR of two segmentations is empty, which is why PUS exists.

### PUS — position union

```python
mask = Clean(Φ_norm OR Φ_gen)
```

Both the vacated and the occupied region are labelled, which is what a
displacement annotation must express. Tends to over-cover when segmentation
drifts, so it is only used where the shift is the point of the anomaly.

### CIS — change-hint instance selection

1. Compute the change hint `H` from the image pair (LAB difference plus Canny
   edge difference, `α = 0.3`, `β = 0.7`).
2. Binarise with a per-condition threshold `τ`, clean with a minimum area `θ_h`.
3. Keep the SAM 3 instances for which `|S ∩ H| / |S| > δ`, with `δ = 0.7`.
4. If nothing survives, fall back to the largest clean change component.

Step 4 is a deliberate choice. A conservative empty mask looks safe but is
worse: whatever consumes the dataset next learns that "this anomaly has no
region", which is silently wrong. A fallback that is occasionally too large is
visible and correctable; an empty mask is invisible.

`δ = 0.7` is one value for every scene and condition. An instance is kept only
if at least 70% of its area lies inside the hint, which rejects instances that
merely touch the edited region — the dominant failure mode on cluttered
backgrounds.

### OBJ — object union on the source image

```python
mask = Clean(Φ_norm)
```

The `Φ(I_norm, T)` half of Eq. 3, with no differencing and no instance
filtering. This is the right annotation when the anomaly is the *absence* of an
object: the edited image has nothing to segment, so every other rule would
return empty. It is also the natural default for a new scene before a
scene-specific rule is written.

It over-covers by construction — it labels every instance the prompt matches,
not just the one that was edited. That is acceptable for "the almonds are
missing" (all almonds could have been the missing ones) but wrong for "one
pushpin was removed from one cell", which is why the grid rules exist.

### SRS — scene-prior rules

**pushpins.** A 3×5 grid of cells, each normally holding one pin.

*Normal and generated images are aligned by cell order, not by pixel
registration*, because the grid is a structural property of the product: sort the
divider instances row-major and index them. Cells whose pin count differs are the
anomalous ones.

* *decrease* → fill the whole cell and its pins with a convex hull;
* *increase* → mark only the pin instances that appeared in that cell;
* *missing divider* → find the cell whose area is far above the median (the
  merged cell), then draw the dividers that used to separate the normal cells it
  swallowed.

The decrease case fills a solid hull rather than the pins alone because the
annotation convention for "this compartment is short" covers the compartment: the
missing pin could have been anywhere in it.

**screw_bag.** For a decrease-type anomaly the region is the bag interior minus
the surviving parts:

```
M = Fill(B) \ ⋃ Dilate(P_j, 9×9)
```

Order matters: fill the bag, *then* subtract. Filling after subtraction paints
the parts back in — the opposite of the intent, and a silent bug. The right-hand
seal strip is cropped away (`keep_ratio`) because it is always present and never
part of the anomaly.

For a washer increase, SAM 3 routinely labels a nut as `ring_washer`. Rather
than filter pixels, drop whole instances whose area is more than 25% covered by
the nut mask: a washer adjacent to a nut then survives intact, which a pixel-level
filter would not achieve.

**breakfast_box.** A compartment is a container, so:

* proportion anomaly → the compartment whose content changed most (mean absolute
  difference above a threshold, or the larger of the two if neither qualifies, so
  the mask is never empty);
* fruit replaced → the compartment holding the fruit, filled solid;
* extra object → segment the intruding object on the edited image.

**splicing_connectors.** Cables are thin structures that segment badly once
broken or re-routed, so:

* cable break → measure the change *inside the cable region of the normal image*,
  where the geometry is known, and keep the missing segment;
* cable too short → the bounding box of cables and connectors, padded;
* asymmetric connectors → compare the two connectors' areas and label the
  deviating side, or both when they are within 20% of each other;
* missing connector → the position it occupied in the source normal image;
* extra connectors → the connector instances present in the edit.

## Thresholds

| Parameter | Default | Where | Effect |
|---|---|---|---|
| `opening_kernel` | 7 | `MaskConfig` | `Clean(·)` opening; larger removes more thin noise |
| `min_area` (θ) | 50 px | `MaskConfig` | drops specks; raise for high-resolution scans |
| `part_dilation` (k_d) | 9 | `MaskConfig` | covers attachment areas when subtracting parts |
| `hint_overlap` (δ) | 0.7 | `MaskConfig` | instance must be 70% inside the hint |
| `change_thr` (τ) | 34 | `ChangeHintConfig` | binarisation threshold; per condition |
| `hint_min_area` (θ_h) | 50 px | `ChangeHintConfig` | hint component filter; per condition |

Per-condition overrides:

| Condition | τ | θ_h | relaxation |
|---|---|---|---|
| white background | 34 | 50 | 0.65 |
| `_Low-light_CD` | 10 | 15 | 0.45 |
| `_Blurry_CD` | 12 | 20 | 0.50 |
| `_Cable_BG` | 16 | 25 | 0.60 |
| `_Mesh_BG` | 16 | 25 | 0.60 |

The relaxation factor is the secondary threshold used when the first pass finds
almost nothing: low-light and blurry captures compress the intensity range, so a
threshold tuned on white-background scenes misses them entirely.

## Debugging a bad mask

```bash
# 1. what does SAM 3 see for these prompts?
python -m clas mask --max-images 5 --condition _Low-light_CD

# 2. inspect the overlays
open outputs/loco/masks/breakfast_box/almonds_missing/011_v0_overlay.png

# 3. is the mask empty, too big, or in the wrong place?
python -c "
import json
for line in open('outputs/loco/masks/masks.jsonl'):
    r = json.loads(line)
    if r['empty'] or r['covered'] > 0.6:
        print(r['anomaly_type'], r['strategy'], r['area'], r['covered'])
"
```

| Symptom | Likely cause | Fix |
|---|---|---|
| empty mask | SAM 3 prompt names the wrong thing | change `objects` in the strategy map |
| empty mask, correct prompt | threshold too high for the condition | lower `change_thr` in `CONDITION_PROFILES` |
| mask covers the whole frame | object prompt matches the background | use a more specific prompt, or switch to CIS |
| mask covers every instance | strategy should be CIS, not object union | change `strategy` |
| mask has holes where the object was | hull applied after subtraction | fill first, then subtract |
| mask includes the seal strip | bag rule not applied | confirm the type maps to an SRS rule |

## Different segmenters

The pipeline talks to segmentation through a two-method protocol, so SAM 3 is not
a hard dependency of the post-processing logic:

```python
from clas.masking.backends import Segmenter, ConstantSegmenter

class MySegmenter:
    def instances(self, image, prompt): ...   # list of boolean masks
    def union(self, image, prompt): ...       # single boolean mask

builder = MaskBuilder(config, segmenter=MySegmenter())
```

`ConstantSegmenter` returns fixed boxes per prompt and is what the unit tests
use; it needs no GPU and no checkpoint.

## Resolution

Masks are built in the **generated** image's coordinate frame, and the source
normal image is resized to match before any differencing. SAM 3 instances are
resampled to that frame as well. This keeps every comparison pixel-aligned
regardless of whether the editor returned an image at the source resolution or at
its own output size.
