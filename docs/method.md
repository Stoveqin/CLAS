# The method, module by module

This document follows the paper's Section 3 and says, for each equation, where it
lives in the code. Section numbers refer to the paper.

## 1. Constraint induction and prompt design (Sec. 3.1)

**The taxonomy.** Logical anomalies are partitioned into seven constraint
families that cover discrete attributes (what object, how many, in what order)
and continuous ones (how long, what colour):

```
Quantity · Placement · Category · Order · Relation · Length · Color
```

The mapping lives in
[`clas/prompts/data/constraint_map.json`](../clas/prompts/data/constraint_map.json)
and is exposed through [`clas.taxonomy.ClassTaxonomy`](../clas/taxonomy.py). Both
the English and the original Chinese anomaly-type names are registered, so the
taxonomy works whichever prompt library language is in use. `Mixed` is reserved
for compound violations.

The mapping is the single source of truth for three things:

* which mask strategy an anomaly type uses (`clas/masking/data/strategy_map.json`
  is keyed the same way);
* how the per-class fidelity table is grouped (Table 5);
* which class a pass rate belongs to.

Keeping those three keyed on the same table is what makes the reported numbers
line up across sections.

**Normal sample generation.** The normal branch generates logically *valid*
variants: same count, same categories, same region assignments, benign
re-arrangement inside the allowed regions only. What "benign" means is
scene-specific — a generic prompt re-colours blocks and empties compartments and
calls it normal — so the variation hints live per scene in
[`clas/generation/prompts.py`](../clas/generation/prompts.py).

**The five-part prompt.** Karpathy-style, but the parts are load-bearing:

| Part | Content | Why it matters |
|---|---|---|
| 1 Edit instruction | remove / add / replace / move / modify | fixes the operation type |
| 2 Target localization | the object and the region | disambiguates multi-instance scenes |
| 3 Core change | the intended modification | the only thing that may change |
| 4 Negative constraints | what must **not** change | suppresses collateral edits |
| 5 Global preservation | background, lighting, viewpoint | prevents full re-renders |

Parts 1–3 and 4 are what the compact prompts in the bundled libraries pack into
a sentence or two; part 5 is generic and therefore stated once in
[`clas/prompts/template.py`](../clas/prompts/template.py). Building prompts
programmatically is supported for new scenes:

```python
from clas.prompts import StructuredPrompt
prompt = StructuredPrompt(instruction="Replace", target="the nectarine in the left compartment",
                          change="with an orange", negative=["do not change the fruit count"]).render()
```

Placeholders `{color}` and `{count}` are filled at sampling time
(`clas.prompts.library.render_slots`), which is how a library of ~51 prompts still
yields a diverse dataset.

## 2. Instruction-following generation and VLM screening (Sec. 3.2)

**Generation.** One call edits one image with one instruction:

```
I_gen = G(I_norm, p)                                        (Eq. 1)
```

`G` is [`clas.generation.editor.InstructionEditor`](../clas/generation/editor.py).
Images are down-scaled so the longest side is 1024 px and sent as JPEG at
quality 90 — that bounds both the token cost and the upload size, and is the
configuration the reported numbers were produced under.

**The five-criterion check.** The judge sees the source normal image, the
generated image and an *objective* statement of the intended anomalous state:

```
Pass(I_gen, I_norm, d_anom) = v1 ∧ v2 ∧ v3 ∧ v4 ∧ v5        (Eq. 2)
```

| Criterion | Question |
|---|---|
| `v1 target_anomaly_present` | does the intended anomaly appear? |
| `v2 change_visible` | is the modification clearly perceptible? |
| `v3 non_target_parts_preserved` | are unedited regions consistent with the source? |
| `v4 wrong_object_changed` | was a *different* object modified? (negative) |
| `v5 extra_unrelated_change` | are there unintended modifications? (negative) |

Two details matter for reproducing the reported pass rates:

* **The judge is not shown the editing instruction.** It is shown the
  *resulting state description*. Showing it the instruction would ask it to grade
  the model against its own request instead of against the scene, and inflates
  agreement.
* **`v4` and `v5` are negative criteria.** A pass requires them to be `False`,
  which is why the pass rule is a mixed-polarity conjunction rather than a
  simple `all()`. The polarity is declared once in `CRITERIA` and used
  everywhere, so a table cannot quietly invert a criterion.

**Bounded retry.** At most `K = 2` extra attempts:

```python
from clas.quality import run_with_retry
outcome = run_with_retry(generate, judge, max_attempts=3)
```

[`run_with_retry`](../clas/quality/retry.py) is deliberately separate from the
generators so that the same policy wraps the normal branch, and so the "no VLM
check" ablation arm passes `judge=None`, which collapses to one attempt.

Three behaviours follow from that policy:

* a **failure is kept** by default (`keep_failures=True`), flagged in the record,
  because a dataset builder usually wants to inspect it rather than lose it;
* if the **judge itself errors**, the image is accepted unscreened rather than
  discarded — an outage should not cost a valid sample, and the event is logged
  in `outcome.errors`;
* the last verdict is returned even on failure, so the record always carries the
  reason a sample was rejected.

## 3. Pixel-level mask construction (Sec. 3.3)

**Segmentation union.** For an image and a set of prompts:

```
Φ(I, {t_i}) = ⋃_i ⋃_j S_ij(I, t_i)                          (Eq. 3)
```

`Clean(·)` applies morphological opening (7×7) and a minimum-area filter
(θ = 50 px). Implemented in
[`clas/masking/postprocess.py`](../clas/masking/postprocess.py); the segmentation
itself is behind the `Segmenter` protocol in
[`clas/masking/backends.py`](../clas/masking/backends.py).

**Scene-prior rule strategy (SRS).** Some categories admit a structural prior a
prompt cannot express, so the mask follows that prior instead of segmentation:

* *pushpins* — normal and anomalous images are aligned by a 3×5 grid and cells
  whose pin count changed are located. A decrease fills the whole cell and its
  pins as a convex hull; an increase marks only the pin instances that appeared.
  A missing divider marks the dividers that used to separate the cells the merged
  cell swallowed.
* *screw_bag* — for a decrease, segment the bag and subtract every surviving
  part, dilated to cover its attachment area (k_d = 9×9):

```
M_SRS = Fill( B_k \ ⋃_j Dilate(P_kj, k_d) )                 (Eq. 4)
```

Note the order: the hull is applied to the **bag**, then the parts are removed.
Filling after the subtraction would paint the parts straight back in — the
opposite of what the annotation should express, and a bug that is easy to write
and hard to notice. There is a regression test for it
(`test_bag_minus_parts_subtracts_the_parts`).

* *breakfast_box* — a compartment is a container, so a proportion anomaly must
  cover the whole compartment rather than the pixels whose colour moved.
* *splicing_connectors* — a broken or re-routed cable segments poorly, so the
  change is measured inside the cable region of the *normal* image, where the
  geometry is known, and the two connectors are compared by area to find the
  asymmetric side.

**Symmetric-difference strategy (SDS).** For quantity, colour and liquid-level
changes the anomaly *is* the part of the scene present in one image and not the
other:

```
M_SDS = Clean( Φ_norm,k ⊕ Φ_gen,k )                         (Eq. 5)
```

**Position-union strategy (PUS).** A displacement has two ends, so both the
origin and the destination must be labelled:

```
M_PUS = Φ(I_norm,k, T) ∪ Φ(I_gen,k, T)                      (Eq. 6)
```

**Change-hint instance-selection strategy (CIS).** Under the low-light, blurry
and mesh-background conditions of VID-AD, segmentation alone is unreliable, so
the mask is anchored on a change hint computed from the image pair:

```
H      = α·(ΔL + ΔE) + β·ΔAB                                (Eq. 7)
ΔL     = |L_norm − L_gen|                                   (Eq. 8)
ΔAB    = (|A_norm − A_gen| + |B_norm − B_gen|) / 2          (Eq. 9)
ΔE     = |E_norm − E_gen|                                   (Eq. 10)
H_bin  = Clean( 1(H > τ), θ_h )                             (Eq. 11)
M_CIS  = ⋃_{j : overlap(S_kj, H_bin) > δ} S_kj              (Eq. 12)
```

with α = 0.3 and β = 0.7. The luminance and edge terms share α because both
respond to the same intensity discontinuity; the chromatic term receives the
larger weight because it is the most stable cue under low light and cluttered
capture.

`overlap(S, H) = |S ∩ H| / |S|`, and δ = 0.7 for every scene and condition: an
instance is kept only if at least 70% of its area falls inside the change hint,
which suppresses instances that merely touch the edited region.

The threshold τ and minimum area θ_h are adjusted per imaging condition
(`CONDITION_PROFILES` in [`clas/masking/change_hint.py`](../clas/masking/change_hint.py)):
τ = 10 / θ_h = 15 for low light, τ = 16 / θ_h = 25 for cable and mesh
backgrounds, τ = 12 / θ_h = 20 for the blurry condition.

When nothing passes the overlap test, CIS falls back to the largest clean change
component instead of returning an empty mask. An empty mask would silently poison
the training set that later consumes it, so "nothing found" is treated as a
failure to localise, not as "no anomaly".

## Where the numbers come from

| Reported quantity | Computed by |
|---|---|
| Screening pass rate (Table 1) | `clas.evaluation.screening.pass_rates` |
| First-round rate per class (Table 5) | `clas.evaluation.screening.first_round_pass_rates` |
| Constraint fidelity (Table 4) | `clas.evaluation.fidelity.fidelity_score` |
| Mask agreement (Table 6) | `clas.evaluation.masks.overlap` |
| LPIPS / FID / KID (Tables 2, 3) | `clas.evaluation.quality` |
| Ablation paired tests (Table 7) | `clas.evaluation.stats` |
| Cost (Table 9) | `clas.cli.report` / `tools/ablation_report.py` |

## Design notes

**Why records rather than a database.** Every stage appends to JSONL and every
stage can be re-run over existing records. A run that dies halfway loses at most
the in-flight sample, and the mask builder, the report and the ablation all
consume the same records, so there is exactly one description of what was
generated.

**Why the strategy map is data, not code.** Mask strategy is a per-anomaly-type
decision that changes as scenes are added. Keeping it in JSON means adding a
category is a data edit plus, at most, one function in `prior_rules.py` — never a
change to a dispatcher.

**Why the segmentation backend is a protocol.** SAM 3 needs a GPU and a
checkpoint; unit tests need neither. The `ConstantSegmenter` stub makes the mask
post-processing and every strategy testable on a laptop, which is also why the
test suite runs on a fresh clone.
