<div align="center">

# CLAS

**Constraint-Guided Logical Anomaly Synthesis with Instruction-Following Editing and VLM-based Quality Control**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Paper](https://img.shields.io/badge/paper-Journal%20of%20Electronic%20Imaging-blue)](#citation)

[English](README.md) | [简体中文](README.zh-CN.md)

</div>

---

A **logical anomaly** is not a scratch or a dent: it is a violation of a rule over
objects — the wrong number of parts, the wrong category, the wrong position, the
wrong arrangement. Such a violation lives in the *scene layout*, not in the local
texture, so it cannot be produced by pixel-level perturbation and cannot be
described to a text-to-image model as a defect.

CLAS casts the task as **constrained instruction-based editing**. A single logical
rule is drawn from a seven-class taxonomy, written as a structured prompt with
negative constraints, applied to a normal image by an instruction-following
editing model, screened by a vision-language judge under a bounded retry, and
finally annotated with a pixel-level mask built by SAM 3 plus scene-specific
rules.

<div align="center">
  <img src="assets/framework.png" alt="CLAS framework: (a) logical anomaly synthesis, (b) synthetic image fidelity evaluation, (c) downstream logical anomaly detection" width="100%">
</div>

**Overview of the framework** (Fig. 2). **(a) Logical anomaly synthesis.** Unified normal and
anomalous prompts are fed to GPT-Image-2; Qwen-VL-Max audits each candidate against the
abnormal/normal validation prompts and triggers a bounded regeneration; qualified images are
segmented by SAM 3 with manual verification to yield ground-truth masks. **(b) Synthetic image
fidelity evaluation.** LPIPS measures perceptual similarity to real anomalies; FID and KID measure
distribution alignment. **(c) Downstream logical anomaly detection.** The synthetic images are used
for training enrichment and, separately, as a supplementary test distribution.

The pipeline in the code follows exactly this order:

```
normal image ──▶ GPT-Image-2 (5-part prompt) ──▶ Qwen-VL-Max (v1..v5)
                                                        │
                                          pass ◀────────┴────────▶ fail ── regenerate (K = 2)
                                            │
                                            ▼
                                   SAM 3 + scene rules ──▶ pixel mask
```

## What is in here

| Module | What it does |
|---|---|
| `clas/prompts` | The seven-class taxonomy, prompt libraries for MVTec LOCO AD and VID-AD, the five-part prompt builder, and the negative-constraint stripper used by the ablation |
| `clas/generation` | Dataset discovery, the editing client, and the anomaly and normal generators with the bounded retry |
| `clas/quality` | The Qwen-VL-Max five-criterion judge and the retry policy |
| `clas/masking` | The SAM 3 backend, the four mask strategies (SRS / SDS / PUS / CIS), the change hint, and the scene-prior rules |
| `clas/evaluation` | IoU / Dice, constraint fidelity (SSIM, PSNR, leakage, locality), FID / KID / LPIPS, screening rates, paired significance tests |
| `tools/` | Case selection, the ablation report, prompt auditing and mask agreement |

## Install

```bash
git clone https://github.com/Stoveqin/CLAS.git
cd CLAS

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core + metrics
pip install -e .                          # the `clas` command

python scripts/check_env.py               # verify what is available
```

Mask construction additionally needs **SAM 3** and its checkpoint:

```bash
git clone <official-sam3-repo> ../sam3
pip install -e ../sam3
mkdir -p checkpoints && cp /path/to/sam3.pt checkpoints/
```

## Credentials

The API keys are read from environment variables. The YAML configs contain no
credentials, only the name of the variable to read (`api_key_env`).

```bash
cp .env.example .env        # then edit .env
set -a && source .env && set +a
```

| Variable | Purpose |
|---|---|
| `CLAS_EDIT_API_KEY` | Instruction-following editing model (GPT-Image-2 compatible) |
| `CLAS_JUDGE_API_KEY` | Vision-language judge (Qwen-VL-Max compatible) |
| `CLAS_EDIT_BASE_URL` | Optional endpoint override |
| `CLAS_JUDGE_BASE_URL` | Optional endpoint override |

Both endpoints are OpenAI-style `/chat/completions` routes, so any compatible
provider works: point `base_url` at it and set the key.

## Quick start

```bash
# 0. see what would be generated, without spending anything
python -m clas gen --library mvtec_loco --dry-run --scenes breakfast_box

# 1. inspect the prompt library and the constraint coverage
python -m clas prompts --scene pushpins

# 2. generate anomalous images (VLM check + bounded retry on by default)
python -m clas gen --config configs/loco.yaml --library mvtec_loco \
    --normal-root ../data/MVTecLOCO --output-root outputs/loco/images

# 3. build pixel-level masks with SAM 3
python -m clas mask --config configs/loco.yaml \
    --normal-root ../data/MVTecLOCO --mask-root outputs/loco/masks

# 4. screening rates straight from the records (no API calls)
python -m clas report --records outputs/loco/images/*/metadata.jsonl \
    --out outputs/loco/reports/screening.md

# 5. constraint fidelity, locality and mask agreement
python -m clas eval --config configs/loco.yaml \
    --records outputs/loco/images/*/metadata.jsonl \
    --out outputs/loco/reports/eval.json
```

Or run the whole thing with the provided scripts:

```bash
bash scripts/run_loco.sh
bash scripts/run_vidad.sh
```

## Generated results

Across the five MVTec LOCO AD categories the violated rule differs per category
while the generator behaviour does not: compartment composition for Breakfast Box,
label placement, liquid level and colour for Juice Bottle, cable number, colour
and positional symmetry for Splicing Connectors, and part count and type for
Pushpins and Screw Bag.

<div align="center">
  <img src="assets/anomalies.png" alt="Generated anomalous images across the five MVTec LOCO AD categories" width="100%">
</div>

*Fig. 7 — Generated anomalous images on MVTec LOCO AD.* For VID-AD the same
prompt template stays effective across ten scenes and four additional imaging
variants, several involving low-light, blurry or cluttered capture.

## The seven constraint classes

Every anomaly type maps to exactly one family, which is the interface between
prompt design, mask construction and evaluation:

| Class | Discrete / continuous | Example |
|---|---|---|
| **Quantity** | discrete | one almond missing, one pushpin too many |
| **Placement** | continuous | a label moved to the wrong region |
| **Category** | discrete | a nectarine replaced by an orange |
| **Order** | discrete | left and right compartments swapped |
| **Relation** | discrete | a cable no longer matching its terminal |
| **Length** | continuous | a screw visibly too short |
| **Color** | continuous | the liquid turned blue |

`Mixed` marks compound violations that break two constraints at once (VID-AD's
`Mix` types).

What makes this different from structural-anomaly generators is the *form of
control*. MIRAGE generates from a free text prompt, so it covers defects broadly
but has little numerical control over continuous attributes; GAA conditions
diffusion on an anomaly region, which places the edit precisely but requires that
region as an input; ComGEN conditions on component structure, which gives rigorous
component-level logic at the cost of a dependency on reliable segmentation. CLAS
does not require a manually annotated anomaly mask or a predefined component
inventory.

```python
from clas.taxonomy import default_taxonomy, CONSTRAINT_CLASSES

taxonomy = default_taxonomy()
taxonomy.of("LOCO", "breakfast_box", "almonds_missing")   # 'Quantity'
taxonomy.of("LOCO", "breakfast_box", "杏仁缺失")            # 'Quantity'
taxonomy.of("VID-AD", "Balls", "Mix")                      # 'Mixed'
```

## The five-part prompt

```python
from clas.prompts import StructuredPrompt

prompt = StructuredPrompt(
    instruction="Remove",
    target="the mixed area in the lower part of the right compartment",
    change="all almonds",
    negative=["do not add oatmeal or any other ingredient",
              "keep the fruit and the upper cereal unchanged"],
).render()
```

Part 4 (negative constraints) is what keeps the edit inside its target. It is
also the factor the paper's headline ablation removes — and because that has to
be done on free-form prompt text, the stripper is rule-based and **auditable**:

```python
from clas.prompts.negative import strip_negative

strip_negative(
    "Remove only the almonds from the right compartment; "
    "do not add oatmeal; keep the fruit unchanged."
).stripped
# 'Remove only the almonds from the right compartment'
```

Every removed clause is recorded, and `tools/audit_prompts.py` reports any
prompt that would leave an ablation arm identical to the full one.

## Pixel-level masks

Four strategies, chosen per anomaly type in
[`clas/masking/data/strategy_map.json`](clas/masking/data/strategy_map.json):

| Strategy | Rule | Used for |
|---|---|---|
| **SDS** | `Clean(Φ_norm ⊕ Φ_gen)` | quantity, colour, liquid level — the difference *is* the anomaly |
| **PUS** | `Φ_norm ∪ Φ_gen` | displacement — both the origin and the destination must be labelled |
| **CIS** | keep instances with `overlap(S, H) > δ` | VID-AD low-light / blurry / mesh, where segmentation alone fails |
| **SRS** | a scene-specific structural prior | pushpins grid cells, the screw-bag "bag minus parts" rule, breakfast-box compartments, splicing connectors |

The code also has `OBJ`, which is not a fifth method but the degenerate case of
the segmentation union — `Clean(Φ_norm)` with no differencing. It is kept as an
explicit entry so that "this anomaly has no region in the edited image" is a
recorded decision rather than a silent fallback branch.

How the bundled libraries distribute them:

| Dataset | SDS | PUS | CIS | SRS | OBJ |
|---|---|---|---|---|---|
| MVTec LOCO AD (51 types) | 5 | 8 | 0 | 25 | 13 |
| VID-AD (30 types) | 0 | 0 | 29 | 1 | 0 |

`Φ(I, T)` is the union over prompts of the union over SAM 3 instances, and
`Clean(·)` is morphological opening plus a minimum-area filter.

Because the mask is produced from the same prompt as the anomaly, it can be
targeted at a chosen constraint type rather than only localising whatever
happened to change:

<div align="center">
  <img src="assets/fig6_anomalies_and_masks.png" alt="Generated anomalous images and their pixel-level masks across constraint types" width="100%">
</div>

*Fig. 6 — Generated anomalous images and their pixel-level masks.* Top: the five
MVTec LOCO AD categories. Bottom: VID-AD scenes under four capture conditions
(blurry, low-light, cable background, mesh background). For VID-AD, whose
original release provides anomaly labels without pixel-level masks, this supplies
the missing masks while keeping the original images and scenes.

```python
from clas.masking import MaskBuilder, load_strategy_map
from clas.config import load_config

builder = MaskBuilder(load_config("configs/loco.yaml"))
records = builder.build_from_metadata("outputs/loco/images/breakfast_box/metadata.jsonl")
print(records[0].strategy, records[0].area, records[0].covered)
```

## Evaluation

```bash
# mask agreement against independently drawn references
python tools/mask_agreement.py \
    --manifest outputs/loco/masks/masks.jsonl \
    --reference-root references/loco

# LPIPS / FID / KID against the real anomalous set
python -m clas quality --synthetic outputs/loco/images/breakfast_box/almonds_missing \
    --real ../data/MVTecLOCO/breakfast_box/test/logical_anomalies \
    --out outputs/eval/quality.json
```

Qualitatively, the baselines introduce distorted structures, unnatural boundaries
and background artifacts, while CLAS modifies only the target logical factor and
leaves the rest of the scene intact. The generation stage also runs with
open-weight editing models — the prompts, VLM screening criteria and mask
construction are unchanged — but compared with GPT-Image-2, Qwen-Image-Edit
occasionally introduces unintended modifications or misses the requested change,
and Flux-2 may alter regions beyond the specified targets.

Two conventions differ from what a reader might assume:

* **Constraint fidelity is per region.** SSIM and PSNR are reported inside the
  target, outside it, and over the whole image. A healthy global SSIM can hide
  an edit smeared over the entire scene, which is exactly the failure the
  negative constraints exist to prevent.
* **First-round and final pass rates are different numbers.** The per-class
  table uses the first-round rate before any retry; the per-category table uses
  the final rate after the bounded retry.

## Ablation

Three arms on the same matched cases, so every comparison is paired:

| Arm | Configuration |
|---|---|
| `full` | original prompt, VLM judge, bounded retry (`K = 2`) |
| `noneg` | negative-constraint clauses removed, everything else identical |
| `noqc` | original prompt, single attempt, no judge |

```bash
python tools/select_cases.py --records outputs/loco/images/*/metadata.jsonl \
    --per-scene 6 --out cases.jsonl
bash scripts/run_ablation.sh
```

Reports use Wilcoxon signed-rank for continuous metrics and an exact McNemar
test for pass rates, with a bootstrap confidence interval on the effect size.
SSIM is reported but is *not* the headline: in this setting it is not
significant while PSNR and leakage are, and a paper that reports only SSIM would
be hard to reproduce.

## Repository layout

```
clas/
  prompts/     taxonomy-backed libraries, five-part builder, negative stripper
  generation/  dataset discovery, editing client, anomaly + normal generators
  quality/     five-criterion VLM judge, bounded retry
  masking/     SAM 3 backend, change hint, four strategies + OBJ, scene rules
  evaluation/  overlap, fidelity, locality, FID/KID/LPIPS, statistics
  cli/         gen · mask · eval · quality · prompts · ablate · report
configs/       YAML configs for MVTec LOCO AD and VID-AD
docs/          method, datasets, masking, reproduction
tools/         case selection, ablation report, auditing, mask agreement
scripts/       end-to-end shell scripts
tests/         unit tests (no API key, no GPU required)
examples/      example case list and negative-strip review tables
assets/        figures from the paper (rendered in this README)
```

## Tests

```bash
pytest                       # 220 unit tests, no API key and no GPU needed
pytest -q tests/test_masking.py
python tools/audit_prompts.py
```

The suite runs entirely offline: the segmentation backend has a deterministic
stub, and the judge is tested through a fake client, so a fresh clone can be
verified before any credentials exist.

## Datasets

CLAS is evaluated on **MVTec LOCO AD** and **VID-AD**. Neither dataset is
redistributed here; download them from their official sources and lay them out
as described in [docs/datasets.md](docs/datasets.md).

The generated dataset follows the layout described in
[docs/datasets.md](docs/datasets.md): one directory per anomaly type, a
`metadata.jsonl` next to the images, and masks in a parallel tree. `Fig. 6` in
the masking section shows generated anomalies together with their masks.

## Citation

```bibtex
@article{gao2026clas,
  title   = {CLAS: Constraint-Guided Logical Anomaly Synthesis with
             Instruction-Following Editing and VLM-based Quality Control},
  author  = {Gao, Haidong and Lu, Ziqin and Yu, Zhangyi and Lao, Zhengye and
             Tan, Xu and Dang, Yuanjie and Chen, Peng and Liang, Ronghua},
  journal = {Journal of Electronic Imaging},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE). The bundled prompt libraries are
derived from the authors' own annotations and are covered by the same license.

## Acknowledgements

This work was supported by the National Natural Science Foundation of China
under Grant 62406287.
