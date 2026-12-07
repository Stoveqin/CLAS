# Reproducing the paper

This is the order that works and the numbers to compare against. Every stage is
resumable, so an interrupted run can be restarted.

## 0. Check the install

```bash
python scripts/check_env.py
pytest -q                       # 216 tests, no key and no GPU needed
python tools/audit_prompts.py   # prompt libraries are consistent
```

If `pytest` fails, fix it first; the downstream numbers depend on it.

## 1. Credentials and a smoke test

```bash
cp .env.example .env && ${EDITOR:-vi} .env
set -a && source .env && set +a

# one scene, one type, two images: costs a handful of calls
python -m clas gen --library mvtec_loco --scenes breakfast_box \
    --types almonds_missing --max-images 2 --output-root outputs/smoke
```

Inspect `outputs/smoke/breakfast_box/metadata.jsonl`: `passed` should be `true`
and the `judge` block should carry all five criteria. If the images miss the
anomaly, fix the prompt before scaling up — a wrong prompt costs the same as a
right one.

## 2. Full generation

```bash
bash scripts/run_loco.sh
bash scripts/run_vidad.sh
```

The paper's setup:

| Benchmark | anomalous | normal | per source image |
|---|---|---|---|
| MVTec LOCO AD | 1000 | 500 | 1 anomaly variant |
| VID-AD | 500 | 300 | 3 anomaly variants (one per constraint dimension) |

Each anomalous image is paired with a pixel-level mask.

Inputs are resized to a longest side of 1024 px and sent as JPEG at quality 90.
`K = 2` extra attempts are allowed after a failed check, so a source image costs
at most three generation calls and three judge calls.

## 3. Masks

```bash
python -m clas mask --config configs/loco.yaml \
    --normal-root ../data/MVTecLOCO --mask-root outputs/loco/masks
```

Check `outputs/loco/masks/mask_summary.json`: a high `n_empty` means the strategy
map needs attention for some type, not that the thresholds are wrong. See
[docs/masking.md](masking.md#debugging-a-bad-mask).

## 4. Tables

| Table | What it reports | Command |
|---|---|---|
| 1 | screening pass rate per category, VLM vs human | `clas report` |
| 2, 3 | LPIPS / FID / KID per category and scene | `clas quality` |
| 4 | constraint fidelity, full / inside / outside | `clas eval` |
| 5 | per-class pass rate and fidelity | `clas report` + `clas eval` |
| 6 | mask agreement against independent references | `tools/mask_agreement.py` |
| 7 | ablation, three arms on matched cases | `scripts/run_ablation.sh` |
| 9 | cost per arm | `tools/ablation_report.py` |

```bash
# Table 1 and 5 (no API calls)
python -m clas report --records outputs/loco/images/*/metadata.jsonl \
    --out outputs/loco/reports/screening.md --title "MVTec LOCO AD"

# Table 4
python -m clas eval --config configs/loco.yaml \
    --records outputs/loco/images/*/metadata.jsonl \
    --out outputs/loco/reports/eval.json

# Table 6
python tools/mask_agreement.py --manifest outputs/loco/masks/masks.jsonl \
    --reference-root references/loco --out outputs/eval/mask_agreement.json

# Tables 2 and 3, per category
python -m clas quality \
    --synthetic outputs/loco/images/breakfast_box/almonds_missing \
    --real ../data/MVTecLOCO/breakfast_box/test/logical_anomalies \
    --out outputs/eval/quality_breakfast_box.json
```

## 5. Ablation (Table 7 and 9)

```bash
python tools/select_cases.py \
    --records outputs/loco/images/*/metadata.jsonl \
    --per-scene 6 --out cases.jsonl

bash scripts/run_ablation.sh
```

The case list is stratified so each scene covers several mechanism buckets
(missing / extra / position / relation / replace / proportion) instead of six
copies of the most common type.

All three arms run on the same cases, so the report uses paired tests:

* Wilcoxon signed-rank for PSNR, SSIM, leakage and locality;
* exact McNemar for pass rates;
* a bootstrap CI on each effect size.

## Numbers to compare against

| Quantity | Paper |
|---|---|
| Screening pass rate, MVTec LOCO AD (VLM / human) | 96.4% / 94.4% |
| Screening pass rate, VID-AD (VLM / human) | 97.3% / 96.7% |
| Mask IoU mean, MVTec LOCO AD | 0.9184 |
| Mask Dice, MVTec LOCO AD | 0.9352 |
| Mask IoU mean, VID-AD | 0.7023 |
| Median manual correction | 1.82% of image area |
| Non-target SSIM (LOCO / VID-AD) | 0.8977 / 0.9215 |
| Target SSIM (LOCO / VID-AD) | 0.5816 / 0.4864 |
| Cost per accepted image | 43.1 s |

Small deviations are expected: the serving versions of the editing model and the
judge change over time, and both are closed endpoints. The paper's numbers were
produced against the versions cited in Sec. 4.1.

## Known sources of variation

**Model drift.** Both endpoints are versioned services. Re-running the same
prompt a week later can change the latency by 4–8 s and occasionally the outcome.
This is why the ablation interleaves the three arms rather than running them in
blocks: drift then affects all arms equally.

**Judge permissiveness.** The VLM is slightly more permissive than the human
inspectors. In the reported runs every image it rejected was also rejected by a
human, so it does not discard usable samples — but the few false accepts mean the
pass rate is an upper bound, not an exact human agreement figure.

**Prompt drift in translation.** The Chinese and English libraries are the same
annotation in two languages, and `tools/audit_prompts.py` checks that structure
and placeholders agree. The reported numbers use the Chinese originals, which is
what the editing model was tuned against.

## Offline checks you can run any time

```bash
# prompt library sanity
python tools/audit_prompts.py --coverage

# what the ablation would strip, per prompt
python tools/strip_negative_prompts.py --library mvtec_loco --show 5

# the strip review tables shipped in the repo
less examples/review_mvtec_loco_noneg.md
less examples/review_vid_ad_noneg.md
```

The review tables show exactly which clauses the `noneg` arm loses, which is what
a reviewer will ask about.
