# End-to-end run on MVTec LOCO AD.
#
#   export CLAS_EDIT_API_KEY=...   CLAS_JUDGE_API_KEY=...
#   bash scripts/run_loco.sh [--dry-run]
#
# Every step is resumable: generated files are skipped on a second run, so an
# interrupted job can simply be restarted.

set -euo pipefail

cd "$(dirname "$0")/.."

ROOT=${CLAS_DATA_ROOT:-../data}
CONFIG=configs/loco.yaml
OUT=outputs/loco

echo "== checking credentials =="
: "${CLAS_EDIT_API_KEY:?set CLAS_EDIT_API_KEY (see .env.example)}"
: "${CLAS_JUDGE_API_KEY:?set CLAS_JUDGE_API_KEY (see .env.example)}"

echo "== 1. anomalous images =="
python -m clas gen \
  --config "$CONFIG" \
  --library mvtec_loco \
  --normal-root "$ROOT/MVTecLOCO" \
  --output-root "$OUT/images" \
  --mode anomaly \
  --samples-per-image 1 \
  "$@"

echo "== 2. normal variants (training enrichment) =="
python -m clas gen \
  --config "$CONFIG" \
  --library mvtec_loco \
  --normal-root "$ROOT/MVTecLOCO" \
  --output-root "$OUT/images_normal" \
  --mode normal \
  --normal-variation relayout \
  "$@"

echo "== 3. pixel-level masks =="
python -m clas mask \
  --config "$CONFIG" \
  --normal-root "$ROOT/MVTecLOCO" \
  --mask-root "$OUT/masks"

echo "== 4. screening rates =="
python -m clas report \
  --records "$OUT/images"/*/metadata.jsonl \
  --out "$OUT/reports/screening.md" \
  --title "CLAS / MVTec LOCO AD"

echo "== 5. constraint fidelity and mask agreement =="
python -m clas eval \
  --config "$CONFIG" \
  --records "$OUT/images"/*/metadata.jsonl \
  --out "$OUT/reports/eval.json"

echo "done: $OUT"
