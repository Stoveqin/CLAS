# End-to-end run on VID-AD.
#
#   export CLAS_EDIT_API_KEY=...   CLAS_JUDGE_API_KEY=...
#   bash scripts/run_vidad.sh
#
# VID-AD pairs a base scene with four capture conditions (_Cable_BG, _Mesh_BG,
# _Low-light_CD, _Blurry_CD). They change appearance only, so the base scene's
# prompts are reused while the mask side adapts its change-hint thresholds. The
# mask step reads the condition off each task directory, so one pass covers all
# of them; use --conditions "" to restrict generation to white-background scenes.

set -euo pipefail

cd "$(dirname "$0")/.."

ROOT=${CLAS_DATA_ROOT:-../data}
CONFIG=configs/vidad.yaml
OUT=outputs/vidad

echo "== checking credentials =="
: "${CLAS_EDIT_API_KEY:?set CLAS_EDIT_API_KEY (see .env.example)}"
: "${CLAS_JUDGE_API_KEY:?set CLAS_JUDGE_API_KEY (see .env.example)}"

echo "== 1. anomalous images, every capture condition =="
python -m clas gen \
  --config "$CONFIG" \
  --library vid_ad \
  --normal-root "$ROOT/VID-AD" \
  --output-root "$OUT/images" \
  --mode anomaly \
  --conditions all \
  --samples-per-image 3 \
  "$@"

echo "== 2. normal variants =="
python -m clas gen \
  --config "$CONFIG" \
  --library vid_ad \
  --normal-root "$ROOT/VID-AD" \
  --output-root "$OUT/images_normal" \
  --mode normal \
  --conditions all \
  "$@"

echo "== 3. pixel-level masks (condition inferred per task dir) =="
python -m clas mask \
  --config "$CONFIG" \
  --normal-root "$ROOT/VID-AD" \
  --mask-root "$OUT/masks" \
  --metadata "$OUT/images/metadata.jsonl"

echo "== 4. screening rates =="
python -m clas report \
  --records "$OUT/images"/*/metadata.jsonl \
  --out "$OUT/reports/screening.md" \
  --title "CLAS / VID-AD"

echo "== 5. evaluation =="
python -m clas eval \
  --config "$CONFIG" \
  --records "$OUT/images"/*/metadata.jsonl \
  --out "$OUT/reports/eval.json"

echo "done: $OUT"
