# Run the three-arm ablation.
#
#   export CLAS_EDIT_API_KEY=...   CLAS_JUDGE_API_KEY=...
#   bash scripts/run_ablation.sh
#
# Every arm runs on the same matched cases (see examples/cases.example.jsonl and
# tools/select_cases.py), so all comparisons are paired. Records are appended to
# outputs/ablation/records/{arm}.jsonl and the run is resumable.

set -euo pipefail

cd "$(dirname "$0")/.."

CASES=${CASES:-examples/cases.example.jsonl}
WORKERS=${WORKERS:-4}
OUT=outputs/ablation

: "${CLAS_EDIT_API_KEY:?set CLAS_EDIT_API_KEY (see .env.example)}"
: "${CLAS_JUDGE_API_KEY:?set CLAS_JUDGE_API_KEY (see .env.example)}"

echo "== arm 1/3: full (prompt + VLM check + retry) =="
python -m clas ablate --cases "$CASES" --arm full \
  --out-root "$OUT" --workers "$WORKERS"

echo "== arm 2/3: no negative constraints =="
python -m clas ablate --cases "$CASES" --arm noneg \
  --out-root "$OUT" --workers "$WORKERS"

echo "== arm 3/3: no VLM check, single attempt =="
python -m clas ablate --cases "$CASES" --arm noqc \
  --out-root "$OUT" --workers "$WORKERS"

echo "== report =="
python tools/ablation_report.py --root "$OUT" --out "$OUT/ABLATION.md"

echo "done: $OUT/ABLATION.md"
