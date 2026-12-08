#!/usr/bin/env bash
# P3 GQIN on Colab T4. data.npz (generated locally with stage gen) and tests.json are uploaded beside this script.
# Pilot + training run as two parallel workers (separate state files, merged before eval). Resumable: finished
# pilot/train runs are skipped on rerun.  Usage: bash run_colab.sh [OUT_DIR] [--quick]
set -e
cd "$(dirname "$0")"
OUT=${1:-out}
Q=${2:-}
mkdir -p "$OUT"
cp -n data.npz data_meta.json tests.json "$OUT"/ 2>/dev/null || true
worker() {  # $1 = models, $2 = state file
  python -u p3gqin.py --out "$OUT" --stage pilot --models "$1" --state "$2" $Q && \
  python -u p3gqin.py --out "$OUT" --stage train --models "$1" --state "$2" $Q
}
worker GQIN,GQIN-noT state_A.json > "$OUT/worker_A.log" 2>&1 &
PA=$!
worker QIN-noneq,CanonGNN,MPNN state_B.json > "$OUT/worker_B.log" 2>&1 &
PB=$!
wait $PA
wait $PB
cat "$OUT/worker_A.log" "$OUT/worker_B.log"
for s in merge eval report; do
  python -u p3gqin.py --out "$OUT" --stage $s $Q
done
echo "PIPELINE FINISHED"
