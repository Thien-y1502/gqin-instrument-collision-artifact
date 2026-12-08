#!/usr/bin/env bash
# P3 local CPU run (4 parallel workers): faster than Colab T4 for this launch-bound model (measured 0.9 s/step on T4
# with 2 workers vs ~0.25 s/step per CPU core). data.npz and tests.json must already be in OUT. Resumable.
set -e
cd "$(dirname "$0")"
OUT=${1:-../results/run}
Q=${2:-}
worker() { python -u p3gqin.py --out "$OUT" --stage pilot --models "$1" --state "$2" $Q && python -u p3gqin.py --out "$OUT" --stage train --models "$1" --state "$2" $Q; }
worker GQIN state_A.json > "$OUT/worker_A.log" 2>&1 & PA=$!
worker GQIN-noT state_B.json > "$OUT/worker_B.log" 2>&1 & PB=$!
worker QIN-noneq state_C.json > "$OUT/worker_C.log" 2>&1 & PC=$!
worker CanonGNN,MPNN state_D.json > "$OUT/worker_D.log" 2>&1 & PD=$!
wait $PA; wait $PB; wait $PC; wait $PD
for s in merge eval report; do python -u p3gqin.py --out "$OUT" --stage $s $Q; done
echo "PIPELINE FINISHED"
