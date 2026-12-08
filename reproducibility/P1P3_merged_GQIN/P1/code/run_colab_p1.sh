#!/usr/bin/env bash
# Paper 1 on one Colab session: shard $1 of $2 (independent: own LR selection + 5 seeds), device chosen per pair.
set -e
cd /content/p1 && unzip -qo p1_bundle.zip && cd code
export PAIR_SHARDS=$2 PAIR_SHARD_ID=$1 STEPS=1500 STEPS_LR=500 WORKERS=${3:-3} RESULTS=../results RESULTS_LR=../results_lr PYTHONUNBUFFERED=1
mkdir -p ../results ../results_lr
python bench_shard.py ../results/device_map_s$1.json
DEVICE_MAP=../results/device_map_s$1.json python -u run_all.py
echo "PIPELINE FINISHED"
