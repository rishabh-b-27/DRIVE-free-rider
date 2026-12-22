#!/usr/bin/env bash
# 5 conditions x 10 seeds x 400 epochs. About 100 s per run on one CPU core.
set -e
cd "$(dirname "$0")"
for seed in $(seq 1 10); do
  for c in naive drive free_rider under_reporter steering_liar; do echo "$c $seed 400"; done
done | xargs -P "${JOBS:-2}" -L 1 python run_experiment.py
python mechanism.py
python make_figure.py
