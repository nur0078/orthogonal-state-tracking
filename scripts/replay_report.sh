#!/usr/bin/env bash
# Verify the archived study results without training or overwriting previous runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
out=$(mktemp -d runs/report.XXXXXXXX)
echo "Replaying evidence in $out"
sha256sum -c experiments/checkpoint010/raw.sha256 experiments/checkpoint017/raw.sha256
(cd experiments/checkpoint015 && sha256sum -c study007-predictions.sha256)
tar xzf experiments/checkpoint010/predictions.tar.gz -C "$out"
cp experiments/checkpoint010/*.json "$out/study006/"
python -m scripts.verify006 "$out/study006" > "$out/summary006.json"
cmp "$out/summary006.json" experiments/checkpoint010/summary.json
mkdir "$out/007" "$out/008"
tar xzf experiments/checkpoint015/study007-predictions.tar.gz -C "$out/007"
tar xzf experiments/checkpoint017/study008-predictions.tar.gz -C "$out/008"
cmp "$out/007/summary.json" experiments/checkpoint015/summary.json
python -m scripts.audit007 "$out/007"
python -m scripts.verify008 "$out/007" "$out/008" > "$out/summary008.json"
cmp "$out/summary008.json" experiments/checkpoint017/summary.json
echo "Study 006, 007 and 008 summaries agree with the archived predictions."
