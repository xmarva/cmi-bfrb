#!/usr/bin/env bash
# Collect the package and the trained artifacts into one folder that can be uploaded as a Kaggle dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
out=artifacts/kaggle_dataset
rm -rf "$out" && mkdir -p "$out/artifacts"
cp -R src/cmi_bfrb "$out/cmi_bfrb"
rm -rf "$out/cmi_bfrb/__pycache__"
cp artifacts/gbm_*_f*.txt artifacts/nn_*_s*_f*.pt artifacts/weights.json "$out/artifacts/"
du -sh "$out"
