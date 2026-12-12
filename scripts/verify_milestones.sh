#!/bin/sh
# Run from the repository root with the pinned upstream and physical archive.
set -eu
upstream=${1:?provide path to local-native-computing}
dataset=${2:?provide path to workneh-tanks.zip}
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests
sh scripts/verify_core.sh "$upstream"
sh scripts/verify_next_stage.sh "$upstream"
for module in hardware_leak_study hardware_leak_clock_alignment_study hardware_leak_clock_receipts_study; do
    python -m "local_self_modeling.$module" verify --dataset "$dataset"
done
python -m local_self_modeling verify --study physical-evidence-audit results/physical-evidence-audit.json.gz
