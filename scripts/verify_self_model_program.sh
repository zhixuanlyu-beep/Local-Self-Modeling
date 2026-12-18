#!/bin/sh
# Run from the repo root with the pinned IC checkout.
set -eu
upstream=${1:?provide path to local-native-computing}
for study in irreversible-certification self-model-frontier autonomous-composition causal-self-model cross-mechanism-holdout
do
    python -m local_self_modeling verify --study "$study" --upstream "$upstream" "results/$study.json.gz"
done
python scripts/audit_self_model_program.py
