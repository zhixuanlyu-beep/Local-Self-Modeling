#!/bin/sh
# Replay the finite and native studies against the pinned upstream.
set -eu
upstream=${1:?provide path to local-native-computing}
for study in local-emergence free-cells outcome-memory active-outcomes goal-relation late-capacity; do
    python -m local_self_modeling verify --study "$study" "results/$study.json.gz"
done
for study in native-cycle native-cycle-closure native-overlap native-bounded native-credits native-goal-relation native-free-transfer; do
    python -m local_self_modeling verify --study "$study" --upstream "$upstream" "results/$study.json.gz"
done
