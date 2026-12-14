#!/bin/sh
# Replay the next-stage computational studies from the repository root.
set -eu
upstream=${1:?provide path to local-native-computing}
for study in joint-emergence joint-protection formation-barriers local-exploration undifferentiated-cells \
    undifferentiated-cells-timing undifferentiated-cells-formation cell-ablation \
    structural-recovery model-reuse structural-traps recovery-confirmations self-boundary boundary-minima model-of-model \
    rule-formation receipt-retention mutable-retention rule-transfer retention-budget \
    active-cells active-cell-bound active-cell-neighbors active-cell-five active-cell-five-search \
    active-cell-persistence active-cell-organization active-cell-parity active-cell-parity-timing \
    query-language query-language-residual query-acquisition query-ring local-rotors \
    query-policy cycle-learning cycle-receipts cycle-memory cycle-inference cycle-holdout cycle-components cycle-intersection cycle-rollback \
    active-cell-receipts active-cell-protection active-cell-latches active-cell-components \
    active-cell-locks active-cell-exits active-cell-detours active-cell-overwrite \
    active-cell-reset active-cell-shadow active-cell-reuse active-cell-second-tick active-cell-continuation \
    continuing-gate hold-competition hold-recurrence hold-schedule active-cell-hold \
    active-cell-paired active-cell-release active-cell-carry active-cell-factors \
    active-cell-forecast active-cell-forecast-control active-cell-forecast-carry \
    active-cell-forecast-scale active-cell-compact active-cell-compact-check \
    active-cell-erosion active-cell-erosion-map active-cell-erosion-sparse \
    erosion-address-trap erosion-address-depth erosion-prefix-trap \
    erosion-low-search erosion-perfect-exits erosion-one-frontier erosion-one-component erosion-permission-bound \
    permission-origin permission-routing permission-window mutable-permission route-transfer-bypass route-transfer \
    route-directed route-directed-extended route-restart-bound route-padding active-monotone active-monotone-repair \
    active-monotone-sharing active-monotone-sharing-repair active-monotone-sharing-flex \
    active-monotone-fold active-monotone-pairs active-monotone-release-alias active-monotone-release-sign \
    active-monotone-inplace active-monotone-decoder active-monotone-eighteen active-monotone-topology \
    active-monotone-five-code active-monotone-five-feedback active-monotone-five-constants \
    active-monotone-five-bound active-monotone-five-self \
    active-monotone-one-signal active-monotone-one-carry active-monotone-four-bound \
    compact-forecast-equivalence compact-drift-neighbors active-cell-width \
    active-cell-width-residual active-cell-width-retry; do
    python -m local_self_modeling verify --study "$study" "results/$study.json.gz"
done
for study in native-joint-emergence native-local-search native-autonomous-choice \
    native-reusable-router native-reusable-controller native-cyclic-scan native-rule-formation native-wide-formation \
    native-rule-reuse native-retention-budget native-lifetime native-lifetime-paired native-compact-forecast native-compact-changes native-compact-lowering native-compact-cost native-compact-loop native-eight-loop native-eight-composition native-query-ring native-loop-composition; do
    python -m local_self_modeling verify --study "$study" --upstream "$upstream" "results/$study.json.gz"
done
