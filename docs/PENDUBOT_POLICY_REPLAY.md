# Physical Pendubot policy replay

## Frozen protocol

Use only the 30 V1 real-system Pendubot trials from [DFKI d297fca](https://github.com/dfki-ric-underactuated-lab/real_ai_gym_leaderboard/tree/d297fca4fc36faca2560dc27ca33d9f90ee9aea6/data/pendubot/real_system). Three controllers, ten trials each; the public aggregate counts 8/10, 4/10, 10/10 are known, but no terminal outcomes for the exact-start stratum were inspected in preparing the protocol. This is archive replay, not a blind trial. Primary endpoint: end height strictly greater than 0.45 m at the last measured sample, provided the record reaches 9.95–10.05 s. Use measured position, not filtered or target fields; down is zero and q2 relative, so h = −0.2 cos(q1) −0.3 cos(q1+q2). Also report strictly above 0.45 continuously from first sampled time at or after 9.0 s as a separate descriptive stability check, and report actual last-time ranges. No silent substitution for short trials or different thresholds.

Report both full and exact recorded-start counts. The exact group is frozen before scoring: iLQR 02/03/06/07/08/09, SAC 05/08/09, MC-PILCO 03/05/07. All four numeric measured initial coordinates must match. Within these 12 runs, terminal pose cannot enter pre-choice features; all starts present the same recorded coordinates. Ordinary-variable full group only checks leaderboard reproducibility. For the exact-start group, use leave-one-per-controller-out (6 × 3 × 3 = 54 folds), rank remaining training by fraction passing terminal gate (ties in fixed order iLQR, SAC, MC-PILCO), score chosen policy on its own held-out trial. Contrast with per-controller scores and uniform weighting of candidates. Folds overlap; do not report 54 independent runs or significance. Use identical hardware protocol as archive-described but do not assume unrecorded conditions or random policy assignment. No future commands or controller internals are permitted as predictors for initial selection.

Decision gate: even differing measured policy outcomes do not establish one-step torque causality or transferable selection. A single recorded state and goal cannot show that a chooser adapts to different tasks. Archive checksum and schema verification precede scoring.

### Timing audit amendment (before evaluating any terminal angle or score)

Seven traces terminate before 9.95 s, including two in the matched stratum. The primary geometric outcome for those rows is missing, not a failure and not an extrapolated value. Report observed passes / complete records and an all-attempt identification interval [passes / all, (passes + missing) / all]. Separately, replay the leaderboard's explicit per-trial success status against geometry wherever both are defined. For favorite-policy scoring, use the official all-attempt success label as the operational outcome, with a secondary geometry-only bound for the selected held-out runs. Report leaderboard failures on truncated rows as official statuses, not observed 10 s heights. No endpoint threshold or matched subset changes.

## Results

All 30 trajectories and 30 score rows match the pinned Git blob hashes.
The official all-attempt labels reproduce 8/10, 4/10, and 10/10. Last logged time ranges from 1.204 to 10.000 seconds; the seven early stops are one iLQR and six SAC. Geometry and official success agree on all 23 traces reaching the timing gate. They agree for the final-second stability check on those complete traces as well. The seven incomplete records were scored as failures by the leaderboard, but do not carry observed 10-second heights.

| Policy | All geometry pass / observed | All geometric rate bounded over attempts | Exact-start official | Exact geometry pass / observed | Exact geometric rate bounded over attempts |
|---|---:|---:|---:|---:|---:|
| iLQR + TVLQR/LQR | 8/9 | 8/10–9/10 | 6/6 | 6/6 | 6/6 |
| SAC + LQR | 4/4 | 4/10–10/10 | 1/3 | 1/1 | 1/3–3/3 |
| MC-PILCO | 10/10 | 10/10 | 3/3 | 3/3 | 3/3 |

The training-only favorite ties between iLQR and MC-PILCO in all 54 matched folds. The frozen tie-break picks iLQR every time and gets 54/54 official successes, all also verified geometrically. This reuses six successful held-out iLQR runs, not 54 independent runs; the uniform-controller operational success is 7/9 under the empirical equal-policy mixture. Thus the dataset is useful as a real replay and a baseline check, but the specified initial state/goal offer no demonstrated headroom for a more sophisticated choice. In particular, the same-start SAC gap is in official completion outcomes, not an independently observed difference in terminal height among all attempts.

Run `python scripts/pendubot_policy_replay.py PATH`, where PATH holds the three controller directories with `experiment*/{trajectory,scores}.csv`. Compare the [archived result](../results/pendubot-policy-replay.json). Raw data were not copied into this repo. An independent NumPy replay using a trigonometric expansion checked all logged endpoint heights and complete-case labels. The companion V2 perturbation panel is a different regime, reports only one controller under perturbation, and should not be mixed into a matched three-policy causal contrast.
