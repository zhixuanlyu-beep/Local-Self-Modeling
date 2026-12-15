# Frozen CTU wheel test: fixed-prefix outcome proxy did not transfer

[Protocol](CTU_WHEEL_TERMINAL_LABEL_PROTOCOL.md) frozen at 9a70f27 and scorer frozen at 5f66722 before reading any released rows. The sole ingestion adjustment d8fcba0 normalizes capitalization in the actual CSV headers, not scoring features. [Published CTU CSV](https://zenodo.org/records/13641620) matches its MD5; report SHA-256 and matrices are in [replay JSON](../results/ctu-wheel-terminal-label.json). All 524 records passed structural validation. Main comparison uses only 260 human-labelled instances. Day 5 had 30 failures and 30 successes (physical defect augmentation); day 6 had 143 failures and 57 successes (not marked augmented). All were eligible at every fixed prefix.

| Train → held-out day | Ordered 128: balanced correct fraction | Ordered 128: failure called success | Ordered 128: success called success | Permuted 128: balanced | Full-record: balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 → 6 | 49.17% | 40/143 | 15/57 | 48.29% | 47.41% |
| 6 → 5 | 48.33% | 17/30 | 16/30 | 48.33% | 43.33% |

Both ordered primary rows had zero abstentions and were independently replayed with NumPy instead of the standard-library evaluator. Always choosing failure has a 50% equal-class benchmark and falsely confirms none, while not confirming any real successes. The frozen training-majority baseline abstained on 5→6 (balanced training tie); on 6→5 it gave 50%. The length-only offline comparator gave 49.08% and 38.33% respectively. Ordered 64 and 256 alternatives did not exceed 50% either. The fixed matched dimension time-order permutation barely changed primary aggregate scores; that is not a test of every representation or evidence individual predictions were identical.

Interpretation: this predeclared simple force/torque summary is not a cross-day certificate of physical seating. More of the same record did not rescue it. The label comes from a distinct human assessment but the archive contains one force/torque transducer, no trusted fault onset timing, no pilot/controller intervention and no physical part IDs; reused components, augmentation and unknown pallet dependency do not permit part-independence or error estimates from the number of sample rows. Do not tune on these two scored days and call the result blind. A different frozen fixture with known initial state and visible/independent endpoint can test whether action-switch effects generalize.

Reproduce with `python scripts/ctu_wheel_terminal_label.py /path/to/ForceTorqueTimeSeries.csv | cmp - results/ctu-wheel-terminal-label.json`.
