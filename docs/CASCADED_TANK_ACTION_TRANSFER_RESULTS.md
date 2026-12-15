# Recorded pump actions improved transfer to the held-out waveform

[Protocol](CASCADED_TANK_ACTION_TRANSFER_PROTOCOL.md) predeclared at 3b7c37a; scorer committed at 1ec996b before reading numerical rows. [4TU physical dataset](https://doi.org/10.4121/12960104), original ZIP acquired through the authors' published dataloader path. The held-out sequence was 1,024 samples at four seconds; 50 outputs used only for initialization, then 974 recursively forecast without using measured test outputs. Pump command was available over the forecast interval as an exogenous waveform.

| Frozen model | Recorded-action RMSE (sensor V) | Shifted-action RMSE (sensor V) |
| --- | ---: | ---: |
| Last output held | 2.874 | 2.874 |
| Output history only, AR(8) | 2.109 | 2.109 |
| Command history only, FIR(32) | 1.213 | 2.557 |
| Output history plus mean command over 32 samples | 0.827 | 2.432 |
| Output history plus individually weighted command lags, ARX(8,32) | **0.619** | **2.580** |

The full ARX reduced whole-run RMSE by 70.6% relative to output-only AR; collapsing the same 32 commands to an unweighted mean reduced the improvement. There is one test waveform, no uncertainty estimate. In the 83 high-output points defined by the training quantile, ARX RMSE was 1.068 V using the recorded waveform versus 4.284 V for the output-only model; these points are not labelled overflows. The shift alters command alignment, and only its empirical marginal distribution and cyclic suffix spectrum are preserved. Command-free models yielded identical arrays; command-sensitive models react to wrong timing, not because the perturbed command was physically executed.

This is a positive offline result for action-conditioned prediction on one independent physical waveform. It is not a result for autonomous action selection, protection against sensor/logger faults, prediction of an unrecorded intervention, or proof that an agent formed its own model. To evaluate genuine action choice, freeze a target and intervention panel, then score alternative physically executed waveforms at matched initial conditions with prespecified ambiguity/restart rules. Do not reuse this one waveform as evidence that the selected unexecuted action would have delivered a target.

## Replay

```sh
python scripts/cascaded_tank_action_transfer.py /path/to/CascadedTanksFiles.zip
python scripts/audit_cascaded_tank_transfer_csv.py /path/to/CascadedTanksFiles.zip results/cascaded-tank-action-transfer.json
```

[Full JSON](../results/cascaded-tank-action-transfer.json) records the source ZIP digest and reported metrics. The second script independently constructs lag windows from the rounded CSV and solves an augmented least-squares system instead of the MAT scorer's normal equations. It verifies the first predicted value and all six AR/FIR/ARX error cells against the primary scores; error differences here were below 0.000004 V (the comparison allows 0.002 V for the differently rounded CSV).
