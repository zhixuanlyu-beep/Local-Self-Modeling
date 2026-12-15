# Real hydraulic records: three sensors are not three copies of ground truth

The [frozen protocol](HYDRAULIC_EVIDENCE_TRANSFER_PROTOCOL.md) was committed
before opening measured rows. It uses the original [UCI 447 test rig
archive](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)
by Helwig, Pignanelli and Schütze. Eligible cycles: 729 (369 optimal valve
and 360 close to total failure), grouped into 36 held-out combinations of
cooler, pump leakage and accumulator settings from the **same** rig.

| Frozen policy | Outcome |
| --- | --- |
| Training-selected single channel (PS1 in all folds) | 51.31% balanced accuracy |
| Majority of distinct pressure, flow and motor-power predictions | 51.31%; identical to PS1 on all 729 cycles |
| Unanimous agreement only | 480 decisions, 238 correct, 242 wrong; 249 abstentions |
| Inject one flipped report at each position, 2,187 trials | Distinct reports 48.92% balanced accuracy; copied PS1 remains 51.31% |

For example, cycle 693 is labeled close to total valve failure and all
three independent classifier inputs still vote normal. Three copies of PS1
are indeed robust against a downstream flip of one *copy*, but cannot
repair PS1's upstream diagnostic mistakes. Three different physical
measurements are not three valid reports of the same ground-truth bit.
Before transferring the earlier majority theorem, validate that each
channel is meaningfully informative under the deployment conditions and
audit possible shared failure paths. The frozen cycle-average classifier
is close to chance here; this is not a ranking of the sensors' attainable
performance or a claim that the archived waveforms lack diagnostic signal.
Do not tune new features on this same scored set and call the result blind.

The source cycle labels are independent of this scoring program, but once
collected the recorded load sequence is fixed. These observations support
a measurement/diagnosis boundary, not an intervention, per-event fault
independence, generalization to another rig, or causal use of a learned
model. Short-lag and severe-lag intermediate states and unstable cycles
were excluded before scoring. No raw Mendeley data are implicated.

With the original UCI ZIP:
```sh
python -m local_self_modeling.hydraulic_evidence_transfer /path/to/uci-447.zip --verify
```
The ZIP hash and all fold counts are in the saved result. No bulk raw data
are committed.
