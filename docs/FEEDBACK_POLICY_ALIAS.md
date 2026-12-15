# A perfect logged policy can hide the action choice

Two one-state plants illustrate why forecast and intervention deserve separate tests. Let `y_next = a*y + b*u + w`, with A = (5/8, 1/4) and B = (7/8, 3/4). Under the same behavior policy `u = −y/2`, both laws reduce to `y_next = y/2 + w`; this makes their complete action and state logs identical from any common initial state under common disturbances, not just the 8,224 exact dyadic transitions replayed here. The columns `[y,u]` are proportional. Both true input gains are positive, so knowing sign does not settle this example.

At `y=1, w=0`, choose between `u = −1/2` and `+1/2` to minimize distance to a target of 13/16:

| Plant | Under −1/2 | Under +1/2 | Unique better action |
| --- | ---: | ---: | --- |
| A | 1/2 | 3/4 | +1/2 |
| B | 1/2 | 5/4 | −1/2 |

Driving on the logged policy never distinguishes A and B. With arbitrary disturbance or measurement error bounded in magnitude by `e` for one new endpoint observation, the executed positive probe separates the two candidates uniformly only when `e < 1/4` (finite endpoints, exact reset in this toy). At equality the two closed bands touch at 1; the negative action gives no separation, even without noise. This condition is a worst-case support check, not a sensor-noise estimate.

Do not confuse choosing a minimax fallback with identifying a plant: among deterministic actions, using +1/2 guarantees regret at most 1/8 relative to the correct oracle, whereas −1/2 guarantees at most 1/4. For the specific two candidates and risk-neutral expected regret, drawing +1/2 with probability 2/3 reduces maximum *expected* regret to 1/12. It does not guarantee this regret in an individual trial or resolve which action is best. These calculations use exact fractions and do not assume instruments on a real mechanism.

Replay: `python scripts/feedback_policy_alias.py`; [result](../results/feedback-policy-alias.json). A second verified gain at nonzero state or a noncollinear executed probe resolves ambiguity in this linear noiseless toy. Rank and signal separation are useful archive admission checks, not sufficient causal guarantees for an arbitrary hidden-state mechanism. The [physical tanks result](CASCADED_TANK_ACTION_TRANSFER_RESULTS.md) forecasts a separately prescribed waveform given executed commands; the counterexample concerns commands supplied by a feedback policy and does not change those tank scores. For an adaptive controller, future logged actions can also carry information about terminal observations and must be withheld from a decision-time forecast.
