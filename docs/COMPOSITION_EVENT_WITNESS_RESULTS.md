# Freshness and independent evidence address different faults

The fixed majority policy was replayed on both worlds of all 3,480 paired
menus. The fault was placed at each eligible time, and for a local fault each
of the three report positions was tried. Report IDs are per-session event
ordinals, not timestamps. A second table replay independently scores true
terminal success from the applied action log. These are deterministic
software injections; ratios are not estimates of real fault prevalence.

| Actually injected scenarios | Correct confirmations | False confirmations | Abstentions |
| --- | ---: | ---: | ---: |
| One report flips, 106,194 | 106,194 | 0 | 0 |
| Value flips before all three reports, 35,398 | 2,383 | 1,164 | 31,851 |
| Previous-event reports, ignored IDs, 28,438 | 13,783 | 609 | 14,046 |
| Previous-event reports, checked IDs, 28,438 | 0 | 0 | 28,438 |

All 6,960 clean runs succeeded. The table excludes planned perturbations
after the policy had stopped; these are in the machine-readable result
under `unreached`. For the held stale-event policy, zero false confirmations
comes from abstaining rather than repairing or retrieving a fresh observation.

In the upstream witness the fourth B truly emitted 0; all three reports
carried the correct fourth-event ID and unanimously said 1. The false
confirmation survives the freshness check. In the stale witness the reports
unanimously said 1 but carried the third-event ID, so the fourth event could
not be certified. More copies of a common source cannot distinguish the
first case. Checking IDs cannot substitute for an independently captured
outcome. An ID by itself is not authenticated or protected against relabeling.

```sh
python -m local_self_modeling.composition_event_witness --verify
```
