# P05 traced edge cases

Output of `python scripts/p05_edge_traces.py` (simulated clock, no models). `dominating family` shows case weighting (0.75) against the family estimand (0.09).

```
barge-in at sample 0: {"complete": false, "credited": 0}
barge-in at last sample: {"complete": false, "credited": 1599}
barge-in after the end: {"complete": true, "credited": 1600}
stale frame after cancel ack: "stale_after_ack"
id after restart: "edge:g0004"
old id after restart: "unknown_generation"
gap then fill: ["credited", "credited", false]
duplicate receipt: "duplicate record playback/edge:g0001"
torn journal: "journal has a torn final record (interrupted write)"
zero reference words: {"denominator": 0, "numerator": null, "status": "NA", "value": null}
WER above 100%: {"denominator": 1, "numerator": 4, "status": "ok", "value": 4.0}
missing arm: {"paired": 0, "status": "inconclusive", "unpaired_ids": ["a"]}
dominating family: {"case_weighted_difference": 0.75, "family_weighted_difference": 0.09090909090909091, "largest_family_share": 0.75}
```
