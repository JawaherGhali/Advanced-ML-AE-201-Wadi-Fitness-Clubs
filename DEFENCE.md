# Wadi | Eight-minute defence

| Time | Show | Explain |
|---|---|---|
| 0–1 min | Decision | Each month, call at most one in five expiring members. A call costs SAR 25 and can save SAR 600 with a 25% success rate among lapses. |
| 1–2 min | Validation | Four expanding folds preserve time. The one-month gap allows outcomes to arrive. Returning members are expected, so we exclude IDs and resample by member. |
| 2–3 min | Leakage | Show the survey cross-tab and the aggregate check. Mean AUC falls from nearly 1 to 0.779. The lower number is the credible estimate. |
| 3–4 min | Ranking and calibration | Mean AP rose from 0.407 for low visits to 0.522 for logistic regression. Lower Brier favoured logistic regression over trees. |
| 4–5 min | Threshold | At break-even, 150p = 25. Apply a monthly cap after ranking. Show the validation savings plot and the threshold demo below. |
| 5–6 min | Errors | Monthly members receive few calls. Tree recall for that group fell from 21.2% to 20.4% after adding visit decline. |
| 6–7 min | Uncertainty | Neither tree variant clears a SAR 2 per expiry adoption hurdle. Keep the simpler policy. |
| 7–8 min | Test and next step | Of 505 selected, 291 lapsed. SAR 31,025 is a scenario estimate. Verify feature timestamps and pilot calls against a control before rollout. |

## Live demonstration

After running through the feature experiment in Wadi.ipynb, add this cell before the paired comparison. Predict the direction before changing the cutoff.

```python
for t in [lt, 0.50, 0.65]:
    calls = actions(linear, linear.p, t)
    m = metrics(linear.lapsed, linear.p, calls)
    print(t, calls.sum(), {k: round(m[k], 3) for k in ('precision','recall','saving_per_row')})
```

Increasing the cutoff cannot add calls or increase recall. Precision may rise but need not. Ranking AP stays unchanged. The monthly capacity can make two cutoffs produce identical lists.

If asked to widen the gap, change gap=1 to gap=2 in TimeSeriesSplit and rerun development cells only. Fewer recent training months remain. The direction of the score change is uncertain. Keep the original test results separate.

## Questions to practise

- Why avoid accuracy? Calling nobody can look accurate but saves nothing.
- Why bootstrap members? Multiple expiry rows from the same member may move together.
- Why no causal claim? The CSV supplies outcomes, not randomised responses to outreach.
- Why is the model missing 464 lapses? Only 505 slots exist for 755 lapses, even a perfect ranking would miss at least 250.
