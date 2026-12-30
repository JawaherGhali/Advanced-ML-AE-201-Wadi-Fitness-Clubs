# Wadi Fitness Clubs | Technical guide

[Project overview and setup](README.md) · [Source](run.py) · [Notebook](Wadi.ipynb)

This batch evaluation reproduces the Advanced Machine Learning Methods capstone at [SDAIA Academy](https://github.com/SDAIAAcademy). It evaluates a simulated monthly outreach policy on labelled historical data. It does not send messages, export contact details or persist a production model.

## Input contract

The script downloads `gym_renewals.csv` as `wadi_renewals.csv` when absent. The input is fixed by SHA-256. Each of the 12,000 rows represents a membership expiry. Several rows can refer to one member.

| Fields | Role | Treatment |
|---|---|---|
| `row_id`, `member_id` | Record key and repeat-member key | Validate uniqueness of row IDs, match predictions and cluster bootstrap draws by member |
| `period_end` | Expiry date | Derive month, order rows and allocate monthly capacity |
| `club`, `plan`, `joined_channel`, `payment_method` | Categorical inputs | Impute training modes and one-hot encode, ignoring unseen levels |
| `tenure_months`, `visits_last_30d`, `visits_prev_30d`, `price_sar`, `complaints_90d` | Numeric inputs | Fit medians and missing indicators per fold, standardise for logistic regression |
| `lapsed` | Binary outcome | 1 for non-renewal, 0 for renewal |
| `age` | Unnecessary attribute | Exclude from training |
| `exit_survey_score`, `member_lapse_rate` | Suspected leakage | Include only in development audit, exclude from operational scores |

Input checks cover duplicate records, unique row IDs, valid dates and binary labels. The script fixes row order by expiry date and row ID. Before adapting the study to real records, verify that the lookback windows close before the monthly decision.

## Execution path

1. **Split by month.** Reserve March through June 2026 for evaluation. Within January 2025 through February 2026, use four expanding folds. Each leaves a month between fitting and scoring to allow labels to arrive.
2. **Fit and predict.** `pipeline()` constructs preprocessing and an estimator. `predict_folds()` refits them on each training block and scores only that fold's later validation rows. Compare the two models with no action and a low-visit rule.
3. **Check leakage.** Refit the linear model after each exclusion using the same splits. Review the survey cross-tab and single-record member checks in [run.log](run.log).
4. **Choose a policy.** `choose_threshold()` evaluates break-even, 40 cutoffs from 0.18 to 0.95 and 1.01 for no calls. `actions()` uses descending scores with stable ties. A case must clear the cutoff and fit within the top 20% of all expiring records that month, rounded down.
5. **Diagnose errors.** `slices()` calculates errors by plan after the global allocation. `add_feature()` subtracts recent visits from prior visits. The changed tree tests whether decline helps, keeping the original tree for comparison.
6. **Compare policies.** `paired()` matches the same validation rows and draws member clusters with replacement 3,000 times. Adopt a challenger only if its adjusted lower bound exceeds SAR 2 per expiry. Selection uncertainty and time shocks remain outside this interval.
7. **Evaluate once per reproduction.** Freeze the features, estimator and cutoff. Refit through January 2026. Leave February as a gap. Use the test outcomes for reporting only.

## Interpreting the decision

For a risk estimate of 0.40, a call has expected value of 0.40 × 0.25 × 600 − 25 = SAR 35. It clears the selected cutoff of 0.318205 but may still miss a slot in a high-risk month.

The evaluation substitutes observed historical labels for unknown outcomes. Each selected historical lapse contributes SAR 125 and each selected renewal costs SAR 25. The test list therefore yields 291 × 125 − 214 × 25 = SAR 31,025 in expected net savings. This calculation assumes a constant intervention effect. It cannot identify which individuals would renew because of a call.

## Evidence map

| Question | Output |
|---|---|
| Does performance vary over time? | [Fold metrics](results/fold_metrics.csv) with AP, AUC, coverage and savings |
| How much did the suspect fields inflate AUC? | [Leakage audit](results/leakage.csv) |
| How does the cutoff affect workload? | [Linear grid](results/linear_thresholds.csv) and [tree grid](results/tree_thresholds.csv) |
| Which plans are missed? | [Linear slices](results/linear_slices.csv), [feature experiment](results/slices_change.csv) and [test slices](results/test_slices.csv) |
| Does either challenger clear the hurdle? | [Paired intervals](results/paired.csv) in SAR per expiry |
| Which configuration produced the results? | [Run manifest](results/run_log.json) and [final metrics](results/final.json) |

AP measures ranking across recall levels. Brier score is the mean squared probability error, with lower values preferred. Coverage is the share selected. Recall is the share of actual lapses selected. Precision is the lapse rate among those selected. Fold means give equal weight to each fold, while pooled results give equal weight to each row.

## Troubleshooting

- **Missing module** — Install the lock file with the same Python interpreter used to run the script.
- **Download unavailable** — Place an unchanged copy of the academy CSV in the working directory as `wadi_renewals.csv`. Avoid re-saving it in a spreadsheet editor.
- **Dataset version changed** — Compare the file hash with the manifest. Review upstream changes before accepting a new dataset.
- **No charts on screen** — The script uses a non-interactive plotting backend. Open the PNG files in `results/` or use the notebook.
