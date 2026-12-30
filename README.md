# Wadi Fitness Clubs – Membership Non-Renewal Prediction

## Project Overview

**Which members should the retention team call before their memberships expire?** I built a model to help the retention team decide whom to call. Each month, the team can contact up to 20% of members whose memberships are about to expire.

I used 12,000 synthetic membership records from a fictional fitness club network. I compared logistic regression and gradient-boosted trees with two simple alternatives: making no calls and calling the least frequent visitors first.

## System Workflow

![Wadi workflow showing data preparation, chronological validation, model selection and monthly call allocation](results/workflow.png)

## Features

- Detect features that reveal the outcome before training the final models.
- Rank expiring memberships and apply a monthly call limit.
- Compare costs, missed lapses and false alarms across membership plans.
- Estimate uncertainty by resampling members with all their records together.

## Results at a Glance

| Held-out evaluation | Result |
|---|---:|
| Selected model | Logistic regression |
| Expiries evaluated | 2,533 |
| Recommended calls | 505 |
| Actual lapses among those selected | 291 |
| Expected net savings versus no calls | SAR 31,025 |

The savings estimate assumes that a call prevents one in four would-be lapses. The synthetic dataset contains no observed intervention outcomes.

## Technologies Used

| Tool | Role |
|---|---|
| Python 3.12, pandas and NumPy | Load the data, construct time windows and calculate savings |
| scikit-learn | Fit preprocessing pipelines and classifiers, evaluate ranking and calibration |
| Matplotlib | Plot precision–recall, calibration and threshold curves |
| Jupyter or Google Colab | Explore the notebook and test decision thresholds |

## Setup and Run

For the quickest start, upload Wadi.ipynb to Google Colab and choose **Runtime → Run all**. To reproduce the reported environment locally, follow the commands in section 10.

- **Run the analysis** using the [setup instructions](#10-reproduce) or explore [Wadi.ipynb](Wadi.ipynb) interactively.
- **Inspect the evidence** in the [final metrics](results/final.json), [fold results](results/fold_metrics.csv) and [paired comparisons](results/paired.csv).
- **Review the implementation** in the [technical guide](TECHNICAL.md) and [Python script](run.py). The [defence notes](DEFENCE.md) include a live threshold experiment.

## Evaluation Report

### 1. Framing

Score one expiry before its expiry month. All 12,000 synthetic records are assumed eligible, with no exclusions. The positive label is `lapsed = 1`. Each month the desk can contact up to 20% of expiring memberships.

The [academy case](https://github.com/SDAIAAcademy/ae-201/tree/main/labs/capstone) assigns SAR 600 to a lapse, SAR 25 to a call and 25% success among would-be lapses. A false alarm costs SAR 25. Missing a would-be lapse forgoes SAR 125 in expected net savings if a call slot is available.

Use club, plan, joining channel, payment method, tenure, recent and preceding visit counts, price and complaints. Exclude age for minimisation, IDs to avoid memorisation, dates for splitting only, and two outcome-derived fields described below. Verify that visit and complaint windows end before scoring.

### 2. Baseline

No action uses the training lapse rate as a constant score and calls nobody. The rule calls the least frequent visitors with at most five visits in 30 days. Both use the same validation rows as the models. Ties follow date and row ID order.

| Policy | Average precision | ROC AUC | SAR saved / expiry |
|---|---|---|---|
| No action | 0.230 ± 0.025 | 0.500 ± 0.000 | 0.000 ± 0.000 |
| Low visits rule | 0.407 ± 0.041 | 0.722 ± 0.013 | 8.632 ± 1.390 |

### 3. Pipeline and validation

The desk scores future months, including returning members. Random splits risk learning from the future. Group-only splits answer a different question about unseen members. Four expanding folds use two validation months each, with a one-month label delay. Training ends in May, July, September and November 2025 respectively. Validation covers July 2025 through February 2026.

Each fold learns numeric medians and missing indicators, categorical modes and one-hot categories on training rows alone. Unknown levels are ignored. Only logistic regression standardises numeric inputs. A separate leakage check below removes two fields before policy selection.

Development contains 9,467 expiries. After freezing the policy, refit through January 2026, skip February and score all 2,533 March–June 2026 rows once on 30 December 2026. Basic input integrity checks covered the full file. No test metrics informed selection.

### 4. Leakage audit

Sequential removal with the same logistic pipeline and folds. See [audit](results/leakage.csv).

| Removed | Evidence on development rows | Mean AUC before | After |
|---|---|---:|---:|
| `exit_survey_score` | All 7,351 renewals scored zero. All 2,116 lapses had a positive exit survey score, unavailable before expiry. | 0.99994 | 0.91229 |
| `member_lapse_rate` | Of 824 members appearing once in development, 89.1% had a rate equal to their own label. No prior-only timestamp is supplied, so the aggregate may include current or future labels. | 0.91229 | 0.77894 |

A high score alone cannot prove leakage. Rebuild any future history feature using only labels available at scoring time.

### 5. Models

Logistic regression uses L2 regularisation with C = 0.1. Histogram gradient boosting uses 120 iterations, 15 leaves and L2 = 2. Hyperparameters are fixed. Values are fold means and sample standard deviations. Model savings here use the break-even cut under the monthly cap.

| Policy | Average precision | ROC AUC | SAR saved / expiry |
|---|---|---|---|
| Logistic regression | 0.522 ± 0.023 | 0.779 ± 0.011 | 10.469 ± 1.422 |
| Gradient boosting | 0.489 ± 0.040 | 0.762 ± 0.015 | 9.889 ± 1.346 |

### 6. Metrics and threshold

A call at probability p yields expected net value of 150p − 25 SAR. Break-even is 1/6. For each model, search validation cutoffs from break-even upwards, including no action. Maximise expected saving per expiry, breaking ties towards the higher cutoff. Rank eligible scores within each month and take at most floor(0.20 × monthly volume).

![Precision and recall](results/precision_recall.png)
![Calibration by score decile](results/calibration.png)
![Validation policy savings](results/threshold.png)

**Selected policy** — Logistic regression, cutoff 0.318205, then the monthly cap. This is the highest tied grid optimum. Capacity can bind before the cutoff does. Across pooled validation rows coverage was 19.97%, precision 51.71%, recall 44.83% and expected savings SAR 10.50 per row. Its Brier score was 0.145 versus 0.150 for trees. At 0.50, precision rose to 68.45% but recall fell to 21.57% and savings to SAR 5.64 per row.

**Held-out results** — 505 calls (19.94%), 291 true positives, 214 false alarms, 464 missed lapses and 1,564 true negatives. Precision 57.62%, recall 38.54%, AP 0.549, ROC AUC 0.756, Brier 0.180. Expected savings were 291 × 150 − 505 × 25 = **SAR 31,025**, reducing expected cost from SAR 453,000 to SAR 421,975. The lapse rate increased from 22.35% in development to 29.81% on test. Recheck probability calibration before deployment.

### 7. Errors by slice

Validation under the linear policy, with calls allocated globally each month.

| Plan | n | Lapse rate | Recall | FP | FN | AP |
|---|---|---|---|---|---|---|
| annual | 1364 | 0.212 | 0.422 | 149 | 167 | 0.460 |
| monthly | 1378 | 0.199 | 0.182 | 40 | 224 | 0.486 |
| quarterly | 1363 | 0.196 | 0.371 | 86 | 168 | 0.467 |
| student | 1308 | 0.319 | 0.691 | 247 | 129 | 0.626 |

Monthly had the lowest recall (approximate Wilson 95% interval 14.1–23.3%, ignoring repeat dependence). Only 6.5% received calls compared with 40.9% of students. Monthly ranking AP exceeded annual AP, so competition for limited slots matters. I tested whether a drop in visits between consecutive 30-day windows could capture disengagement missed by absolute counts. The tree can learn a nonlinear response to this difference.

| Plan | Tree recall | With decline | Change |
|---|---|---|---|
| annual | 0.408 | 0.398 | -0.010 |
| monthly | 0.212 | 0.204 | -0.007 |
| quarterly | 0.337 | 0.318 | -0.019 |
| student | 0.652 | 0.664 | 0.012 |

Only the student slice improved in recall. Monthly recall fell by 0.73 percentage points. Reject the change. [Full slice effects](results/slices_change.csv) include FPR, AP and savings.

### 8. Comparison

I kept logistic regression. Before comparing the models, I set a minimum improvement of SAR 2 per expiry to justify switching to a more complex model. I paired savings on identical validation rows, resampling whole members 3,000 times with seed 42. I required the lower confidence bound to exceed SAR 2 after adjusting for both comparisons.

| Challenger minus linear | SAR / expiry | 95% interval | Bonferroni 97.5% interval |
|---|---:|---:|---:|
| Trees | −0.582 | [−1.170, −0.014] | [−1.265, 0.061] |
| Trees with decline | −0.720 | [−1.321, −0.111] | [−1.440, −0.037] |

Neither clears the hurdle. Intervals condition on validation-selected policies and fixed call lists. They omit refitting, threshold search uncertainty, capacity reallocation and common month shocks.

### 9. Limitations and Responsible Use

Missed lapses lose a retention opportunity. False alarms consume staff time and may annoy members. Respect opt-outs and restrict scores to outreach. Avoid pricing or eligibility decisions. Monitor plan-level recall, complaints, drift and calibration monthly. Synthetic data cannot establish real retention impact. A controlled pilot is needed to estimate incremental renewals. High lapse risk does not establish that a call will change the outcome.

### 10. Reproduce

Extract the project ZIP or clone the repository. Open a terminal in the directory containing `run.py`. Use Python 3.12 and an internet connection for the initial installation and dataset download.

#### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run.py > run.log
Get-Content results/final.json
```

#### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python run.py > run.log
cat results/final.json
```

#### Interactive use

Upload `Wadi.ipynb` to Google Colab and run the cells in order. The notebook downloads the data into the current working directory. Colab package versions can differ from the [tested environment](requirements-lock.txt). Use the locked script for exact reproduction.

For a validation experiment, locate `demo_threshold` in the feature experiment, change it from 0.50 to 0.65 and rerun that cell. Compare call coverage, recall and savings. Leave the final test block unchanged.

#### Verify the run

The reference run uses seed 42. In `results/final.json`, check that `model` is `linear`, `n` is 2533 and `total_expected_saving` is 31025. The [run manifest](results/run_log.json) records the input hash, software versions and selected features. Each run replaces reports in `results/`. Save a copy before experimenting.

## Future Improvements

- Test whether calls actually reduce lapses in a randomised pilot with an untreated control group.
- Compare monthly-plan recall under alternative call allocation policies while keeping capacity fixed.
- Evaluate calibration on later months and check whether the threshold remains useful as lapse rates change.

## Acknowledgment

This project was developed as part of the Machine Learning Foundations and Model Evaluation (AE-201) training program at [SDAIA Academy](https://sdaiaacademy.github.io/ae-201/).

- SDAIA Academy: https://github.com/SDAIAAcademy
- Course Resources: https://github.com/SDAIAAcademy/ae-201
- [Synthetic membership data](https://raw.githubusercontent.com/SDAIAAcademy/ae-201/main/labs/capstone/gym_renewals.csv)

I adapted the Wadi student notebook provided during the Advanced Machine Learning Methods training program.
