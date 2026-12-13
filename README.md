# Claims Outcome Prediction

A two-stage machine learning pipeline and Power BI dashboard that predicts **(1) whether a medical claim will be denied before it is submitted**, and **(2) if it is denied, which reason caused it**, so that each at-risk claim can be fixed and routed to the right team before it goes out. It is built to show healthcare Revenue Cycle Management (RCM) analytics skills on a synthetic, privacy-safe claims dataset.

> **All data is synthetic.** No real patients, claims or payer data were used. ICD-10/CPT pairings come from a 67-row reference set built from public CMS and AMA sources, for educational use only.

---

## Why a clinic or hospital needs this

**The problem**

Every day, a clinic sends claims to insurance companies to get paid for the care it provides. Some of those claims come back **denied**: the insurer refuses to pay, usually because of a fixable mistake. A prior authorization wasn't obtained, a diagnosis code doesn't match the procedure, a required field like the member ID is missing, or the claim was sent too late.

Each denial means **money the clinic has earned but hasn't received**, and **extra work** for staff, who must find the problem, fix it, resubmit and sometimes appeal. Some denied claims are never fixed at all, and that money is lost.

Most of these mistakes **can be caught before the claim is sent**. The difficulty is that billing teams handle thousands of claims and don't have time to check every one closely.

**What the dashboard does**

It looks at every claim **before it goes to the insurer** and answers three simple questions:

1. **Which claims are most likely to be denied?** It ranks them from highest to lowest risk, so staff check the riskiest ones first.
2. **What is wrong with each one?** It lists every problem it finds: missing authorization, a coding mismatch, a missing field, a late filing date, a possible duplicate.
3. **Who should fix it?** It sends each problem to the right team: authorization, coding, front desk, clinical documentation or billing.

In short, it turns a pile of claims into a **prioritised to-do list**, so problems are fixed **before** the denial happens, not after.

**How it helps different people**

- **Billing and front-office staff** spend their limited time on the claims most likely to be denied, instead of checking claims at random or waiting for denials to arrive.
- **Coders and clinical documentation staff** receive only the claims with coding or documentation problems, with the specific issue already identified.
- **Providers** get fair, specific feedback (compared with peers in their own specialty) instead of general reminders, and fewer of their claims come back for corrections.
- **Managers and leadership** see where revenue is at risk, which insurers and processes need attention, and whether the effort is paying off.
- **Patients** benefit indirectly: fewer billing errors means fewer surprise bills, fewer delays and fewer confusing calls about insurance.

**What it is not**

- It **doesn't replace** coders, billers or clinical judgment. It points people to where their expertise is most needed.
- It **doesn't decide** anything about patient care. It only reviews administrative and billing information on claims.
- It's a **prioritisation tool**: some flagged claims will turn out fine, and staff make the final call.

> **In one sentence:** this dashboard helps a clinic get paid correctly the first time, by finding the claims most likely to be denied, showing exactly what's wrong, and sending each problem to the team that can fix it before the claim goes out.

---

## Headline results (test year: 6,161 claims the model never saw, 911 denied)

| | Result |
|---|---|
| **Denials caught before submission** | **75%** of all denials flagged; **2 in 3** flagged claims were real denials (precision 66%) |
| **Reviewing the riskiest 10%** of claims | catches **55% of all denials**, and **81%** of those claims really are denied |
| **vs. a rules-based claim scrubber, same staff time** | **+26% more denials caught** at a 10% review workload (+36% at 5%) |
| **Ranking quality** | ROC-AUC **0.91**, PR-AUC **0.74** (random guessing = 0.15) |
| **Correct denial reason** (Stage 2) | **96%** of caught denials; **90%** accuracy across 6 reasons on all denials (random = 17%) |
| **End to end** | **72% of all denials** caught before submission **with the correct reason** and routed to the team that fixes it |

![Cumulative gains](images/stage1_cumulative_gains.png)

---

## The Power BI dashboard

Five pages, each answering one question. Pages 1–4 show **predictions only**, the way staff would see them before submission. Page 5 is the only page that uses the **actual outcomes**, to prove the predictions were right.

![Drillthrough from the overview and provider feedback to the work queue](images/demo_drillthrough.gif)
*Two drillthroughs: from the Overview's team chart to Billing's work queue, then from a provider's main gap to the exact claims and fixes behind it.*

![Insights updating with the Year filter, and heat-map tooltips](images/demo_dynamic_insights.gif)
*The findings and recommended actions are generated by DAX and update with the Year filter. In addition, hovering over a heat-map cell shows the claims and billed dollars behind each percentage.*

| Page | Question it answers | Who uses it |
|---|---|---|
| **1. Overview** | How much is at risk, and where? | Managers, leadership |
| **2. Denial Prevention Work Queue** | Which claims do we fix first, what's wrong, and who fixes it? | Billing, coding, front desk, authorization and documentation teams |
| **3. Payer Scorecard** | Which payers cause the most risk, and for what? | Revenue cycle and payer-relations teams |
| **4. Provider Feedback** | Which providers need education or front-office follow-up, and on what? | Coding managers, CDI, practice managers |
| **5. Model Validation** | How do we know the predictions are right? | Analysts, leadership, reviewers |

### 1. Overview
![Overview](images/dashboard_overview.png)

KPI cards (claims, flagged claims, flag rate, billed dollars at risk), the monthly flag rate, dollars at risk by predicted denial reason, flag rate by payer, and the number of claims each team must work. Every bar **drills through** to the Work Queue: right-click a payer, reason, team or month to see the claims behind it.

### 2. Denial Prevention Work Queue
![Work Queue](images/dashboard_work_queue.png)

One row per **fix task**, ranked riskiest first. A claim with several problems appears once per problem, and **each problem is routed to the team that owns it**, not just the team for the predicted denial reason. Fixing only the first problem would lead to a second denial. Within each claim, tasks follow a sensible **fix order**: duplicates and filing deadlines first (so no one fixes a claim that shouldn't be sent), slow documentation queries last. Actions are specific (e.g. *"Add the missing Member ID"*). A live subtitle shows what was drilled into (e.g. *"Showing 240 flagged claims · Team: Billing"*).

| Problem found | Routed to |
|---|---|
| ICD/CPT mismatch | Coding review |
| Missing required field | Front desk / registration |
| No prior authorization | Authorization team |
| Diagnosis fails coverage criteria | Clinical documentation |
| Past timely filing limit, duplicate submission | Billing |

### 3. Payer Scorecard
![Payer Scorecard](images/dashboard_payer_scorecard.png)

A payer summary table, billed dollars at risk by payer, and a **payer × reason heat map** showing each payer's weak spot as a share of its own claims. The **"What this shows"** findings are **generated by DAX**, not typed: they identify the riskiest payer, the most common reason, and the biggest hot spot, then look up the matching action, so they update automatically when the data or the Year filter changes.

### 4. Provider Feedback
![Provider Feedback](images/dashboard_provider_feedback.png)

Each provider's coding, missing-field, prior-auth and coverage rates, **compared with peers in the same specialty**. To avoid flagging random variation, a gap is counted only if it is **at least 2 percentage points AND at least 1.5× the peer rate**, and only providers with **50+ claims** are assessed. Gaps are labelled with the right **follow-up owner**: coding and documentation gaps go to provider or coder education, while registration and authorization gaps go to the front office, not the provider.

### 5. Model Validation
![Model Validation](images/dashboard_model_validation.png)

Precision, denials caught, reason accuracy and first-pass resolution; the "denials caught vs claims reviewed" curve; the same-workload comparison with a rules-based scrubber; the Stage 1 confusion matrix; and the Stage 2 comparison against simple baselines. Every number on this page matches the Python model output. Each visual has a hover help tooltip that explains how to read it.

**Dashboard techniques used:** star-style model with a DAX calendar table and an inactive relationship; a one-to-many problem table with two-way filtering for per-problem routing; drillthrough with a dynamic subtitle; report-page tooltips; DAX-generated insight text with a lookup table; conditional formatting; measures organised in a dedicated measures table with display folders.

---

## Situation

Hospitals and billing offices lose significant time and revenue to claim denials. Denials are not random: they follow patterns tied to payer rules, prior authorization, coding accuracy, documentation and filing deadlines. Spotting those patterns manually, claim by claim, does not scale, and billing teams never have time to review every claim. Two practical questions drive this project:

1. **Which claims are at risk of denial before we submit them, and which should we fix first?**
2. **Once a claim is flagged, what is wrong with it, and who should fix it?**

## Task

Build a two-stage classification pipeline on a synthetic claims dataset, evaluate it the way a billing manager would, and turn it into a working Power BI tool:

- **Stage 1** (binary): predict Paid vs. Denied, and rank claims by denial risk.
- **Stage 2** (multi-class): predict the denial reason, using the CARC (Claim Adjustment Reason Code) codes CO-11, CO-16, CO-18, CO-29, CO-50 and CO-197.
- **Dashboard**: a risk-ranked work queue with per-problem routing, plus payer, provider and validation views.

The goal was not only a working model, but a **defensible** one:

- every feature is shown to carry signal **before** it is used
- every result is compared against simple rules a billing office could use without ML
- every limitation is explained rather than hidden

## Action

### Phase 1: First version and what it taught me

The first version (12,000 claims, ~10% denial rate) reached a Stage 1 precision of only ~10%, which is no better than picking claims at random. Diagnosing why led to the most important lessons of the project:

- **The data generator decided denials before causes.** It picked which claims to deny, and only *then* created the coding error that "explained" the denial. Every paid claim had perfect codes, so the features only reflected the label and could not predict it.
- **Late claims were mostly paid.** Only claims already chosen for denial could become CO-29, so about 8% of commercial claims were past the filing limit but still paid. That does not happen in real billing.
- **Duplicates were impossible.** Every claim had its own unique patient ID, so CO-18 (duplicate claim) had nothing to be recognized by.
- **Two reason codes were swapped.** Laterality flips and wrong CPT codes (clinical coding errors) were labelled CO-16, but by the CARC definitions:
  - **CO-11** = *diagnosis inconsistent with the procedure* (a clinical coding problem)
  - **CO-16** = *claim lacks information or has submission/billing errors* (an administrative problem)

  This mismatch is also why the model kept confusing the two.
- **The dataset was not reproducible.** NumPy's random generator was not seeded, and dates were based on "today," so the data changed on every run.

I also found and fixed a bug where two model variants shared the same fitted object, which produced misleadingly identical results.

### Phase 2: Prove the signal first (`feature_signal_check.py`)

Before any modeling, every candidate feature is tested on the **training year only**. The question is: *does the denial rate change depending on this feature's value?*

| Check | Plain-English meaning |
|---|---|
| p-value (chi-square / Mann-Whitney) | Is the difference real, or could it be luck? |
| Single-feature AUC | How well this one feature alone ranks denied claims above paid ones (0.50 = coin flip) |
| Lift | The riskiest group's denial rate divided by the average rate |
| Reason coverage | Does each denial reason have at least one feature it can be recognized by? |

Each feature gets a **KEEP / WEAK / DROP** verdict. A column that predicts *too* well is flagged as possible **leakage** (information that would not exist before submission, such as `paid_amount`). Columns with many values, such as `provider`, `cpt_code` and `icd10_code`, are scored with *out-of-fold* encoding, so they cannot look predictive just by memorizing their own rows.

![Feature signal check](feature_signal_chart.png)

Reading the tables, not just the verdicts, mattered. `cpt_code`, `provider` and `specialty` passed the statistical tests, but only as **proxies**:
- the risky CPT codes were the laterality-flipped ones (already captured by `is_valid_pairing`)
- the risky specialties were the ones that require prior authorization

Proxies were left out of the models in favour of the real causes.

### Phase 3: Rebuild the data so causes come before labels (`generate_claims_dataset.py`)

The generator was redesigned to work the way real claims do:

1. **Pass 1** creates every claim **with its problems already in it**: missing prior authorization, clinical coding errors, missing required fields, late submission, duplicate resubmissions, and diagnoses that do not meet coverage criteria.
2. **Pass 2** is the payer's decision. Each problem is a separate check with its own chance of denial, so a claim with two problems is riskier than a claim with one. The reason code comes from the problem that triggered the denial.

Each denial reason is now tied to a driver that matches its CARC definition:

| Reason | Driver (known before submission) | Lift in training data |
|---|---|---|
| CO-11 Diagnosis inconsistent with procedure | `is_valid_pairing = 0` | 5.9× |
| CO-16 Missing information | `missing_required_field = 1` | 5.3× |
| CO-18 Duplicate claim | `is_duplicate_submission = 1` | 8.2× |
| CO-29 Timely filing expired | `days_past_filing_limit > 0` | 4.0× |
| CO-50 Not medically necessary | `dx_meets_coverage_criteria = No` | 3.3× |
| CO-197 Missing prior authorization | `prior_auth_obtained = No` | 4.9× |

Realism was added on purpose:
- **Payers differ in strictness.** For example, Medicare is stricter on medical necessity, and UnitedHealth is stricter on prior auth.
- **A few providers make more errors** and carry more hidden documentation risk.
- **No rule is 100%.** Some problem claims still get paid, as in real life.
- **A small share of denials have no visible cause on the claim at all.**

Duplicates are detected from the data, the way a claim scrubber would detect them. The dataset is fully reproducible (fixed seeds and a fixed end date).

**Final dataset:** 12,240 claims (12,000 plus 240 duplicate resubmissions) from 2024-08-14 to 2026-08-14, with a **14.7%** denial rate. The rate emerges from the claims' problems rather than being forced. It is split **by date**: train = year 1 (6,079 claims, 14.6% denied), test = year 2 (6,161 claims, 14.8% denied). This mirrors real use: learn from the past, predict the future.

### Phase 4: Model and evaluate like a billing manager

- **Models:** Decision Tree and Gradient Boosting, with class weighting for the imbalance (most claims are paid).
- **No peeking:** the decision threshold is chosen on the **last 3 months of the training year**. The test year is scored only once.
- **Baselines to beat:**
  - "flag every claim with no prior auth"
  - a full **rules-based scrubber** that flags any known problem
  - for Stage 2, the payer's check order
- **Business metrics:** PR-AUC, the share of denials caught when reviewing the riskiest X% of claims, a same-workload comparison with the scrubber, and billed dollars at risk.
- **Explainability:** permutation importance. Each feature is shuffled in turn to see how much the model's performance drops. This is more honest than a tree's built-in importance.
- **End-to-end test:** Stage 2 is run on the claims Stage 1 actually flags.

### Phase 5: Turn the model into a tool people can use (`build_dashboard_data.py` + Power BI)

- `build_dashboard_data.py` scores the test year with the saved models and writes the Power BI tables: one row per claim (risk score, risk tier, predicted reason, every problem found) and one row per **problem** with its owning team and action.
- Building the work queue revealed a real workflow issue: routing each claim by its **predicted denial reason** sent claims with several problems to only one team. A claim with a missing field **and** a coding error went to the front desk, which cannot fix the coding error, and it would have been denied again after resubmission. The fix was to **route every problem**, because *"why will the payer deny it?"* (one reason) is a different question from *"what must be fixed before we send it?"* (every problem).
- On the provider page, the first version flagged too many providers, because small differences on high-baseline rates looked like gaps. Requiring a gap that is both **large in points and at least 1.5× specialty peers**, with a 50-claim minimum, reduced the list to about a dozen providers: a realistic education workload, and largely the high-error providers built into the data.

## Result

### Stage 1: Paid vs. Denied

| Approach | Precision | Recall | F1 |
|---|---|---|---|
| Rule: flag if no prior auth | 58% | 17% | 0.26 |
| Rule: flag if any known problem (scrubber) | 64% | 80% | 0.71 |
| Decision Tree | 64% | 79% | 0.71 |
| **Gradient Boosting** (ROC-AUC 0.91, PR-AUC 0.74) | 66% | 75% | 0.71 |

As a plain yes/no flag, the model performs about the same as a good scrubber. **Its value is in ranking.** The scrubber flags 1,141 claims and cannot say which to fix first. The model ranks them by risk, so with the same staff time it catches far more denials:

| Claims staff can review | Scrubber catches | Model catches | Gain |
|---|---|---|---|
| 308 (5%) | 198 | 269 | **+36%** |
| 616 (10%) | 395 | 499 | **+26%** |
| 924 (15%) | 593 | 647 | +9% |

Reviewing the riskiest **15%** of claims covers **$2.2M of the $3.1M** in denied **billed charges** in the test year. (These are billed charges, not expected collections.)

**What the model relies on** (permutation importance): days past the filing limit, duplicate submission, prior auth, valid ICD/CPT pairing, missing fields and coverage criteria. Payer and provider history add smaller but real adjustments. These are exactly what a rules list cannot capture.

![Stage 1 feature importance](images/stage1_feature_importance.png)

### Stage 2: Denial reason

| Approach | Accuracy | Macro-F1 |
|---|---|---|
| Always guess the most common reason (CO-50) | 27% | 0.07 |
| Rule: payer check order | 90% | 0.92 |
| **Decision Tree** | **90%** | **0.91** (correct reason in top 2 guesses: 98%) |

- Per-reason F1 is **0.96–0.995** for CO-11, CO-18, CO-197 and CO-29, 0.84 for CO-50 and 0.73 for CO-16.
- **CO-16 recall is 58%.** The missed cases are denials for documentation problems that leave **no visible trace on the claim**. They look exactly like hidden CO-50 denials, so nothing in the data can tell them apart. This is a data ceiling, not a model failure.
- The rule matches the model here. Once a claim's problem is visible, the reason code follows from it, just as payer edits do. **In production I would use the rule** because it is simpler to explain and maintain, and keep the model's top-2 ranking for unclear cases.

![Stage 2 confusion matrix](images/stage2_confusion_matrix.png)

### End to end

Stage 1 flagged 1,037 claims, and 66% of them were real denials. Stage 2 named the correct reason for **96%** of those. Overall, **72% of all test-year denials were caught before submission with the correct reason**, and every problem on every flagged claim was routed to the team that owns it in the dashboard's work queue.

## Assumptions

These are realistic-looking design choices, not real payer data:

| Assumption | Value used |
|---|---|
| Timely filing limits | Commercial 180 days, Medicare 365 days |
| Chance a payer catches each problem | 45%–90% depending on the problem, adjusted by payer strictness |
| Procedures reviewed for medical necessity | Screening, imaging, testing, sleep studies, vein ablation, facet injections (16 CPT codes) |
| Share of those with a diagnosis that fails coverage criteria | 20% |
| High-risk providers | 8 of 52 (2.5× more front-end errors, more hidden documentation denials) |
| Hidden (not visible on the claim) denial rate | 2% (12% for high-risk providers) |
| Cost to rework one denied claim | $25 (a commonly cited estimate for practices; hospitals are higher) |
| Provider gap rule (dashboard) | at least 2 percentage points and 1.5× specialty peers; providers with 50+ claims |

## Limitations

- **Synthetic data with designed rules.** The models were tested on whether they could *recover* realistic denial patterns through noise, not on real payer behavior. Real data would contain patterns no one designed.
- **Billed charges are not collections.** Dollar figures are billed amounts.
- **About 1 in 5 denials cannot be predicted from the claim.** These are hidden documentation issues. Provider denial history is the only clue, and it is a weak one.
- **Stage 2's CO-16 vs. hidden CO-50** cannot be separated without documentation data (for example, clinical note completeness).
- **Coding gaps are shown by provider, but the data does not record who coded each claim.** A coding audit is needed to decide whether education should target provider documentation or coder code selection.
- **Registration errors are tied to providers in this synthetic data.** In a real organization they usually cluster by location or front-desk staff, which would be the better grouping.
- **The test year runs Aug 2025 – Aug 2026,** so the 2025 and 2026 Year filters each cover part of a year and should not be compared as full years.

## Recommendations for a Future Version

1. **Check that a feature predicts the outcome before modeling with it, not after.** The signal check takes minutes and would have caught the original generator problems before any model was trained.
2. **Create causes before labels.** In synthetic data, problems must exist before the outcome is decided; otherwise the features can only describe the label, not predict it.
3. **Match every label to its real definition.** Aligning CO-11 and CO-16 with their CARC definitions fixed a confusion that no amount of model tuning could.
4. **Always compare against a simple rule.** It shows where ML really adds value: here, ranking claims for limited staff time.
5. **Route the work, not the prediction.** The predicted denial reason explains why a payer would deny a claim; the work queue must route every problem on the claim, or it will be denied again.
6. **Don't mistake noise for a finding.** Peer comparisons need both a meaningful size and a minimum volume before anyone is sent to training.
7. **Next steps:**
   - real or de-identified data
   - a `coded_by` field and a coder feedback view
   - documentation-quality features, to separate hidden CO-16 and CO-50
   - post-denial appeal cycles
   - live scoring of new pending claims, with accuracy monitored over time (the companion project, *AI-Driven Optimization of Claims Approval*, reuses the saved models)

## How to run

Requires Python 3.12 and the packages in `requirements.txt` (`pip install -r requirements.txt`). Run from the project folder, in this order:

```
python generate_claims_dataset.py   # builds claims_dataset.csv
python explore_data.py              # sanity checks
python train_test_split.py          # date-based split -> train.csv, test.csv
python feature_signal_check.py      # proves each feature's signal (train year only)
python stage1_model.py              # Paid vs Denied + business metrics + saved model
python stage2_model.py              # denial reason + end-to-end test + routed work queue
python build_dashboard_data.py      # builds the Power BI tables in powerbi/
```

Then open `powerbi/claims_outcome_prediction_dashboard.pbix` in Power BI Desktop and click **Refresh**. The report theme is in `purple_theme.json`.

## Project structure

```
claims-outcome-prediction/
├── reference-data.json              # 67 ICD-10/CPT reference pairings (CMS/AMA)
├── generate_claims_dataset.py       # synthetic data generator (causes before labels)
├── explore_data.py                  # dataset sanity checks
├── train_test_split.py              # time-based split
├── feature_signal_check.py          # signal check before modeling
├── stage1_model.py                  # Stage 1: Paid vs Denied
├── stage2_model.py                  # Stage 2: denial reason
├── build_dashboard_data.py          # prepares the tables for the Power BI dashboard
├── requirements.txt                 # Python packages
├── purple_theme.json                # Power BI report theme
├── models/                          # saved Stage 1 and Stage 2 pipelines (joblib)
├── powerbi/                         # dashboard (.pbix) and its data tables
├── images/                          # charts and dashboard screenshots used in this README
└── *.csv                            # results tables, scored claims, routed work queue
```

**Tools:** Python (pandas, NumPy, SciPy, scikit-learn, matplotlib, joblib), Power BI Desktop (DAX, Power Query), VS Code with Claude Code.
