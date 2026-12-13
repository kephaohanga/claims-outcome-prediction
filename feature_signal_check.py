"""
feature_signal_check.py
-----------------------
STEP 0 of the Claims Outcome Prediction pipeline:
"Prove a feature can predict denial BEFORE it goes into the model."

What it does (in plain English):
  For every candidate feature, it asks: "Does the denial rate change
  depending on the value of this feature?"  If the answer is no, the
  model cannot learn anything from it, so it should not be used.

It produces:
  1. feature_signal_report.csv   - one row per feature, with a KEEP / DROP / CHECK verdict
  2. stage2_reason_signal.csv    - for denied claims only: does each feature help tell
                                   the denial REASONS apart? (Stage 2 check)
  3. reason_coverage.csv         - for each denial reason, its strongest feature
                                   (a reason with no strong feature = expected weak spot)
  4. feature_signal_chart.png    - bar chart of signal strength (for the README)

How to run (from the project folder, in the VS Code terminal):
  & "C:\\Users\\kepha\\AppData\\Local\\Programs\\Python\\Python312\\python.exe" feature_signal_check.py

Needs: pandas, numpy, scipy, scikit-learn, matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu, kruskal
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# 1. SETTINGS - edit these to match your column names
# ---------------------------------------------------------------------------
DATA_FILE = "train.csv"          # use TRAIN data only, so the test set stays "unseen"
TARGET = "will_deny"             # 1 = Denied, 0 = Paid
REASON_COL = "denial_reason_code"  # e.g. CO-11, CO-16 ... (blank for paid claims)

# Columns that must NEVER be features:
#  - IDs (they are just labels, not causes)
#  - the answer itself or anything decided AFTER the payer responds (= "leakage")
#  - raw dates (days_to_submission already captures the useful part)
EXCLUDE = [
    TARGET, REASON_COL,
    "claim_id", "patient_id",                       # IDs
    "status", "paid_amount", "denial_reason_desc",  # known only AFTER the payer decides
    "service_date", "submission_date",              # raw dates
]

# Columns stored as numbers but which are really LABELS (11 = office, 22 = outpatient;
# CPT 99214 is not "bigger" than 99213). Treat them as categories.
FORCE_CATEGORY = ["place_of_service", "cpt_code", "icd10_code"]

# Thresholds used for the verdict (explained in the README section)
P_VALUE_CUTOFF = 0.05   # "is the difference real, or could it be luck?"
MIN_AUC = 0.55          # "does this feature alone rank denials above paid claims?" (0.50 = coin flip)
MIN_LIFT = 1.3          # "does at least one group get denied 30%+ more often than average?"
LEAK_AUC = 0.95         # a single feature this perfect is suspicious - check for leakage
MIN_GROUP_SIZE = 30     # ignore tiny groups when computing lift (too noisy)

PURPLE = "#6B007B"


# ---------------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def is_text(series):
    """True if the column holds text (works across pandas versions)."""
    return not pd.api.types.is_numeric_dtype(series)


def cramers_v(table):
    """Strength of link between two categorical columns: 0 = none, 1 = perfect."""
    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1))) if min(r, k) > 1 else 0.0


def single_feature_auc(series, y):
    """
    How well this ONE feature ranks denied claims above paid claims.
    For categories we replace each value with its denial rate first.
    That rate is learned on OTHER rows (5-fold "out-of-fold" encoding), so a
    column with many values (provider, cpt_code, icd10_code) can't score well
    just by memorising each value's own rows.
    Result is folded so 0.40 and 0.60 both count as 0.60 (direction doesn't matter).
    """
    if is_text(series):
        encoded = pd.Series(np.nan, index=series.index)
        for fit_idx, score_idx in KFold(5, shuffle=True, random_state=42).split(series):
            rates = y.iloc[fit_idx].groupby(series.iloc[fit_idx]).mean()
            encoded.iloc[score_idx] = series.iloc[score_idx].map(rates).to_numpy()
        series = encoded.fillna(y.mean())   # value never seen in the other folds -> average
    series = series.astype(float).fillna(series.astype(float).median())
    if series.nunique() < 2:
        return 0.5
    auc = roc_auc_score(y, series)
    return max(auc, 1 - auc)


def max_lift(series, y):
    """Highest group denial rate divided by the overall denial rate."""
    if not is_text(series) and series.nunique() > 10:
        series = pd.qcut(series, q=5, duplicates="drop").astype(str)   # 5 equal-size bins
    grp = y.groupby(series).agg(["mean", "size"])
    grp = grp[grp["size"] >= MIN_GROUP_SIZE]
    if grp.empty:
        return np.nan, None
    best = grp["mean"].idxmax()
    return grp["mean"].max() / y.mean(), str(best)


def verdict(p, auc, lift):
    if auc >= LEAK_AUC:
        return "CHECK - possible leakage"
    if p < P_VALUE_CUTOFF and (auc >= MIN_AUC or lift >= MIN_LIFT):
        return "KEEP"
    if p < P_VALUE_CUTOFF:
        return "WEAK - real but small"
    return "DROP - no signal"


# ---------------------------------------------------------------------------
# 3. STAGE 1 CHECK: does each feature predict Denied vs Paid?
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_FILE)
for col in FORCE_CATEGORY:
    if col in df.columns:
        df[col] = df[col].astype(str)
# Blank text cells (e.g. missing_field_type on complete claims) become the label
# "(blank)" so they are counted as their own group instead of silently dropped.
for col in df.columns:
    if col not in (TARGET, REASON_COL) and not pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna("(blank)").astype(str)
y = df[TARGET].astype(int)
features = [c for c in df.columns if c not in EXCLUDE]
base_rate = y.mean()
print(f"Rows: {len(df):,}   Overall denial rate: {base_rate:.2%}\n")

rows = []
for col in features:
    x = df[col]
    is_cat = is_text(x) or x.nunique() <= 10
    if is_cat:
        table = pd.crosstab(x.astype(str), y)
        p = chi2_contingency(table)[1]
        strength = cramers_v(table)
        test = "chi-square"
    else:
        p = mannwhitneyu(x[y == 1].dropna(), x[y == 0].dropna())[1]
        strength = np.nan
        test = "Mann-Whitney"
    auc = single_feature_auc(x.astype(str) if is_cat else x, y)
    lift, top_group = max_lift(x.astype(str) if is_cat else x, y)
    rows.append({
        "feature": col, "type": "categorical" if is_cat else "numeric", "test": test,
        "p_value": p, "cramers_v": strength, "single_feature_auc": auc,
        "max_lift": lift, "highest_risk_group": top_group,
        "verdict": verdict(p, auc, lift if pd.notna(lift) else 0),
    })

report = pd.DataFrame(rows).sort_values("single_feature_auc", ascending=False)
report.to_csv("feature_signal_report.csv", index=False)
pd.set_option("display.width", 200)
print("STAGE 1 - Feature signal report (Denied vs Paid)")
print(report.round(4).to_string(index=False), "\n")

# Denial-rate-by-group tables for the KEEP features (the "proof" you show in the README)
for col in report.loc[report["verdict"] == "KEEP", "feature"]:
    x = df[col]
    if not is_text(x) and x.nunique() > 10:
        x = pd.qcut(x, q=5, duplicates="drop").astype(str)
    t = y.groupby(x).agg(claims="size", denial_rate="mean")
    t["lift_vs_avg"] = t["denial_rate"] / base_rate
    print(f"--- {col} ---")
    print(t.round(3).to_string(), "\n")

# ---------------------------------------------------------------------------
# 4. STAGE 2 CHECK: among DENIED claims, does each feature separate the reasons?
# ---------------------------------------------------------------------------
denied = df[y == 1].copy()
reasons = denied[REASON_COL].astype(str)
s2_rows = []
for col in features:
    x = denied[col]
    if is_text(x) or x.nunique() <= 10:
        table = pd.crosstab(x.astype(str), reasons)
        p, strength = chi2_contingency(table)[1], cramers_v(table)
    else:
        groups = [x[reasons == r].dropna() for r in reasons.unique()]
        p, strength = kruskal(*groups)[1], np.nan
    s2_rows.append({"feature": col, "p_value": p, "cramers_v": strength,
                    "separates_reasons": "YES" if p < P_VALUE_CUTOFF else "no"})
s2 = pd.DataFrame(s2_rows).sort_values("p_value")
s2.to_csv("stage2_reason_signal.csv", index=False)
print("STAGE 2 - Which features help tell denial reasons apart?")
print(s2.round(4).to_string(index=False), "\n")

# Reason coverage: for each reason, which feature value is most over-represented?
# A reason whose best lift is low has NOTHING in the data to be recognised by.
cov_rows = []
for r in sorted(reasons.unique()):
    is_r = (reasons == r).astype(int)
    best = (None, None, 0.0)
    for col in features:
        x = denied[col]
        if not is_text(x) and x.nunique() > 10:
            x = pd.qcut(x, q=4, duplicates="drop").astype(str)
        x = x.astype(str)
        # Only count a feature if its link to THIS reason passes a significance test.
        # Stops "one doctor had a few extra CO-29s by luck" from counting as a signal.
        if chi2_contingency(pd.crosstab(x, is_r))[1] >= 0.01:
            continue
        g = is_r.groupby(x).agg(["mean", "size"])
        g = g[g["size"] >= 20]
        if g.empty:
            continue
        lift = g["mean"].max() / is_r.mean()
        if lift > best[2]:
            best = (col, g["mean"].idxmax(), lift)
    cov_rows.append({"denial_reason": r, "claims": int(is_r.sum()),
                     "strongest_feature": best[0], "value": best[1],
                     "lift": round(best[2], 2),
                     "status": "OK" if best[2] >= 2 else "WEAK SPOT - add a feature"})
coverage = pd.DataFrame(cov_rows)
coverage.to_csv("reason_coverage.csv", index=False)
print("Denial reason coverage (each reason needs something to be recognised by)")
print(coverage.to_string(index=False), "\n")

# ---------------------------------------------------------------------------
# 5. CHART for the README
# ---------------------------------------------------------------------------
plot = report.sort_values("single_feature_auc")
colors = [PURPLE if v == "KEEP" else "#BBBBBB" for v in plot["verdict"]]
fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(plot))))
ax.barh(plot["feature"], plot["single_feature_auc"] - 0.5, left=0.5, color=colors)
ax.axvline(0.5, color="black", lw=0.8)
ax.axvline(MIN_AUC, color=PURPLE, ls="--", lw=0.8)
ax.set_xlabel("Single-feature AUC  (0.50 = no better than a coin flip)")
ax.set_title("Feature signal check - Denied vs Paid (purple = KEEP)")
plt.tight_layout()
plt.savefig("feature_signal_chart.png", dpi=150)
print("Saved: feature_signal_report.csv, stage2_reason_signal.csv, "
      "reason_coverage.csv, feature_signal_chart.png")
