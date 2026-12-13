"""
stage1_model.py  --  Stage 1: will this claim be DENIED or PAID?

Steps:
  1. Load train/test (split by date: train = year 1, test = year 2)
  2. Use only the features that passed feature_signal_check.py
  3. Compare against simple RULES a billing office could use without ML
  4. Train Decision Tree and Gradient Boosting (class-weighted)
  5. Choose the decision threshold on a VALIDATION period (never on test)
  6. Report business metrics: PR-AUC, "review top X% -> catch Y% of denials", dollars
  7. Permutation importance (which features the model really relies on)
  8. Save charts, the scored test claims (for Power BI), and the model (for Project 5)
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

PURPLE = "#6B007B"
Path("images").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

# Assumed cost for staff to rework one denied claim. Industry write-ups commonly
# cite about $25 per claim for practices (hospitals are higher). Change it to the
# figure from the source you cite in the README.
REWORK_COST_PER_CLAIM = 25

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
train = pd.read_csv("train.csv").sort_values("service_date").reset_index(drop=True)
test = pd.read_csv("test.csv").sort_values("service_date").reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. FEATURES  (chosen with feature_signal_check.py -- real causes only,
#    all known BEFORE the claim is submitted; proxies like raw cpt_code,
#    icd10_code and provider are deliberately left out)
# ---------------------------------------------------------------------------
categorical_features = [
    "prior_auth_obtained",         # CO-197 driver
    "dx_meets_coverage_criteria",  # CO-50 driver
    "payer",                       # payers differ in how strict they are
]
numeric_features = [
    "is_valid_pairing",            # CO-11 driver
    "missing_required_field",      # CO-16 driver
    "is_duplicate_submission",     # CO-18 driver
    "days_past_filing_limit",      # CO-29 driver
    "provider_rolling_denial_rate",  # provider's track record (hidden documentation risk)
]
FEATURES = categorical_features + numeric_features
TARGET = "will_deny"

preprocessor = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
    remainder="passthrough",
)


def make_pipeline(model):
    # clone() gives every model its OWN fresh copy -- this avoids the earlier
    # bug where two models accidentally shared one fitted object.
    return Pipeline([("preprocess", clone(preprocessor)), ("model", clone(model))])


def fit(pipeline, X, y):
    weights = compute_sample_weight("balanced", y)   # denied claims count more
    pipeline.fit(X, y, model__sample_weight=weights)
    return pipeline


MODELS = {
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

# ---------------------------------------------------------------------------
# 3. VALIDATION SPLIT for choosing the threshold
#    Last 3 months of the TRAIN year = validation. The test year stays untouched
#    until the very end, so the final numbers are honest.
# ---------------------------------------------------------------------------
val_start = (pd.to_datetime(train["service_date"]).max() - pd.DateOffset(months=3)).strftime("%Y-%m-%d")
fit_part = train[train["service_date"] < val_start]
val_part = train[train["service_date"] >= val_start]


def best_threshold(probs, y):
    """Threshold with the best F1 (balance of precision and recall)."""
    candidates = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y, (probs >= t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


# ---------------------------------------------------------------------------
# 4. RULE BASELINES  -- what could a billing office do WITHOUT a model?
# ---------------------------------------------------------------------------
y_test = test[TARGET].to_numpy()
rules = {
    "Rule: flag if no prior auth": (test["prior_auth_obtained"] == "No"),
    "Rule: flag if ANY known problem (scrubber)": (
        (test["prior_auth_obtained"] == "No") | (test["is_valid_pairing"] == 0)
        | (test["icd_specialty_mismatch"] == 1) | (test["missing_required_field"] == 1)
        | (test["is_duplicate_submission"] == 1) | (test["days_past_filing_limit"] > 0)
        | (test["dx_meets_coverage_criteria"] == "No")
    ),
}

results = []
for name, flagged in rules.items():
    pred = flagged.astype(int).to_numpy()
    results.append({"approach": name, "threshold": "-", "ROC_AUC": np.nan, "PR_AUC": np.nan,
                    "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
                    "f1": f1_score(y_test, pred)})

# ---------------------------------------------------------------------------
# 5. TRAIN AND EVALUATE THE MODELS
# ---------------------------------------------------------------------------
final = {}
for name, model in MODELS.items():
    # (a) pick the threshold on the validation period
    p_val = fit(make_pipeline(model), fit_part[FEATURES], fit_part[TARGET]).predict_proba(val_part[FEATURES])[:, 1]
    threshold = best_threshold(p_val, val_part[TARGET])

    # (b) retrain on the FULL train year, then score the test year once
    pipe = fit(make_pipeline(model), train[FEATURES], train[TARGET])
    probs = pipe.predict_proba(test[FEATURES])[:, 1]
    pred = (probs >= threshold).astype(int)
    final[name] = {"pipeline": pipe, "probs": probs, "pred": pred, "threshold": threshold}

    results.append({"approach": name, "threshold": round(threshold, 2),
                    "ROC_AUC": roc_auc_score(y_test, probs),
                    "PR_AUC": average_precision_score(y_test, probs),
                    "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
                    "f1": f1_score(y_test, pred)})

results = pd.DataFrame(results)
print(f"Test year: {len(test):,} claims, {y_test.sum():,} denied ({y_test.mean():.1%})\n")
print("=== Stage 1 comparison on the TEST year (Denied class) ===")
print("PR-AUC baseline (random guessing) =", round(y_test.mean(), 3))
print(results.round(3).to_string(index=False), "\n")
results.round(3).to_csv("stage1_results.csv", index=False)

best_name = results[results["approach"].isin(MODELS)].sort_values("PR_AUC").iloc[-1]["approach"]
best = final[best_name]
print(f"Best model: {best_name} (threshold {best['threshold']:.2f})")
print(classification_report(y_test, best["pred"], target_names=["Paid", "Denied"]))
print("Confusion matrix (rows = actual, cols = predicted):")
print(confusion_matrix(y_test, best["pred"]), "\n")

# ---------------------------------------------------------------------------
# 6. BUSINESS VIEW: if the billing team reviews the riskiest X% of claims
#    before submission, how many denials (and dollars) do they catch?
# ---------------------------------------------------------------------------
scored = test[["claim_id", "service_date", "payer", "specialty", "provider",
               "billed_amount", "denial_reason_code", TARGET]].copy()
scored["denial_probability"] = best["probs"].round(4)
scored = scored.sort_values("denial_probability", ascending=False).reset_index(drop=True)

total_denials = scored[TARGET].sum()
total_denied_dollars = scored.loc[scored[TARGET] == 1, "billed_amount"].sum()
capture_rows = []
for share in [0.05, 0.10, 0.15, 0.20, 0.30]:
    top = scored.head(int(len(scored) * share))
    caught = top[TARGET].sum()
    capture_rows.append({
        "review_top": f"{share:.0%}",
        "claims_reviewed": len(top),
        "denials_caught": int(caught),
        "share_of_all_denials": caught / total_denials,
        "precision": caught / len(top),
        "lift_vs_random": (caught / len(top)) / y_test.mean(),
        "denied_dollars_caught": top.loc[top[TARGET] == 1, "billed_amount"].sum(),
        "rework_cost_avoided": caught * REWORK_COST_PER_CLAIM,
    })
capture = pd.DataFrame(capture_rows)
capture.to_csv("stage1_capture_table.csv", index=False)
print("=== Review the riskiest X% of claims before submission ===")
print(capture.round(3).to_string(index=False))
print(f"(Total denied dollars in test year: ${total_denied_dollars:,.0f}; "
      f"rework cost assumed ${REWORK_COST_PER_CLAIM}/claim)\n")

# ---------------------------------------------------------------------------
# 6b. SAME WORKLOAD COMPARISON: model vs scrubber rule
#     Staff can only review so many claims a day. The scrubber flags claims but
#     cannot say which flag is riskiest, so with limited time staff work its flags
#     in no particular order (= its average precision). The model works riskiest first.
# ---------------------------------------------------------------------------
scrubber_flags = rules["Rule: flag if ANY known problem (scrubber)"].to_numpy()
scrubber_flagged = int(scrubber_flags.sum())
scrubber_denials_in_flags = int(y_test[scrubber_flags].sum())
scrubber_precision = scrubber_denials_in_flags / scrubber_flagged

workload_rows = []
for share in [0.05, 0.10, 0.15]:
    n = int(len(scored) * share)
    model_caught = int(scored.head(n)[TARGET].sum())
    scrubber_caught = round(min(n, scrubber_flagged) * scrubber_precision)
    workload_rows.append({
        "claims_staff_can_review": f"{n:,} ({share:.0%})",
        "scrubber_denials_caught": scrubber_caught,
        "model_denials_caught": model_caught,
        "extra_denials_caught_by_model": model_caught - scrubber_caught,
        "improvement": f"{(model_caught - scrubber_caught) / scrubber_caught:+.0%}",
    })
workload = pd.DataFrame(workload_rows)
workload.to_csv("stage1_workload_comparison.csv", index=False)
print("=== Same workload: model (riskiest first) vs scrubber (flags in any order) ===")
print(f"(Scrubber flags {scrubber_flagged:,} claims; {scrubber_precision:.0%} of them are denied)")
print(workload.to_string(index=False), "\n")

# ---------------------------------------------------------------------------
# 7. PERMUTATION IMPORTANCE -- shuffle one feature at a time on the TEST year
#    and measure how much PR-AUC drops. Bigger drop = the model relies on it more.
#    (More honest than the tree's built-in importance.)
# ---------------------------------------------------------------------------
perm = permutation_importance(best["pipeline"], test[FEATURES], y_test,
                              scoring="average_precision", n_repeats=10, random_state=42)
importance = pd.DataFrame({"feature": FEATURES, "PR_AUC_drop": perm.importances_mean,
                           "std": perm.importances_std}).sort_values("PR_AUC_drop", ascending=False)
importance.to_csv("stage1_permutation_importance.csv", index=False)
print("=== Permutation importance (drop in PR-AUC when the feature is shuffled) ===")
print(importance.round(4).to_string(index=False), "\n")

# ---------------------------------------------------------------------------
# 8. SAVE CHARTS, SCORED CLAIMS AND THE MODEL
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, best["pred"], display_labels=["Paid", "Denied"],
                                        ax=ax, cmap="Purples", colorbar=False)
ax.set_title(f"Stage 1: {best_name} (threshold {best['threshold']:.2f})")
plt.tight_layout()
plt.savefig("images/stage1_confusion_matrix.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
imp = importance.sort_values("PR_AUC_drop")
ax.barh(imp["feature"].str.replace("_", " "), imp["PR_AUC_drop"], xerr=imp["std"], color=PURPLE)
ax.set_xlabel("Drop in PR-AUC when shuffled")
ax.set_title("Stage 1: Permutation importance")
plt.tight_layout()
plt.savefig("images/stage1_feature_importance.png", dpi=150)
plt.close()

# Cumulative gains chart: % of denials caught vs % of claims reviewed
cum = scored[TARGET].cumsum() / total_denials
pct = np.arange(1, len(scored) + 1) / len(scored)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(pct * 100, cum * 100, color=PURPLE, lw=2, label=best_name)
ax.plot([0, 100], [0, 100], color="grey", ls="--", label="Random review")
ax.set_xlabel("% of claims reviewed (riskiest first)")
ax.set_ylabel("% of all denials caught")
ax.set_title("Stage 1: Pre-submission review - denials caught")
ax.legend()
plt.tight_layout()
plt.savefig("images/stage1_cumulative_gains.png", dpi=150)
plt.close()

scored.to_csv("stage1_scored_test_claims.csv", index=False)   # for a Power BI work queue
joblib.dump({"pipeline": best["pipeline"], "threshold": best["threshold"], "features": FEATURES},
            "models/stage1_pipeline.joblib")                  # reused by Project 5

print("Saved: stage1_results.csv, stage1_capture_table.csv, stage1_workload_comparison.csv,")
print("       stage1_permutation_importance.csv,")
print("       stage1_scored_test_claims.csv, models/stage1_pipeline.joblib,")
print("       images/stage1_confusion_matrix.png, stage1_feature_importance.png, stage1_cumulative_gains.png")
