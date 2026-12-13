"""
stage2_model.py  --  Stage 2: for a denied claim, WHICH reason caused it?

Steps:
  1. Train on claims that were actually denied in the train year
  2. Use the features that passed feature_signal_check.py (Stage 2 + coverage tables)
  3. Compare against two baselines:
       - "always guess the most common reason"
       - a RULE: the payer's check order (late -> CO-29, duplicate -> CO-18, ...)
  4. Report accuracy, macro-F1 (treats every reason as equally important),
     per-reason results and top-2 accuracy
  5. END-TO-END test: run Stage 1 first, then Stage 2 on the claims Stage 1 flags
  6. Permutation importance, charts, a routed work queue, and the saved model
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
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

PURPLE = "#6B007B"
Path("images").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

# Which team fixes each denial reason -- turns a prediction into an action.
ROUTING = {
    "CO-11": "Coding review: correct ICD/CPT pairing or add documentation, then resubmit",
    "CO-16": "Front desk / billing: add the missing field and resubmit",
    "CO-18": "Billing: confirm it is a duplicate and void it (no resubmission)",
    "CO-29": "Billing: appeal with proof of timely filing, otherwise write off",
    "CO-50": "Clinical documentation: appeal with records supporting medical necessity",
    "CO-197": "Authorization team: request retro-authorization or appeal",
}

# ---------------------------------------------------------------------------
# 1. LOAD DATA -- Stage 2 learns only from claims that WERE denied
# ---------------------------------------------------------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
TARGET = "denial_reason_code"
train_denied = train[train["will_deny"] == 1].copy()
test_denied = test[test["will_deny"] == 1].copy()

print(f"Denied claims - train: {len(train_denied):,}   test: {len(test_denied):,}\n")
print("Denial reasons in train:")
print(train_denied[TARGET].value_counts().to_string(), "\n")

# ---------------------------------------------------------------------------
# 2. FEATURES -- every reason has a driver; proxies (raw codes, provider
#    names, specialty) are left out, as in Stage 1
# ---------------------------------------------------------------------------
categorical_features = ["prior_auth_obtained", "dx_meets_coverage_criteria", "payer"]
numeric_features = [
    "days_past_filing_limit",       # CO-29
    "is_duplicate_submission",      # CO-18
    "missing_required_field",       # CO-16
    "is_valid_pairing",             # CO-11
    "icd_specialty_mismatch",       # CO-11 (helps separate it from the others)
    "provider_rolling_denial_rate", # hidden documentation risk (CO-50 / CO-16)
]
FEATURES = categorical_features + numeric_features

preprocessor = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
    remainder="passthrough",
)


def make_pipeline(model):
    return Pipeline([("preprocess", clone(preprocessor)), ("model", clone(model))])


MODELS = {
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

# ---------------------------------------------------------------------------
# 3. BASELINES
# ---------------------------------------------------------------------------
y_test = test_denied[TARGET].to_numpy()
most_common = train_denied[TARGET].mode()[0]


def rule_reason(row):
    """The payer's check order. Claims with no visible problem get the most
    common reason among such claims in the TRAIN year."""
    if row["days_past_filing_limit"] > 0:
        return "CO-29"
    if row["is_duplicate_submission"] == 1:
        return "CO-18"
    if row["missing_required_field"] == 1:
        return "CO-16"
    if row["prior_auth_obtained"] == "No":
        return "CO-197"
    if row["is_valid_pairing"] == 0:
        return "CO-11"
    if row["dx_meets_coverage_criteria"] == "No":
        return "CO-50"
    return NO_PROBLEM_DEFAULT


no_problem = train_denied[
    (train_denied["days_past_filing_limit"] <= 0) & (train_denied["is_duplicate_submission"] == 0)
    & (train_denied["missing_required_field"] == 0) & (train_denied["prior_auth_obtained"] != "No")
    & (train_denied["is_valid_pairing"] == 1) & (train_denied["dx_meets_coverage_criteria"] != "No")
]
NO_PROBLEM_DEFAULT = no_problem[TARGET].mode()[0] if len(no_problem) else most_common

results = []
for name, pred in {
    f"Baseline: always '{most_common}'": np.full(len(y_test), most_common),
    "Rule: payer check order": test_denied.apply(rule_reason, axis=1).to_numpy(),
}.items():
    results.append({"approach": name, "accuracy": accuracy_score(y_test, pred),
                    "macro_F1": f1_score(y_test, pred, average="macro"), "top2_accuracy": np.nan})

# ---------------------------------------------------------------------------
# 4. TRAIN AND EVALUATE THE MODELS (on the true denials of the test year)
# ---------------------------------------------------------------------------
fitted = {}
for name, model in MODELS.items():
    pipe = make_pipeline(model)
    pipe.fit(train_denied[FEATURES], train_denied[TARGET],
             model__sample_weight=compute_sample_weight("balanced", train_denied[TARGET]))
    pred = pipe.predict(test_denied[FEATURES])
    proba = pipe.predict_proba(test_denied[FEATURES])
    classes = pipe.classes_
    top2 = classes[np.argsort(-proba, axis=1)[:, :2]]
    fitted[name] = {"pipeline": pipe, "pred": pred}
    results.append({"approach": name, "accuracy": accuracy_score(y_test, pred),
                    "macro_F1": f1_score(y_test, pred, average="macro"),
                    "top2_accuracy": np.mean([y in t for y, t in zip(y_test, top2)])})

results = pd.DataFrame(results)
results.round(3).to_csv("stage2_results.csv", index=False)
print("=== Stage 2 comparison on TEST-year denials ===")
print(f"(Random guessing across 6 reasons = {1/6:.1%} accuracy)")
print(results.round(3).to_string(index=False), "\n")

best_name = results[results["approach"].isin(MODELS)].sort_values("macro_F1").iloc[-1]["approach"]
best = fitted[best_name]
print(f"Best model: {best_name}")
print(classification_report(y_test, best["pred"], digits=3))

# ---------------------------------------------------------------------------
# 5. END-TO-END: Stage 1 flags claims -> Stage 2 names the reason
#    This is how it would run in a billing office, so it is the most honest test.
# ---------------------------------------------------------------------------
stage1 = joblib.load("models/stage1_pipeline.joblib")
flag_prob = stage1["pipeline"].predict_proba(test[stage1["features"]])[:, 1]
flagged = test[flag_prob >= stage1["threshold"]].copy()
flagged["predicted_reason"] = best["pipeline"].predict(flagged[FEATURES])

truly_denied = flagged["will_deny"] == 1
correct_reason = truly_denied & (flagged["predicted_reason"] == flagged[TARGET])
print("=== End to end: Stage 1 flags, then Stage 2 names the reason ===")
print(f"Claims flagged by Stage 1:            {len(flagged):,}")
print(f"  ...that were really denied:         {truly_denied.sum():,} ({truly_denied.mean():.1%})")
print(f"  ...denied AND reason correct:       {correct_reason.sum():,} "
      f"({correct_reason.sum() / truly_denied.sum():.1%} of the real denials flagged)")
print(f"Share of ALL test-year denials caught with the right reason: "
      f"{correct_reason.sum() / test['will_deny'].sum():.1%}\n")

# Routed work queue: riskiest first, with the team that should fix it
flagged["denial_probability"] = flag_prob[flag_prob >= stage1["threshold"]].round(4)
flagged["route_to"] = flagged["predicted_reason"].map(ROUTING)
queue_cols = ["claim_id", "service_date", "payer", "provider", "billed_amount",
              "denial_probability", "predicted_reason", "route_to"]
flagged.sort_values("denial_probability", ascending=False)[queue_cols].to_csv(
    "stage2_routed_work_queue.csv", index=False)

# ---------------------------------------------------------------------------
# 6. PERMUTATION IMPORTANCE, CHARTS, SAVED MODEL
# ---------------------------------------------------------------------------
perm = permutation_importance(best["pipeline"], test_denied[FEATURES], y_test,
                              scoring="f1_macro", n_repeats=10, random_state=42)
importance = pd.DataFrame({"feature": FEATURES, "macro_F1_drop": perm.importances_mean,
                           "std": perm.importances_std}).sort_values("macro_F1_drop", ascending=False)
importance.to_csv("stage2_permutation_importance.csv", index=False)
print("=== Permutation importance (drop in macro-F1 when the feature is shuffled) ===")
print(importance.round(4).to_string(index=False), "\n")

labels = sorted(np.unique(y_test))
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_test, best["pred"], labels=labels, normalize="true",
                                        values_format=".0%", ax=ax, cmap="Purples",
                                        colorbar=False, xticks_rotation=45)
ax.set_title(f"Stage 2: {best_name} (row = actual reason)")
plt.tight_layout()
plt.savefig("images/stage2_confusion_matrix.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
imp = importance.sort_values("macro_F1_drop")
ax.barh(imp["feature"].str.replace("_", " "), imp["macro_F1_drop"], xerr=imp["std"], color=PURPLE)
ax.set_xlabel("Drop in macro-F1 when shuffled")
ax.set_title("Stage 2: Permutation importance")
plt.tight_layout()
plt.savefig("images/stage2_feature_importance.png", dpi=150)
plt.close()

joblib.dump({"pipeline": best["pipeline"], "features": FEATURES, "routing": ROUTING},
            "models/stage2_pipeline.joblib")   # reused by Project 5

print("Saved: stage2_results.csv, stage2_permutation_importance.csv, stage2_routed_work_queue.csv,")
print("       models/stage2_pipeline.joblib, images/stage2_confusion_matrix.png, "
      "images/stage2_feature_importance.png")
