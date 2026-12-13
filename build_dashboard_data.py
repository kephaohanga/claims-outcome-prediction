"""
build_dashboard_data.py  --  prepares clean tables for the Power BI dashboard.

Why a script instead of doing it in Power BI?
  The dashboard needs Stage 1's risk score, Stage 2's predicted reason and the
  claim's problem flags in ONE table. Doing that join here (in Python, where the
  models live) keeps Power BI simple: load the CSVs, build visuals.

Run AFTER stage1_model.py and stage2_model.py.
Output folder: powerbi/
  dashboard_claims.csv   one row per test-year claim (the main table)
  dashboard_gains.csv    data for the "denials caught vs claims reviewed" chart
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUT = Path("powerbi")
OUT.mkdir(exist_ok=True)

test = pd.read_csv("test.csv")
stage1 = joblib.load("models/stage1_pipeline.joblib")
stage2 = joblib.load("models/stage2_pipeline.joblib")

# ---------------------------------------------------------------------------
# 1. Scores from the saved models
# ---------------------------------------------------------------------------
test["denial_probability"] = stage1["pipeline"].predict_proba(test[stage1["features"]])[:, 1].round(4)
test["flagged"] = np.where(test["denial_probability"] >= stage1["threshold"], "Yes", "No")

# Stage 2 names the reason for flagged claims only (that is how it is used)
test["predicted_reason"] = ""
is_flagged = test["flagged"] == "Yes"
test.loc[is_flagged, "predicted_reason"] = stage2["pipeline"].predict(test.loc[is_flagged, stage2["features"]])
test["route_to_team"] = test["predicted_reason"].map({
    "CO-11": "Coding review", "CO-16": "Front desk / billing", "CO-18": "Billing",
    "CO-29": "Billing", "CO-50": "Clinical documentation", "CO-197": "Authorization team",
}).fillna("")
test["recommended_action"] = test["predicted_reason"].map(stage2["routing"]).fillna("")

# ---------------------------------------------------------------------------
# 2. Risk tier by RANK -- matches the "review the riskiest X%" story
# ---------------------------------------------------------------------------
test["risk_rank"] = test["denial_probability"].rank(ascending=False, method="first").astype(int)
pct = test["risk_rank"] / len(test)
test["risk_tier"] = np.select(
    [pct <= 0.05, pct <= 0.10, pct <= 0.15],
    ["1 - Top 5%", "2 - Top 5-10%", "3 - Top 10-15%"],
    default="4 - Lower risk",
)

# ---------------------------------------------------------------------------
# 3. Top risk driver in plain English (first visible problem, payer check order)
# ---------------------------------------------------------------------------
def all_problems(row):
    """Every visible problem on the claim, in the payer's check order."""
    found = []
    if row["days_past_filing_limit"] > 0:
        found.append("Past timely filing limit")
    if row["is_duplicate_submission"] == 1:
        found.append("Duplicate submission")
    if row["missing_required_field"] == 1:
        found.append("Missing required field")
    if row["prior_auth_obtained"] == "No":
        found.append("No prior authorization")
    if row["is_valid_pairing"] == 0:
        found.append("ICD/CPT mismatch")
    if row["dx_meets_coverage_criteria"] == "No":
        found.append("Diagnosis fails coverage criteria")
    return found


problems = test.apply(all_problems, axis=1)
test["problem_count"] = problems.str.len()
# Full list for the work queue, so staff see EVERY problem on the claim
test["problems_found"] = problems.str.join("; ").replace("", "None visible")
# First problem only, for charts (one category per claim)
test["top_risk_driver"] = problems.str[0].fillna("No visible problem (payer/provider history)")

# ---------------------------------------------------------------------------
# 3b. WHO FIXES WHAT -- one team per PROBLEM, not per predicted reason.
#     The predicted reason answers "why would the payer deny it?" (one reason).
#     The work queue must answer "what must be fixed before we send it?"
#     (every problem). Fixing only the first problem leads to a second denial.
# ---------------------------------------------------------------------------
NO_VISIBLE = "No visible problem (payer/provider history)"
PROBLEM_OWNER = {
    # problem                              (owning team,                 action before submission)
    "Past timely filing limit":            ("Billing",                   "Check for a timely-filing exception and attach proof; otherwise prepare write-off"),
    "Duplicate submission":                ("Billing",                   "Confirm an identical claim was already sent; do not resubmit"),
    "Missing required field":              ("Front desk / registration", "Add the missing field (see missing_field_type)"),
    "No prior authorization":              ("Authorization team",        "Obtain authorization or request retro-authorization"),
    "ICD/CPT mismatch":                    ("Coding review",             "Correct the ICD-10/CPT pairing against the documentation"),
    "Diagnosis fails coverage criteria":   ("Clinical documentation",    "Query the provider for documentation that supports medical necessity"),
    NO_VISIBLE:                            ("Clinical documentation",    "Review documentation quality (provider/payer history shows elevated risk)"),
}

flagged_claims = test[test["flagged"] == "Yes"]
task_rows = []
for claim_id, claim_problems in zip(flagged_claims["claim_id"], problems[flagged_claims.index]):
    for problem in (claim_problems or [NO_VISIBLE]):
        team, action = PROBLEM_OWNER[problem]
        task_rows.append({"claim_id": claim_id, "problem": problem,
                          "owning_team": team, "action": action})
claim_problems_table = pd.DataFrame(task_rows)
claim_problems_table.to_csv(OUT / "claim_problems.csv", index=False)

# Summary on each claim: every team that must touch it before submission
teams_per_claim = (claim_problems_table.drop_duplicates(["claim_id", "owning_team"])
                   .groupby("claim_id")["owning_team"].agg(lambda t: "; ".join(t)))
test["teams_needed"] = test["claim_id"].map(teams_per_claim).fillna("")
test["teams_count"] = test["teams_needed"].apply(lambda t: len(t.split("; ")) if t else 0)

# Helpful extras for Power BI
test["service_month"] = pd.to_datetime(test["service_date"]).dt.to_period("M").dt.to_timestamp()
test["actual_outcome"] = np.where(test["will_deny"] == 1, "Denied", "Paid")
test["billed_amount"] = test["billed_amount"].astype(float)

columns = [
    "claim_id", "service_date", "service_month", "submission_date", "payer", "payer_type",
    "specialty", "provider", "cpt_code", "icd10_code", "billed_amount",
    "denial_probability", "risk_rank", "risk_tier", "flagged", "top_risk_driver",
    "problems_found", "problem_count", "teams_needed", "teams_count",
    "predicted_reason", "route_to_team", "recommended_action",
    # problem flags (for the provider feedback page)
    "prior_auth_obtained", "is_valid_pairing", "missing_required_field", "missing_field_type",
    "is_duplicate_submission", "days_past_filing_limit", "dx_meets_coverage_criteria",
    "provider_rolling_denial_rate",
    # actual outcome (ONLY for the model-validation page -- unknown in real life)
    "actual_outcome", "will_deny", "denial_reason_code",
]
test.sort_values("risk_rank")[columns].to_csv(OUT / "dashboard_claims.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Cumulative gains data (one row per 1% of claims reviewed)
# ---------------------------------------------------------------------------
ranked = test.sort_values("risk_rank")
total_denials = ranked["will_deny"].sum()
rows = []
for p in range(0, 101):
    n = int(len(ranked) * p / 100)
    rows.append({"pct_claims_reviewed": p,
                 "pct_denials_caught_model": round(100 * ranked["will_deny"].head(n).sum() / total_denials, 1),
                 "pct_denials_caught_random": p})
pd.DataFrame(rows).to_csv(OUT / "dashboard_gains.csv", index=False)

print(f"Saved powerbi/dashboard_claims.csv ({len(test):,} claims, {is_flagged.sum():,} flagged)")
print("Saved powerbi/dashboard_gains.csv")
print(f"Saved powerbi/claim_problems.csv ({len(claim_problems_table):,} fix tasks for {claim_problems_table['claim_id'].nunique():,} flagged claims)")
print("\nTop risk drivers among flagged claims:")
print(test.loc[is_flagged, "top_risk_driver"].value_counts().to_string())
