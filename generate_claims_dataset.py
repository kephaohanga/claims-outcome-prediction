import csv
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
# Set a deterministic seed so the synthetic data is reproducible.
random.seed(42)

# Build paths relative to this script.
BASE_DIR = Path(__file__).resolve().parent
REFERENCE_FILE = BASE_DIR / "reference-data.json"
OUTPUT_FILE = BASE_DIR / "claims_dataset.csv"

# Clinical reference pairs that will be used to seed ICD-10/CPT combinations.
with REFERENCE_FILE.open("r", encoding="utf-8") as fh:
    reference_pairs = json.load(fh)

valid_pairs = {(item["icd10"], item["cpt"]) for item in reference_pairs}
procedure_lookup = {item["cpt"]: item["procedure"] for item in reference_pairs}

# Configuration for the synthetic dataset.
ROW_COUNT = 12000
# Fixed end date so the dataset is identical every time it is regenerated
# (date.today() would shift every claim date each day you run it).
END_DATE = date(2026, 8, 14)
payers = ["Aetna", "BCBS", "Medicare", "UnitedHealth", "Cigna"]

# Maps each payer to its type, used later for payer-aware timely-filing logic.
PAYER_TYPE = {
    "Aetna": "Commercial",
    "BCBS": "Commercial",
    "Cigna": "Commercial",
    "UnitedHealth": "Commercial",
    "Medicare": "Medicare",
}
# Realistic timely-filing limits, in days, by payer type.
TIMELY_FILING_LIMIT = {
    "Commercial": 180,
    "Medicare": 365,
}
SPECIALTY_MAP = {
    "S06.5X9A": "Internal Medicine",
    "K43.6": "Gastroenterology/General Surgery",
    "K40.90": "Gastroenterology/General Surgery",
    "J35.01": "Internal Medicine",
    "K40.30": "Gastroenterology/General Surgery",
    "K80.20": "Gastroenterology/General Surgery",
    "M17.11": "Orthopedics",
    "S42.022A": "Orthopedics",
    "M23.252": "Orthopedics",
    "S52.571A": "Orthopedics",
    "M66.252": "Orthopedics",
    "R55": "Cardiology",
    "I74.2": "Vascular Surgery",
    "I70.261": "Cardiology",
    "S72.352A": "Orthopedics",
    "S82.251A": "Orthopedics",
    "M17.0": "Orthopedics",
    "S43.005A": "Orthopedics",
    "M23.52": "Orthopedics",
    "S62.317A": "Orthopedics",
    "M16.11": "Orthopedics",
    "E11.52": "Orthopedics",
    "T84.84XA": "Orthopedics",
    "H65.23": "Internal Medicine",
    "I48.91": "Cardiology",
    "I25.10": "Cardiology",
    "R00.2": "Cardiology",
    "J45.40": "Pulmonology",
    "G47.33": "Pulmonology",
    "K21.9": "Gastroenterology/General Surgery",
    "Z12.11": "Gastroenterology/General Surgery",
    "M16.12": "Orthopedics",
    "S52.502A": "Orthopedics",
    "M75.101": "Orthopedics",
    "J34.2": "Internal Medicine",
    "H90.3": "Internal Medicine",
    "H25.11": "Ophthalmology",
    "H40.1111": "Ophthalmology",
    "E11.3293": "Ophthalmology",
    "C44.319": "Dermatology",
    "L82.0": "Dermatology",
    "D48.5": "Dermatology",
    "R31.0": "Urology/Nephrology",
    "N20.0": "Urology/Nephrology",
    "C61": "Urology/Nephrology",
    "Z12.4": "Gynecology",
    "N92.0": "Gynecology",
    "D25.1": "Gynecology",
    "E04.1": "Internal Medicine",
    "E11.9": "Internal Medicine",
    "F32.1": "Internal Medicine",
    "F90.2": "Internal Medicine",
    "M17.12": "Orthopedics",
    "M47.816": "Orthopedics",
    "M20.11": "Orthopedics",
    "L60.0": "Internal Medicine",
    "I83.811": "Vascular Surgery",
    "I70.213": "Cardiology",
    "R91.1": "Pulmonology",
    "R10.11": "Internal Medicine",
    "N63.10": "Internal Medicine",
    "C50.911": "Internal Medicine",
    "C18.9": "Gastroenterology/General Surgery",
    "N18.6": "Urology/Nephrology",
    "S01.80XA": "Internal Medicine",
    "J30.1": "Internal Medicine",
}

# Which facilities offer which specialties. Not every facility offers every
# specialty -- this reflects that real hospital systems have different
# service lines at different locations.
FACILITY_SPECIALTIES = {
    "Northwell Billing Center": ["Orthopedics", "Cardiology", "Vascular Surgery",
                                  "Gastroenterology/General Surgery", "Urology/Nephrology",
                                  "Internal Medicine", "Pulmonology"],
    "Harborview Medical Group": ["Orthopedics", "Cardiology", "Ophthalmology",
                                  "Dermatology", "Gynecology", "Internal Medicine",
                                  "Gastroenterology/General Surgery"],
    "Summit Health Partners": ["Orthopedics", "Pulmonology", "Urology/Nephrology",
                                "Gynecology", "Vascular Surgery", "Internal Medicine"],
    "Cedar Valley Physicians": ["Orthopedics", "Dermatology", "Ophthalmology",
                                 "Gastroenterology/General Surgery", "Internal Medicine",
                                 "Cardiology"],
}

# Build 2 individual providers for every facility+specialty combination,
# deterministically from the fixed random seed so results stay reproducible.
FIRST_NAMES = ["James", "Maria", "Robert", "Linda", "David", "Susan", "Michael",
               "Patricia", "John", "Jennifer", "Carlos", "Angela", "Steven", "Karen",
               "Brian", "Nancy", "Kevin", "Laura", "Eric", "Michelle"]
LAST_NAMES = ["Chen", "Okafor", "Reyes", "Patel", "Nguyen", "Brooks", "Kowalski",
              "Singh", "Delgado", "Whitfield", "Osei", "Marsh", "Tanaka", "Alvarez",
              "Fitzgerald", "Iwu", "Novak", "Santos", "Berger", "Mbeki"]

name_pool = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
random.shuffle(name_pool)
name_iter = iter(name_pool)

PROVIDERS_BY_FACILITY_SPECIALTY = {}
for facility, specialties in FACILITY_SPECIALTIES.items():
    PROVIDERS_BY_FACILITY_SPECIALTY[facility] = {}
    for specialty in specialties:
        first1, last1 = next(name_iter)
        first2, last2 = next(name_iter)
        PROVIDERS_BY_FACILITY_SPECIALTY[facility][specialty] = [
            f"Dr. {first1} {last1}",
            f"Dr. {first2} {last2}",
        ]

# Which facilities offer a given specialty -- used to pick a valid facility
# for each claim based on its specialty.
FACILITIES_BY_SPECIALTY = {}
for facility, specialties in FACILITY_SPECIALTIES.items():
    for specialty in specialties:
        FACILITIES_BY_SPECIALTY.setdefault(specialty, []).append(facility)

denial_reason_map = {
    "CO-11": "Diagnosis inconsistent with procedure",
    "CO-50": "Not medically necessary",
    "CO-197": "Missing prior authorization",
    "CO-18": "Duplicate claim",
    "CO-29": "Timely filing limit expired",
    "CO-16": "Claim lacks information or has submission/billing errors",
}


# ============================================================
# DENIAL RULES: how likely a payer is to deny a claim that has each
# problem, and which reason code it uses.
# Real payers do not catch every error, so no rule is 100% --
# some problem claims still get paid (realistic noise).
# The payer checks each problem in this order (timeliness and duplicates
# first, clinical review last). Every problem is a separate check, so a
# claim with TWO problems has two chances to be caught -- its overall
# denial risk is higher than a claim with one problem.
# The first check that catches the claim decides the reason code.
# ============================================================
DENIAL_RULES = [
    # (problem flag in the claim,  base chance of denial,  reason code)
    ("is_late",                 0.90, "CO-29"),
    ("is_duplicate_submission", 0.80, "CO-18"),
    ("missing_required_field",  0.70, "CO-16"),
    ("missing_prior_auth",      0.60, "CO-197"),
    ("coding_error",            0.55, "CO-11"),
    ("fails_medical_necessity", 0.45, "CO-50"),
]

# Payers are not all equally strict. A multiplier above 1 means this payer
# catches that problem MORE often than average; below 1 means less often.
# A fixed rule list treats every payer the same -- a model can learn this.
PAYER_STRICTNESS = {
    "Medicare":     {"fails_medical_necessity": 1.8, "missing_prior_auth": 0.5,
                     "coding_error": 1.2},
    "UnitedHealth": {"missing_prior_auth": 1.4, "coding_error": 1.3},
    "Aetna":        {"missing_required_field": 1.25, "is_duplicate_submission": 1.15},
    "BCBS":         {"coding_error": 0.6, "missing_required_field": 0.7},
    "Cigna":        {"missing_prior_auth": 0.6, "fails_medical_necessity": 0.6},
}

# Procedures that payers review against coverage rules (LCD/NCD-style
# medical-necessity criteria): screening, imaging, testing, sleep studies,
# vein ablation and facet injections. Matched on the base CPT (no modifier).
NECESSITY_REVIEW_CPTS = {"45378", "95811", "36475", "64493", "95004", "93224",
                         "70450", "71250", "83036", "92133", "77065", "94010",
                         "92557", "76536", "76705", "93925"}
# Share of those claims whose diagnosis does NOT meet the coverage criteria.
DX_FAILS_CRITERIA_RATE = 0.20

# Claims with NONE of the problems above can still be denied occasionally,
# for reasons not visible on the claim (e.g. weak clinical documentation).
# Some providers document poorly, so their claims carry more of this
# hidden risk -- the provider's denial HISTORY is the only clue to it.
BACKGROUND_DENIAL_RATE = 0.02
HIGH_RISK_BACKGROUND_RATE = 0.12
BACKGROUND_REASONS = ["CO-50"] * 6 + ["CO-16"] * 4

# A few providers also make more front-end errors (coding, missing fields).
HIGH_RISK_PROVIDER_COUNT = 8
HIGH_RISK_ERROR_MULTIPLIER = 2.5

MISSING_FIELD_TYPES = ["Rendering provider NPI", "Member ID",
                       "Date of service", "Referring provider"]

# Patients can have more than one claim, so patient IDs are drawn from a
# pool smaller than the number of claims.
PATIENT_POOL_SIZE = 6000

# Pick the high-risk providers once (fixed by the random seed).
ALL_PROVIDERS = sorted({name for by_spec in PROVIDERS_BY_FACILITY_SPECIALTY.values()
                        for names in by_spec.values() for name in names})
HIGH_RISK_PROVIDERS = set(random.sample(ALL_PROVIDERS, HIGH_RISK_PROVIDER_COUNT))

start_date = END_DATE - timedelta(days=730)


def make_coding_error(icd10_code, cpt_code, procedure_name):
    """Introduce a realistic clinical coding error (CO-11 driver):
    a laterality flip, or a CPT the diagnosis does not support,
    or a diagnosis that does not fit the provider's specialty."""
    if "-LT" in cpt_code:
        return icd10_code, cpt_code.replace("-LT", "-RT"), procedure_name
    if "-RT" in cpt_code:
        return icd10_code, cpt_code.replace("-RT", "-LT"), procedure_name
    if random.random() < 0.5:
        # Wrong procedure code for this diagnosis
        for _ in range(200):
            candidate_cpt = random.choice(reference_pairs)["cpt"]
            if candidate_cpt != cpt_code and (icd10_code, candidate_cpt) not in valid_pairs:
                return icd10_code, candidate_cpt, procedure_lookup[candidate_cpt]
    # Wrong diagnosis code for this procedure (often from another specialty)
    for _ in range(200):
        candidate_icd = random.choice(reference_pairs)["icd10"]
        if (candidate_icd, cpt_code) not in valid_pairs:
            return candidate_icd, cpt_code, procedure_name
    return icd10_code, cpt_code, procedure_name


# ============================================================
# PASS 1: Generate every claim, INCLUDING its problems.
# Problems exist before the payer sees the claim -- exactly as in
# real life -- so a model can learn from them.
# ============================================================
all_claims = []

for idx in range(1, ROW_COUNT + 1):
    reference = random.choice(reference_pairs)
    icd10_code = reference["icd10"]
    cpt_code = reference["cpt"]
    procedure_name = reference["procedure"]

    specialty = SPECIALTY_MAP[icd10_code]
    facility = random.choice(FACILITIES_BY_SPECIALTY[specialty])
    provider = random.choice(PROVIDERS_BY_FACILITY_SPECIALTY[facility][specialty])

    payer = random.choice(payers)
    payer_type = PAYER_TYPE[payer]
    patient_id = f"PT-{random.randint(1, PATIENT_POOL_SIZE):05d}"
    patient_age_band = random.choice(["18-34", "35-44", "45-64", "65+"])

    surgical_specialties = {"Orthopedics", "Cardiology", "Vascular Surgery",
                             "Gastroenterology/General Surgery"}
    if specialty in surgical_specialties:
        place_of_service = random.choices(["21", "24", "23"], weights=[50, 40, 10])[0]
    else:
        place_of_service = random.choices(["11", "22", "23"], weights=[70, 25, 5])[0]

    units_billed = 1 if random.random() < 0.9 else random.randint(2, 3)

    # Most claims go out within 3 weeks; a small tail is very late.
    r = random.random()
    if r < 0.85:
        days_to_submission = random.randint(1, 21)
    elif r < 0.97:
        days_to_submission = random.randint(22, 150)
    else:
        days_to_submission = random.randint(151, 400)

    prior_auth_required_specialties = {"Orthopedics", "Cardiology", "Vascular Surgery", "Gynecology"}
    if specialty in prior_auth_required_specialties:
        prior_auth_obtained = "Yes" if random.random() < 0.90 else "No"
    else:
        prior_auth_obtained = "Not Required"

    # High-risk providers make front-end errors more often.
    error_multiplier = HIGH_RISK_ERROR_MULTIPLIER if provider in HIGH_RISK_PROVIDERS else 1.0

    # --- Problem: clinical coding error (drives CO-11) ---
    if random.random() < 0.035 * error_multiplier:
        icd10_code, cpt_code, procedure_name = make_coding_error(icd10_code, cpt_code, procedure_name)

    # --- Problem: diagnosis does not meet coverage criteria (drives CO-50) ---
    # Only procedures on the medical-necessity review list are checked.
    if cpt_code.split("-")[0] in NECESSITY_REVIEW_CPTS:
        dx_meets_coverage_criteria = "No" if random.random() < DX_FAILS_CRITERIA_RATE else "Yes"
    else:
        dx_meets_coverage_criteria = "Not Reviewed"

    # --- Problem: missing required field (drives CO-16) ---
    if random.random() < 0.02 * error_multiplier:
        missing_required_field = 1
        missing_field_type = random.choice(MISSING_FIELD_TYPES)
    else:
        missing_required_field = 0
        missing_field_type = ""

    base_amount = {
        "CT of the head without contrast": 450,
        "Repair of incarcerated ventral hernia, partial omentectomy": 5200,
        "Open left inguinal hernia repair with mesh (PHSL)": 4800,
        "Tonsillectomy (age >12 yrs)": 1800,
        "Repair of incarcerated left inguinal hernia with mesh (PHSL)": 5000,
        "Laparoscopic cholecystectomy": 4100,
        "Right total knee arthroplasty": 13800,
        "Left clavicle ORIF with fluoroscopy": 3600,
        "Left knee arthroscopic lateral meniscal repair": 3200,
        "ORIF right wrist": 4200,
        "Repair of left quadriceps - left lower extremity": 6500,
        "Insertion of implantable loop recorder": 2400,
        "Thrombectomy of the axillary and brachial arteries": 7200,
        "Popliteal to dorsalis pedis bypass graft using saphenous vein": 9800,
        "Left femur intramedullary nailing (displaced comminuted left femoral shaft fracture)": 12500,
        "Locking intramedullary rod fixation - fractured right tibia; Stryker": 11000,
        "Bilateral total knee arthroplasty": 16500,
        "Closed reduction of dislocated left shoulder": 2200,
        "Left knee exam under anesthesia; arthroscopy; ACL reconstruction": 7800,
        "Closed reduction and pin fixation of left fifth metacarpal base fracture": 2600,
        "Right total hip arthroplasty": 14500,
        "Right knee arthroscopy with trimming/debridement": 2200,
        "Open amputation of right third toe": 3100,
        "Removal of Knowles pins x3, right hip": 2600,
    }.get(procedure_name, 3000)

    billed_amount = round(random.uniform(base_amount * 0.85, base_amount * 1.15), 2)

    service_date = start_date + timedelta(days=random.randint(0, (END_DATE - start_date).days))
    submission_date = service_date + timedelta(days=days_to_submission)

    all_claims.append({
        "icd10_code": icd10_code, "cpt_code": cpt_code,
        "procedure_name": procedure_name, "specialty": specialty,
        "facility": facility, "provider": provider, "payer": payer,
        "payer_type": payer_type, "patient_id": patient_id,
        "patient_age_band": patient_age_band,
        "place_of_service": place_of_service, "units_billed": units_billed,
        "days_to_submission": days_to_submission,
        "prior_auth_obtained": prior_auth_obtained,
        "dx_meets_coverage_criteria": dx_meets_coverage_criteria,
        "missing_required_field": missing_required_field,
        "missing_field_type": missing_field_type,
        "billed_amount": billed_amount,
        "service_date": service_date, "submission_date": submission_date,
    })

# --- Problem: duplicate submission (drives CO-18) ---
# About 2% of claims are re-sent by mistake: same patient, procedure,
# provider and date of service, submitted again 5-30 days later.
for original in random.sample(all_claims, k=round(ROW_COUNT * 0.02)):
    duplicate = dict(original)
    extra_days = random.randint(5, 30)
    duplicate["days_to_submission"] = original["days_to_submission"] + extra_days
    duplicate["submission_date"] = original["submission_date"] + timedelta(days=extra_days)
    all_claims.append(duplicate)

# Duplicates must be detected from the DATA, the same way a claim scrubber
# would: has an identical claim already been submitted before this one?
all_claims.sort(key=lambda c: c["submission_date"])
seen = set()
for claim_id_number, claim in enumerate(all_claims, start=1):
    claim["claim_id"] = f"CLM-{claim_id_number:05d}"
    key = (claim["patient_id"], claim["cpt_code"], claim["service_date"], claim["provider"])
    claim["is_duplicate_submission"] = 1 if key in seen else 0
    seen.add(key)

# ============================================================
# PASS 2: The payer decides. Each claim's chance of denial comes
# from the problems it actually has (adjusted for the payer's
# strictness), and the reason code comes from the problem that
# caused it -- cause first, label second.
# ============================================================
rows = []
for claim in all_claims:
    icd10_code = claim["icd10_code"]
    cpt_code = claim["cpt_code"]
    specialty = claim["specialty"]
    payer_type = claim["payer_type"]
    billed_amount = claim["billed_amount"]

    # Engineered features (all knowable BEFORE submission)
    is_valid_pairing = 1 if (icd10_code, cpt_code) in valid_pairs else 0
    has_laterality_modifier = 1 if ("-LT" in cpt_code or "-RT" in cpt_code) else 0
    icd_specialty_mismatch = 1 if SPECIALTY_MAP.get(icd10_code) != specialty else 0
    days_past_filing_limit = claim["days_to_submission"] - TIMELY_FILING_LIMIT[payer_type]

    problems = {
        "is_late": days_past_filing_limit > 0,
        "is_duplicate_submission": claim["is_duplicate_submission"] == 1,
        "missing_required_field": claim["missing_required_field"] == 1,
        "missing_prior_auth": claim["prior_auth_obtained"] == "No",
        "coding_error": is_valid_pairing == 0,
        "fails_medical_necessity": claim["dx_meets_coverage_criteria"] == "No",
    }

    # The payer runs each check in order. Each problem the claim has is a
    # separate chance to be caught, adjusted for how strict THIS payer is.
    denial_code = ""
    strictness = PAYER_STRICTNESS.get(claim["payer"], {})
    for problem, base_chance, reason in DENIAL_RULES:
        if problems[problem]:
            chance = min(0.97, base_chance * strictness.get(problem, 1.0))
            if random.random() < chance:
                denial_code = reason
                break          # caught -- this check decides the reason

    # Hidden risk not visible on the claim (e.g. weak documentation).
    # Higher for providers who document poorly.
    if not denial_code:
        hidden_rate = (HIGH_RISK_BACKGROUND_RATE if claim["provider"] in HIGH_RISK_PROVIDERS
                       else BACKGROUND_DENIAL_RATE)
        if random.random() < hidden_rate:
            denial_code = random.choice(BACKGROUND_REASONS)

    if denial_code:
        status = "Denied"
        denial_desc = denial_reason_map[denial_code]
        paid_amount = 0.00
    else:
        status = "Paid"
        denial_desc = ""
        if random.random() < 0.15:
            paid_amount = round(billed_amount * random.uniform(0.55, 0.9), 2)
        else:
            paid_amount = round(billed_amount, 2)

    rows.append({
        "claim_id": claim["claim_id"],
        "patient_id": claim["patient_id"],
        "payer": claim["payer"],
        "payer_type": payer_type,
        "prior_auth_obtained": claim["prior_auth_obtained"],
        "dx_meets_coverage_criteria": claim["dx_meets_coverage_criteria"],
        "patient_age_band": claim["patient_age_band"],
        "place_of_service": claim["place_of_service"],
        "units_billed": claim["units_billed"],
        "provider": claim["provider"],
        "specialty": specialty,
        "icd10_code": icd10_code,
        "cpt_code": cpt_code,
        "is_valid_pairing": is_valid_pairing,
        "has_laterality_modifier": has_laterality_modifier,
        "icd_specialty_mismatch": icd_specialty_mismatch,
        "missing_required_field": claim["missing_required_field"],
        "missing_field_type": claim["missing_field_type"],
        "is_duplicate_submission": claim["is_duplicate_submission"],
        "days_past_filing_limit": days_past_filing_limit,
        "billed_amount": f"{billed_amount:.2f}",
        "paid_amount": f"{paid_amount:.2f}",
        "status": status,
        "will_deny": 1 if status == "Denied" else 0,
        "denial_reason_code": denial_code,
        "denial_reason_desc": denial_desc,
        "service_date": claim["service_date"].strftime("%Y-%m-%d"),
        "days_to_submission": claim["days_to_submission"],
        "submission_date": claim["submission_date"].strftime("%Y-%m-%d"),
    })

# Provider rolling denial rate: this provider's denial rate on EARLIER
# claims only (never including the current claim, which would leak the answer).
PRIOR_DENIAL_RATE = 0.10   # assumed starting value before a provider has history

rows.sort(key=lambda r: (r["service_date"], r["claim_id"]))
provider_history = {}
for row in rows:
    history = provider_history.setdefault(row["provider"], [])
    if history:
        row["provider_rolling_denial_rate"] = round(sum(history) / len(history), 4)
    else:
        row["provider_rolling_denial_rate"] = PRIOR_DENIAL_RATE
    history.append(row["status"] == "Denied")

# Write the CSV.
fieldnames = [
    "claim_id", "patient_id", "payer", "payer_type", "prior_auth_obtained",
    "dx_meets_coverage_criteria", "patient_age_band", "place_of_service", "units_billed", "provider",
    "specialty", "provider_rolling_denial_rate", "icd10_code", "cpt_code",
    "is_valid_pairing", "has_laterality_modifier", "icd_specialty_mismatch",
    "missing_required_field", "missing_field_type", "is_duplicate_submission",
    "days_past_filing_limit", "billed_amount", "paid_amount", "status",
    "will_deny", "denial_reason_code", "denial_reason_desc", "service_date",
    "days_to_submission", "submission_date",
]

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

denied = sum(r["will_deny"] for r in rows)
print(f"Created {len(rows)} records at {OUTPUT_FILE}")
print(f"Denied: {denied} ({denied / len(rows):.1%})")
