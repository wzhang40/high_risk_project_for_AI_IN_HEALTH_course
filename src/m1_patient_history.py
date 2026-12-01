"""
Module 1 — Patient history extraction (pandas only, no AI)
==========================================================

Goal: turn raw Synthea medical records (several CSV tables) into a short,
readable "health card" per person — the kind of summary a hiking group
would want to carry offline.

What you learn here:
  * how an electronic health record is split into tables that share a patient ID
  * what "current" means in the record (a START date and no STOP date)
  * basic cleaning: removing non-medical entries and duplicates
  * keeping medical codes (SNOMED, RxNorm) next to the text, so later modules
    can link these facts to drug labels and guidelines

Run:
    conda activate hrp-kg
    python src/m1_patient_history.py

Outputs (in data/processed/):
    persons.json        every living patient, structured
    group.json          the 6-person "hiking group" used in the demo
    group_cards.md      the group's health cards as plain text
"""

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "synthea"
OUT = ROOT / "data" / "processed"

# WHY fixed values: results must be reproducible for the evaluation. With
# date.today() a person's age (and so a triage answer, e.g. 'over 65') could
# change from one day to the next; without a seed the group would change every run.
GROUP_SIZE = 6
RANDOM_SEED = 42          # fixed seed -> the same group every run
TODAY = date(2026, 11, 26)  # fixed "today" -> ages don't change between runs

# Synthea records social circumstances (job, education, housing...) as
# "findings". They are not medical facts, so we leave them off the health card.
# This is data cleaning, not a medical rule.
#
# WHAT SOUNDS REASONABLE BUT DOESN'T WORK: "keep only '(disorder)' entries".
# SNOMED tags every description, e.g. 'Asthma (disorder)', 'Stress (finding)'.
# Filtering on the tag looks clean, but it also throws away medically important
# items that are tagged '(finding)' or '(situation)': obesity, prediabetes,
# chronic pain, pregnancy, 'History of myocardial infarction'. So we keep all
# tags and remove only clearly non-medical entries by keyword.
NON_MEDICAL_KEYWORDS = [
    "employment", "education", "educated", "labor force", "unemployed",
    "social", "housing", "transport", "criminal record", "violence",
    "intimate partner", "military", "refugee", "medication review due",
    "risk activity", "stress",
]


# ---------------------------------------------------------------------------
# Step 1: load the four tables we need
# ---------------------------------------------------------------------------
def load_tables():
    patients = pd.read_csv(RAW / "patients.csv")
    conditions = pd.read_csv(RAW / "conditions.csv")
    medications = pd.read_csv(RAW / "medications.csv")
    allergies = pd.read_csv(RAW / "allergies.csv")
    return patients, conditions, medications, allergies


# ---------------------------------------------------------------------------
# Small cleaning helpers
# ---------------------------------------------------------------------------
def clean_name(text):
    """Synthea adds numbers to names (e.g. 'Sharyl439'); remove them."""
    return re.sub(r"\d+", "", str(text)).strip()


def clean_description(text):
    """Remove the SNOMED type tag at the end, e.g. 'Asthma (disorder)' -> 'Asthma'."""
    return re.sub(
        r"\s*\((disorder|finding|situation|person|substance|organism|"
        r"morphologic abnormality)\)\s*$", "", str(text)
    ).strip()


# Words that describe dose, form, packaging or salt — not the active ingredient.
# Removing them turns
#   "Acetaminophen 325 MG / Oxycodone Hydrochloride 10 MG Oral Tablet [Percocet]"
# into "acetaminophen + oxycodone". (Text cleaning only; the RxNorm code is kept.)
MED_FILLER_WORDS = set("""
oral tablet tablets capsule capsules extended release delayed injectable suspension injection
inhalation solution dry powder inhaler mucosal spray nasal auto-injector transdermal system
ophthalmic gel topical cream ointment chewable prefilled syringe pack abuse-deterrent metered
dose actuat hr day mg ml unt mcg meq hydrochloride hydrobromide bitartrate phosphate succinate
besylate citrate maleate potassium sodium propionate acetate tartrate mesylate fumarate hyclate
monohydrate macrocrystals porcine modified usp inert ingredients drug implant intrauterine
granules for sublingual vaginal
""".split())


def short_med_name(description):
    """'Ibuprofen 400 MG Oral Tablet [Ibu]' -> 'ibuprofen'.

    WHY: the LLM and the drug labels talk about ingredients ('ibuprofen'), not
    about 'Ibuprofen 400 MG Oral Tablet [Ibu]'. Short names make the health card
    readable and make matching with label rules easier (Module 4).
    WHY NOT 'take the first word': fails for '24 HR Metformin...', 'NDA020800 0.3 ML
    Epinephrine...' and for combinations like 'Acetaminophen / Oxycodone'.
    """
    s = re.sub(r"\[.*?\]", " ", str(description))   # brand name in [ ]
    s = re.sub(r"\bNDA\d+\b", " ", s)                # FDA application number
    s = re.sub(r"[{}()]", " ", s)
    ingredients = []
    for part in s.split("/"):                        # '/' separates ingredients
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*", part)
                 if w.lower() not in MED_FILLER_WORDS]
        name = " ".join(words).lower()
        if name and name not in ingredients:
            ingredients.append(name)
    return " + ".join(ingredients)


def is_medical(description):
    d = description.lower()
    return not any(k in d for k in NON_MEDICAL_KEYWORDS)


def age_on(birthdate, today=TODAY):
    b = date.fromisoformat(birthdate)
    return today.year - b.year - ((today.month, today.day) < (b.month, b.day))


# ---------------------------------------------------------------------------
# Step 2: keep only CURRENT, MEDICAL items, one row per code
# ---------------------------------------------------------------------------
def current_conditions(conditions):
    # WHY drop_duplicates: the same condition is often recorded again at every
    # visit (e.g. hypertension at each check-up). Without de-duplication a health
    # card lists 'Essential hypertension' many times.
    c = conditions[conditions["STOP"].isna()].copy()          # still active
    c["name"] = c["DESCRIPTION"].map(clean_description)
    c = c[c["name"].map(is_medical)]                           # drop social items
    c = c.sort_values("START").drop_duplicates(["PATIENT", "CODE"])  # first diagnosis date
    return c


def current_medications(medications):
    m = medications[medications["STOP"].isna()].copy()
    m = m.sort_values("START").drop_duplicates(["PATIENT", "CODE"])
    return m


def current_allergies(allergies):
    a = allergies[allergies["STOP"].isna()].copy()
    a["name"] = a["DESCRIPTION"].map(clean_description)
    a = a[a["name"] != "Allergic disposition"]   # vague 'tends to have allergies' entry
    return a.drop_duplicates(["PATIENT", "CODE"])


# ---------------------------------------------------------------------------
# Step 3: build one structured record per living person
# ---------------------------------------------------------------------------
def build_persons(patients, conds, meds, alls):
    alive = patients[patients["DEATHDATE"].isna()]
    persons = []
    for _, p in alive.iterrows():
        pid = p["Id"]
        person = {
            "id": pid,
            "name": f"{clean_name(p['FIRST'])} {clean_name(p['LAST'])}",
            "age": age_on(p["BIRTHDATE"]),
            "sex": p["GENDER"],
            "conditions": [
                {"name": r["name"], "snomed": str(r["CODE"]), "since": r["START"]}
                for _, r in conds[conds["PATIENT"] == pid].iterrows()
            ],
            "medications": [
                {"name": short_med_name(r["DESCRIPTION"]),
                 "full_name": r["DESCRIPTION"], "rxnorm": str(r["CODE"]),
                 "reason": None if pd.isna(r["REASONDESCRIPTION"])
                 else clean_description(r["REASONDESCRIPTION"])}
                for _, r in meds[meds["PATIENT"] == pid].iterrows()
            ],
            "allergies": [
                {"name": r["name"], "code": str(r["CODE"]), "category": r["CATEGORY"],
                 "reaction": None if pd.isna(r["DESCRIPTION1"])
                 else clean_description(r["DESCRIPTION1"]),
                 "severity": None if pd.isna(r["SEVERITY1"]) else r["SEVERITY1"].lower()}
                for _, r in alls[alls["PATIENT"] == pid].iterrows()
            ],
        }
        persons.append(person)
    return persons


# ---------------------------------------------------------------------------
# Step 4: turn a structured record into a plain-text health card
# ---------------------------------------------------------------------------
def health_card(p):
    sex = {"F": "female", "M": "male"}.get(p["sex"], p["sex"])
    lines = [f"## {p['name']} ({p['age']}, {sex})"]

    lines.append("Conditions: " + (", ".join(c["name"] for c in p["conditions"]) or "none recorded"))
    med_names = list(dict.fromkeys(m["name"] for m in p["medications"]))  # unique, keep order
    lines.append("Medications: " + (", ".join(med_names) or "none recorded"))

    if p["allergies"]:
        parts = []
        for a in p["allergies"]:
            extra = ", ".join(x for x in [a["reaction"], a["severity"]] if x)
            parts.append(f"{a['name']} ({extra})" if extra else a["name"])
        lines.append("Allergies: " + "; ".join(parts))
    else:
        lines.append("Allergies: none recorded")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 5: pick the hiking group (adults 18-70 with something on their record)
# ---------------------------------------------------------------------------
def pick_group(persons, n=GROUP_SIZE, seed=RANDOM_SEED):
    df = pd.DataFrame(persons)
    has_history = df["conditions"].map(len) + df["medications"].map(len) + df["allergies"].map(len) > 0
    candidates = df[(df["age"].between(18, 70)) & has_history]
    chosen_ids = candidates.sample(n=n, random_state=seed)["id"].tolist()
    return [p for p in persons if p["id"] in chosen_ids]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    patients, conditions, medications, allergies = load_tables()

    conds = current_conditions(conditions)
    meds = current_medications(medications)
    alls = current_allergies(allergies)
    persons = build_persons(patients, conds, meds, alls)
    group = pick_group(persons)

    (OUT / "persons.json").write_text(json.dumps(persons, indent=2))
    (OUT / "group.json").write_text(json.dumps(group, indent=2))
    cards = "# Hiking group — health cards (synthetic data)\n\n" + "\n\n".join(health_card(p) for p in group)
    (OUT / "group_cards.md").write_text(cards + "\n")

    # Short report so you can see what happened at each step
    print(f"Living patients:            {len(persons)} (of {len(patients)})")
    print(f"Current medical conditions: {len(conds)} rows")
    print(f"Current medications:        {len(meds)} rows")
    print(f"Current allergies:          {len(alls)} rows")
    print(f"Hiking group:               {len(group)} people\n")
    print(cards)


if __name__ == "__main__":
    main()
