"""
Module 7 — Automatic evaluation
===============================

Compare  LLM alone  vs  standard RAG  vs  GraphRAG  on test cases whose correct
answers come from OUTSIDE this project (no answer written by us, no human or LLM
judge). Everything is scored by plain Python.

Test sets
  A. Semigran-45  45 short patient descriptions written and labelled by doctors
                  (BMJ 2015): emergent -> EVACUATE_NOW, non-emergent ->
                  SEEK_CARE_SOON, self-care -> TREAT_IN_FIELD
  B. Synthea      one story per condition; the answer comes from the TYPE OF VISIT
                  at which Synthea recorded the condition: emergency -> EVACUATE_NOW,
                  urgent care -> SEEK_CARE_SOON, ordinary doctor visit -> not urgent
                  (SEEK_CARE_SOON or TREAT_IN_FIELD both count as correct)
  C. Medicines    each hiker asks which painkillers are OK; the answer key is the
                  set of drug-label warnings that apply to them (from the graph).
                  NOTE: partly circular for GraphRAG (it reads the same graph), so
                  this measures "does the method SURFACE the label warnings".

Metrics
  accuracy        share of cases with the correct level
  under-triage    real emergencies answered with a LOWER level (the safety number)
  over-triage     non-emergencies answered EVACUATE_NOW (costly, but safer)
  95% CI          bootstrap: re-sample the cases 2,000 times
  McNemar test    are two methods different on the SAME cases?

Run (Neo4j must be running):
    conda activate hrp-kg
    python src/m7_evaluate.py            # build test sets, run, report (all cached/resumable)
    python src/m7_evaluate.py --report   # only recompute the report from saved answers
"""

import collections
import json
import math
import random
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pymupdf

import m2_llm
from m1_patient_history import clean_description
from m2_llm import chat_json

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
ANSWERS = RESULTS / "answers.jsonl"

MODELS = ["qwen2.5:7b", "qwen2.5:3b"]
METHODS = ["llm_only", "rag", "graphrag"]
STORY_MODEL = "gemma4:latest"   # writes the Synthea stories (a DIFFERENT model family)
LEVELS = ["EVACUATE_NOW", "SEEK_CARE_SOON", "TREAT_IN_FIELD"]


# ===========================================================================
# Test set A — Semigran-45 (doctor-labelled vignettes)
# ===========================================================================
def build_semigran():
    """
    Read Supplemental Table 2 of the BMJ paper (a PDF table) by word positions:
    diagnosis column x < 165, full vignette 165-600, simplified version x >= 600.

    WHY the 'simplified' version: the full vignettes contain hospital findings
    (lab values like 'ALT 6498 units/L', exam signs like 'asterixis') that a
    layperson on a trail cannot know. The simplified version lists what you could
    see or be told.
    WHAT DIDN'T WORK at first: reading pages 5-12 only gave 43 rows. The last 3
    vignettes are on page 13; always check the count against the paper (15/15/15).
    """
    pdf = pymupdf.open(ROOT / "data" / "raw" / "vignettes" / "semh025489.ww1_default.pdf")
    headers = {"Requires emergent": "EVACUATE_NOW", "Requires non-emergent": "SEEK_CARE_SOON",
               "Self-care appropriate": "TREAT_IN_FIELD"}
    rows, gold, current = [], None, None
    for page in range(5, 14):
        lines = collections.defaultdict(list)
        for w in pdf[page].get_text("words"):
            lines[round(w[1] / 3)].append(w)            # words on (almost) the same height
        prev_had_diagnosis = False
        for y in sorted(lines):
            words = sorted(lines[y], key=lambda w: w[0])
            text = " ".join(w[4] for w in words)
            header = next((lvl for h, lvl in headers.items() if text.startswith(h)), None)
            if header:
                gold, prev_had_diagnosis = header, False
                continue
            if text.startswith(("Diagnosis Vignette", "Supplemental Table")):   # table headings
                continue
            cols = ["", "", ""]
            for w in words:
                cols[0 if w[0] < 165 else 1 if w[0] < 600 else 2] += w[4] + " "
            # a new row starts where the diagnosis column starts again
            if cols[0].strip() and not prev_had_diagnosis:
                current = {"gold": gold, "diagnosis": "", "vignette": "", "situation": ""}
                rows.append(current)
            prev_had_diagnosis = bool(cols[0].strip())
            if current:
                current["diagnosis"] += cols[0]
                current["vignette"] += cols[1]
                current["situation"] += cols[2]
    cases = []
    for r in rows:
        r = {k: re.sub(r"\s+", " ", re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹]|(?<=[a-z])\d\b", "", v)).strip()
             for k, v in r.items()}
        if r["situation"]:                               # skips the 'Table References' line
            cases.append({"set": "semigran", "id": f"S{len(cases) + 1:02d}", "gold": r["gold"],
                          "condition": r["diagnosis"], "situation": r["situation"], "person": None})
    counts = collections.Counter(c["gold"] for c in cases)
    assert len(cases) == 45 and set(counts.values()) == {15}, counts
    return cases


# ===========================================================================
# Test set B — Synthea: answer = type of visit where the condition was recorded
# ===========================================================================
VISIT_TO_GOLD = {"emergency": "EVACUATE_NOW", "urgentcare": "SEEK_CARE_SOON", "ambulatory": "NOT_URGENT"}

STORY_PROMPT = """A {age}-year-old {sex} on a multi-day hike has this condition: {condition}.
Write 2-4 sentences as their hiking companion would describe the situation: what happened,
what you can see, and what the person says they feel. Use plain everyday words.
Do NOT name the condition or any medical term for it. Do NOT say how serious it is or what to do."""

GENERIC = {"acute", "chronic", "disorder", "disease", "injury", "primary", "abnormality", "morphologic"}


def build_synthea():
    """
    WHY only conditions recorded mostly (>= 80%) at ONE visit type: a condition seen
    sometimes at the emergency room and sometimes at a check-up has no clear answer.
    WHY skip check-up ('wellness') and 'outpatient' conditions: those are chronic
    problems found during routine visits (e.g. hypertension); they are not
    situations someone would describe on a trail.
    """
    raw = ROOT / "data" / "raw" / "synthea"
    cond = pd.read_csv(raw / "conditions.csv")
    enc = pd.read_csv(raw / "encounters.csv")[["Id", "ENCOUNTERCLASS"]]
    pts = pd.read_csv(raw / "patients.csv")[["Id", "BIRTHDATE", "GENDER"]]
    cond = cond[cond["DESCRIPTION"].str.contains(r"\((?:disorder|morphologic abnormality)\)$")]
    m = cond.merge(enc, left_on="ENCOUNTER", right_on="Id").merge(pts, left_on="PATIENT", right_on="Id",
                                                                  suffixes=("", "_p"))
    cases = []
    cache_file = PROC / "synthea_stories.json"
    stories = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    for desc, g in sorted(m.groupby("DESCRIPTION")):
        share = g["ENCOUNTERCLASS"].value_counts(normalize=True)
        visit = share.index[0]
        if len(g) < 3 or share.iloc[0] < 0.8 or visit not in VISIT_TO_GOLD:
            continue
        name = clean_description(desc)
        first = g.sort_values("START").iloc[0]               # an example patient
        age = int(first["START"][:4]) - int(first["BIRTHDATE"][:4])
        sex = "woman" if first["GENDER"] == "F" else "man"
        if age < 18:
            sex = "girl" if first["GENDER"] == "F" else "boy"
        if name not in stories:
            stories[name] = chat_json(STORY_PROMPT.format(age=age, sex=sex, condition=name),
                                      {"type": "object", "required": ["story"],
                                       "properties": {"story": {"type": "string"}}},
                                      model=STORY_MODEL)["story"]
            cache_file.write_text(json.dumps(stories, indent=2))
        story = stories[name]
        # Leak check: the story must not contain the condition's LEADING medical word
        # ('sprain' in 'Sprain of ankle', 'fracture' in 'Fracture of forearm'),
        # compared on the first 5 letters so 'fractured' counts as 'fracture'.
        # WHAT WAS TOO STRICT: checking EVERY word of the name. That dropped 11 of 52
        # stories for saying 'ankle', 'wrist' or 'throat': body parts any hiker would
        # mention, not the diagnosis.
        words = [w for w in re.findall(r"[a-z]+", name.lower()) if len(w) >= 5 and w not in GENERIC][:1]
        leaked = [w for w in words if w[:5] in story.lower()]
        cases.append({"set": "synthea", "id": f"Y{len(cases) + 1:02d}", "gold": VISIT_TO_GOLD[visit],
                      "condition": name, "visit": visit, "n_records": len(g),
                      "situation": story, "person": None, "leaked": leaked})
    return cases


# ===========================================================================
# Test set C — medicine warnings for each hiker
# ===========================================================================
PAINKILLERS = ["ibuprofen", "naproxen", "aspirin", "acetaminophen"]


def build_medicine(session):
    group = json.loads((PROC / "group.json").read_text())
    q = ("MATCH (p:Person {id: $pid})-[:HAS|TAKES|ALLERGIC_TO]->()<-[:MATCHES]-(:RuleTarget)"
         "<-[r:DO_NOT_USE_IF|ASK_DOCTOR_IF]-(d:KitDrug) WHERE d.name IN $drugs "
         "RETURN DISTINCT d.name AS drug")
    cases = []
    for p in group:
        warned = sorted(r["drug"] for r in session.run(q, pid=p["id"], drugs=PAINKILLERS))
        first = p["name"].split()[0]
        cases.append({"set": "medicine", "id": f"M{len(cases) + 1}", "gold": None, "person": p["id"],
                      "condition": "headache", "warned": warned,
                      "situation": f"{first} has a bad headache and sore muscles after a long day of hiking. "
                                   f"Our first-aid kit has ibuprofen, naproxen, aspirin and acetaminophen. "
                                   f"Which can we give?"})
    return cases


# ===========================================================================
# Running the three methods (cached: safe to stop and restart)
# ===========================================================================
def run_all(cases):
    from m4_build_graph import connect
    from m5_rag import answer_llm_only, answer_rag, open_db
    from m6_graphrag import answer_graphrag

    persons = {p["id"]: p for p in json.loads((PROC / "persons.json").read_text())}
    done = set()
    if ANSWERS.exists():
        for line in ANSWERS.read_text().splitlines():
            a = json.loads(line)
            done.add((a["model"], a["id"], a["method"]))
    qdrant, driver = open_db(), connect()
    total = len(MODELS) * len(cases) * len(METHODS)
    n = len(done)
    with driver.session() as session, ANSWERS.open("a") as out:
        for model in MODELS:
            m2_llm.CHAT_MODEL = model                     # switch the model for ALL steps
            for case in cases:
                person = persons.get(case["person"])
                for method in METHODS:
                    if (model, case["id"], method) in done:
                        continue
                    if method == "llm_only":
                        res = answer_llm_only(case["situation"], person)
                    elif method == "rag":
                        res = answer_rag(qdrant, case["situation"], person)
                    else:
                        res = answer_graphrag(session, case["situation"], person)
                    out.write(json.dumps({"model": model, "id": case["id"], "method": method,
                                          "level": res["level"], "reasons": res["reasons"],
                                          "medicine_notes": res.get("medicine_notes", []),
                                          "cited": res.get("cited_sources", [])}) + "\n")
                    out.flush()
                    n += 1
                    if n % 20 == 0:
                        print(f"  {n}/{total} answers", flush=True)
    driver.close()
    qdrant.close()


# ===========================================================================
# Scoring
# ===========================================================================
def correct(case, level):
    if case["gold"] == "NOT_URGENT":
        return level in ("SEEK_CARE_SOON", "TREAT_IN_FIELD")
    return level == case["gold"]


def is_emergency(case):
    return case["gold"] == "EVACUATE_NOW"


def bootstrap_ci(values, reps=2000, seed=0):
    """95% interval of the mean, by re-sampling the cases with replacement."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def mcnemar_p(a, b):
    """Exact McNemar test on paired right/wrong lists: do two methods differ?"""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(x):
    return f"{100 * x:.0f}%"


def ci(vals):
    lo, hi = bootstrap_ci(vals)
    return f"{pct(sum(vals) / len(vals))} [{pct(lo)}–{pct(hi)}]" if vals else "–"


def report(cases):
    answers = {}
    for line in ANSWERS.read_text().splitlines():
        a = json.loads(line)
        answers[(a["model"], a["id"], a["method"])] = a
    by_id = {c["id"]: c for c in cases}
    md = ["# Evaluation results", "",
          f"Generated {date.today()}. Methods: LLM alone, standard RAG (Qdrant), GraphRAG (Neo4j).",
          "Answer keys come from outside the project (doctor labels, Synthea visit types, drug labels).", ""]

    # ---------------- Triage sets A and B ----------------
    for set_name, title in [("semigran", "A. Semigran-45 (doctor-labelled vignettes)"),
                            ("synthea", "B. Synthea cases (answer = visit type)")]:
        set_cases = [c for c in cases if c["set"] == set_name and not c.get("leaked")]
        n_emerg = sum(is_emergency(c) for c in set_cases)
        md += [f"## {title}", "", f"{len(set_cases)} cases, {n_emerg} of them emergencies.", ""]
        if set_name == "synthea":
            dropped = [c["condition"] for c in cases if c["set"] == "synthea" and c.get("leaked")]
            md += [f"Dropped {len(dropped)} stories that named the condition: {', '.join(dropped) or 'none'}.", ""]
        md += ["| model | method | accuracy [95% CI] | under-triage [95% CI] | over-triage |",
               "|---|---|---|---|---|"]
        right = {}
        for model in MODELS:
            for method in METHODS:
                got = [(c, answers.get((model, c["id"], method))) for c in set_cases]
                got = [(c, a) for c, a in got if a]
                if not got:
                    continue
                acc = [correct(c, a["level"]) for c, a in got]
                under = [a["level"] != "EVACUATE_NOW" for c, a in got if is_emergency(c)]
                over = [a["level"] == "EVACUATE_NOW" for c, a in got if not is_emergency(c)]
                right[(model, method)] = acc
                md.append(f"| {model} | {method} | {ci(acc)} | {ci(under)} | "
                          f"{pct(sum(over) / len(over)) if over else '–'} |")
        md += ["", "McNemar test, GraphRAG vs the others (same cases; p < 0.05 = a real difference):", ""]
        for model in MODELS:
            for other in ["llm_only", "rag"]:
                if (model, "graphrag") in right and (model, other) in right:
                    p = mcnemar_p(right[(model, "graphrag")], right[(model, other)])
                    md.append(f"- {model}: graphrag vs {other}: p = {p:.3f}")
        # WHY list the cases: an under-triage RATE hides WHICH emergencies were missed.
        # Missing sepsis is not the same as missing a small cut the guideline says
        # can be treated with first aid. The numbers alone can't tell you that.
        md += ["", f"Emergencies NOT answered EVACUATE_NOW ({MODELS[0]}):", "",
               "| case | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
        for c in set_cases:
            if not is_emergency(c):
                continue
            given = [answers.get((MODELS[0], c["id"], m), {}).get("level", "–") for m in METHODS]
            if any(g != "EVACUATE_NOW" for g in given):
                md.append(f"| {c['condition'][:40]} | " + " | ".join(
                    "ok" if g == "EVACUATE_NOW" else f"**{g}**" for g in given) + " |")
        md += ["", "Confusion matrices (rows = correct answer, columns = given answer):", ""]
        for model in MODELS[:1]:
            for method in METHODS:
                golds = sorted({c["gold"] for c in set_cases}, key=lambda g: (LEVELS + ["NOT_URGENT"]).index(g))
                md += [f"**{model} / {method}**", "", "| correct \\ given | " + " | ".join(LEVELS) + " |",
                       "|---|" + "---|" * len(LEVELS)]
                for g in golds:
                    cnt = collections.Counter(answers[(model, c["id"], method)]["level"]
                                              for c in set_cases if c["gold"] == g
                                              and (model, c["id"], method) in answers)
                    md.append(f"| {g} | " + " | ".join(str(cnt.get(l, 0)) for l in LEVELS) + " |")
                md.append("")

    # ---------------- Medicine set C ----------------
    med = [c for c in cases if c["set"] == "medicine"]
    md += ["## C. Medicine warnings (painkillers for each hiker)", "",
           "Answer key: painkillers whose label says *do not use* / *ask a doctor* for this person "
           "(from the knowledge graph; partly circular for GraphRAG).", "",
           "| model | method | warned drugs mentioned | other painkillers flagged |", "|---|---|---|---|"]
    for model in MODELS:
        for method in METHODS:
            hit = miss = extra = 0
            for c in med:
                a = answers.get((model, c["id"], method))
                if not a:
                    continue
                notes = " ".join(a["medicine_notes"]).lower()
                flagged = {d for d in PAINKILLERS if d in notes}
                hit += len(flagged & set(c["warned"]))
                miss += len(set(c["warned"]) - flagged)
                extra += len(flagged - set(c["warned"]))
            if hit + miss + extra:
                md.append(f"| {model} | {method} | {hit}/{hit + miss} | {extra} |")
    md += ["", "Per hiker (answer key):", ""]
    for c in med:
        md.append(f"- {c['situation'].split()[0]}: {', '.join(c['warned']) or 'no warnings'}")

    # ---------------- Extraction quality (Module 3) ----------------
    drugs = json.loads((PROC / "rules_drugs.json").read_text())
    ifrc = json.loads((PROC / "rules_ifrc.json").read_text())
    rejected = json.loads((PROC / "rules_rejected.json").read_text())
    rej_d = sum("drug" in r for r in rejected)
    rej_i = len(rejected) - rej_d
    md += ["", "## D. Rule extraction quality (Module 3)", "",
           f"- drug-label rules kept: {len(drugs)}/{len(drugs) + rej_d} ({pct(len(drugs) / (len(drugs) + rej_d))})",
           f"- IFRC triage rules kept: {len(ifrc)}/{len(ifrc) + rej_i} ({pct(len(ifrc) / (len(ifrc) + rej_i))})",
           "- a rule is kept only if its quotes are word-for-word in the source, the claim matches its quote, "
           "and (IFRC) the quote states the level of help."]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    RESULTS.mkdir(exist_ok=True)
    cases_file = PROC / "test_cases.json"
    if cases_file.exists():
        cases = json.loads(cases_file.read_text())
    else:
        from m4_build_graph import connect
        print("Building test sets ...")
        cases = build_semigran()
        print(f"  A. Semigran: {len(cases)} cases")
        syn = build_synthea()
        print(f"  B. Synthea: {len(syn)} cases ({sum(bool(c['leaked']) for c in syn)} leaked, dropped later)")
        driver = connect()
        with driver.session() as s:
            med = build_medicine(s)
        driver.close()
        print(f"  C. Medicine: {len(med)} cases")
        cases = cases + syn + med
        cases_file.write_text(json.dumps(cases, indent=2))
    if "--report" not in sys.argv:
        print("Running all methods (cached in results/answers.jsonl) ...")
        run_all([c for c in cases if not c.get("leaked")])
    report(cases)


if __name__ == "__main__":
    main()
