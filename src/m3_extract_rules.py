"""
Module 3 — Rule extraction: the LLM turns written text into structured facts
============================================================================

We write NO medical rules ourselves. Instead, the LLM reads official text and
copies out rules in a fixed format, each with a word-for-word QUOTE. A plain
string check then throws away any rule whose quote is not really in the source.

  A) Drug rules from openFDA drug labels (first-aid kit drugs)
       label section "Do not use..."            -> DO_NOT_USE_IF
       label section "Ask a doctor before use..." -> ASK_DOCTOR_IF
       label section "Stop use and ask a doctor..." -> STOP_USE_IF
       (prescription label) "Contraindications" -> DO_NOT_USE_IF
     The RELATION comes from the section name (no AI). The LLM only splits the
     section into single items, e.g. "kidney disease", "taking a blood thinner".

  B) Triage rules from the IFRC first-aid guidelines (one topic at a time)
       {warning_sign, sign_quote, level, level_quote}
       e.g. Head injury: "vomits more than once" -> EVACUATE_NOW
            ("Emergency medical care should be accessed immediately ... if the person ...")

  C) Automatic quality checks (no human, no AI):
       1. every quote is word-for-word in the source text
       2. the extracted claim (target / warning sign) matches its quote
       3. IFRC only: the level quote really states that level of help
     Rules failing any check are dropped (saved in rules_rejected.json).

HOW WE GOT HERE (each step sounded reasonable; the checks showed it wasn't enough)
  1. One quote per rule, checked word-for-word        -> only 60% of IFRC rules passed.
     Most "failures" were faithful: the LLM joined a list's lead-in sentence with
     one item ('Access EMS if the person: ... vomits'). -> check the quote in pieces.
  2. The quote check passed, but some rules were nonsense: the examples we wrote in
     the prompt ('mild headache after a bump') reappeared under 'Anaphylaxis', and
     actions ('Do not rub the skin') were listed as warning signs.
     -> no concrete examples in prompts; check that the claim matches its quote.
  3. Levels were GUESSED for plain symptom lists, sometimes backwards (snakebite:
     'pain' -> EVACUATE_NOW, 'seizures' -> SEEK_CARE_SOON).
     -> require the quote to state the level ('EMS', 'emergency', ...).
     Asking for ONE quote containing both lead-in and item -> only 24% passed:
     a 7B model rarely manages that.
  4. Two short quotes (sign_quote + level_quote), each checked separately -> 70%.
LESSON: a quote check proves the text EXISTS in the source; it does not prove the
extracted rule is what the source MEANS. Every extra check closes one gap.

Run:
    conda activate hrp-kg
    python src/m3_extract_rules.py           # resumes where it stopped (results are cached)
    python src/m3_extract_rules.py --redo    # start again

Outputs (data/processed/):
    rules_drugs.json, rules_ifrc.json   kept rules
    rules_rejected.json                 rules that failed the quote check
Raw labels are cached in data/raw/openfda/ so the run is reproducible offline.
"""

import json
import re
import sys
import time
from pathlib import Path

import requests

from m2_llm import chat_json
from m5_rag import load_ifrc_topics

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data" / "raw" / "openfda"
OUT = ROOT / "data" / "processed"

# The first-aid kit. (otc = over-the-counter label with "Drug Facts" sections)
KIT = {
    "ibuprofen": "otc", "naproxen": "otc", "aspirin": "otc", "acetaminophen": "otc",
    "diphenhydramine": "otc", "loperamide": "otc", "amoxicillin": "rx",
}
# WHY the relation comes from the label SECTION and not from the LLM: the FDA
# already sorted the warnings into sections ('Do not use', 'Ask a doctor ...').
# Asking the LLM to classify them again could only add mistakes.
OTC_SECTIONS = {"do_not_use": "DO_NOT_USE_IF", "ask_doctor": "ASK_DOCTOR_IF",
                "ask_doctor_or_pharmacist": "ASK_DOCTOR_IF", "stop_use": "STOP_USE_IF"}
RX_SECTIONS = {"contraindications": "DO_NOT_USE_IF"}


# ===========================================================================
# C) The quality check, used by A and B
# ===========================================================================
def normalise(text):
    """Lower-case, unify quotes/dashes, drop bullets and invisible characters, squeeze spaces."""
    # zero-width characters: invisible, but the amoxicillin label contains
    # 'cepha‌l‌o...sporins' so a visually identical quote would not match.
    text = re.sub(r"[​-‍﻿]", "", text)
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[–—-]", "-", text)
    text = re.sub(r"[•>•]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_is_in_source(quote, source):
    """
    True if the quote is copied from the source.
    Guidelines often look like  'Access EMS if the person: • vomits • has a seizure'
    and the LLM quotes 'Access EMS if the person: vomits'. So we cut the quote at
    ':' / bullets / line breaks and require EVERY piece to be in the source, in order.
    """
    src = normalise(source)
    pieces = [normalise(p) for p in re.split(r"[:\n•>]", quote)]
    pieces = [p for p in pieces if len(p) > 2]
    pos = 0
    for p in pieces:
        found = src.find(p, pos)
        if found < 0:
            return False
        pos = found + len(p)
    return bool(pieces)


STOPWORDS = set("the and for with that this from have has had any are was were you your their they "
                "them than then into over under after before more most such other person".split())


def content_words(text):
    return [w for w in re.findall(r"[a-z]+", normalise(text)) if len(w) > 2 and w not in STOPWORDS]


def claim_matches_quote(claim, quote, min_share=0.5):
    """
    Second check: the extracted claim (warning sign / target) must actually be
    about its quote. At least half of the claim's content words must appear in
    the quote (the first 5 letters are enough, so 'seizures' matches 'seizure').
    This catches the LLM pairing a real quote with an unrelated claim.
    """
    words = content_words(claim)
    if not words:
        return False
    q = normalise(quote)
    return sum(w[:5] in q for w in words) / len(words) >= min_share


def passes_checks(claim, quote, source):
    return quote_is_in_source(quote, source) and claim_matches_quote(claim, quote)


# Words that show the quote really STATES the level of help (third check, IFRC only).
# This only checks that the evidence is present; it adds no medical knowledge.
LEVEL_WORDS = {
    "EVACUATE_NOW": ["ems", "emergency", "immediately", "urgent", "call for help"],
    "SEEK_CARE_SOON": ["medical", "doctor", "healthcare", "health care", "professional", "hospital"],
    "TREAT_IN_FIELD": ["rest", "observ", "monitor", "may carry on", "self-care", "not need"],
}


def level_stated_in_quote(level, quote):
    q = normalise(quote)
    return any(re.search(r"\b" + re.escape(w), q) for w in LEVEL_WORDS[level])


# ===========================================================================
# A) Drug rules from openFDA labels
# ===========================================================================
def fetch_label(drug, kind):
    """Download one representative single-ingredient label (cached on disk).

    WHY single-ingredient: searching 'acetaminophen' also returns cold medicines
    with 3 ingredients, whose warnings are about the OTHER ingredients.
    WHY 'startswith' and not '==': the official names include the salt, e.g.
    'NAPROXEN SODIUM', 'LOPERAMIDE HYDROCHLORIDE' (exact match found 0 labels).
    WHY cache: the API can return labels in a different order later; caching the
    one we used keeps the whole pipeline reproducible and offline afterwards.
    """
    path = LABEL_DIR / f"{drug}.json"
    if path.exists():
        return json.loads(path.read_text())
    if kind == "otc":
        query = (f'openfda.generic_name:"{drug}" AND openfda.product_type:"HUMAN OTC DRUG" '
                 f'AND openfda.route:"ORAL" AND _exists_:ask_doctor')
    else:
        query = f'openfda.generic_name:"{drug}" AND _exists_:contraindications'
    r = requests.get("https://api.fda.gov/drug/label.json",
                     params={"search": query, "limit": 50}, timeout=30)
    r.raise_for_status()
    for label in r.json()["results"]:
        names = label["openfda"].get("generic_name", [])
        # single ingredient only, e.g. 'NAPROXEN SODIUM' yes, 'ACETAMINOPHEN AND ...' no
        if len(names) == 1 and names[0].startswith(drug.upper()) and not re.search(r" AND |,", names[0]):
            LABEL_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(label, indent=2))
            return label
    raise RuntimeError(f"no suitable label for {drug}")


DRUG_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "target": {"type": "string"},
            "target_type": {"type": "string", "enum": ["condition", "medication", "allergy", "symptom", "other"]},
            "quote": {"type": "string"},
        },
        "required": ["target", "target_type", "quote"]}}},
    "required": ["items"],
}

DRUG_PROMPT = """Below is one section of an official drug label.
Split it into single items: each condition, medication, allergy or symptom it mentions.
For each item give:
- target: a short plain name, using words from the section
- target_type: condition, medication, allergy, symptom or other
- quote: the exact words from the section that mention it (copy them exactly, do not rephrase)
Only use information in the section.

Section:
\"\"\"{text}\"\"\""""


def extract_drug_rules():
    kept, rejected, seen = [], [], set()
    for drug, kind in KIT.items():
        label = fetch_label(drug, kind)
        sections = OTC_SECTIONS if kind == "otc" else RX_SECTIONS
        label_id = label.get("set_id", "")
        for field, relation in sections.items():
            for text in label.get(field, []):
                items = chat_json(DRUG_PROMPT.format(text=text), DRUG_SCHEMA)["items"]
                for it in items:
                    rule = {"drug": drug, "relation": relation, "target": it["target"].strip().lower(),
                            "target_type": it["target_type"], "quote": it["quote"],
                            "source": f"openFDA label {label_id} ({field})"}
                    if (drug, relation, rule["target"]) in seen:      # skip duplicates
                        continue
                    seen.add((drug, relation, rule["target"]))
                    (kept if passes_checks(it["target"], it["quote"], text) else rejected).append(rule)
        print(f"  {drug:16s} rules so far: {len(kept)} kept, {len(rejected)} rejected")
    return kept, rejected


# ===========================================================================
# B) Triage rules from the IFRC guidelines
# ===========================================================================
IFRC_SCHEMA = {
    "type": "object",
    "properties": {"rules": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "warning_sign": {"type": "string"},
            "sign_quote": {"type": "string"},
            "level": {"type": "string", "enum": ["EVACUATE_NOW", "SEEK_CARE_SOON", "TREAT_IN_FIELD"]},
            "level_quote": {"type": "string"},
        },
        "required": ["warning_sign", "sign_quote", "level", "level_quote"]}}},
    "required": ["rules"],
}

IFRC_PROMPT = """Below is the first-aid guideline for the topic "{topic}".
List every sign, symptom or situation of the injured or ill person for which this text says what
level of help is needed. Do NOT list first-aid actions or instructions (such as "do not ..." or "apply ...").
For each give:
- warning_sign: short plain description of the sign, using words from the text
- sign_quote: the exact words from the text that describe the sign (copy exactly, do not rephrase)
- level, as stated by the text:
    EVACUATE_NOW   = the text says to access emergency medical services / emergency care / call for help immediately
    SEEK_CARE_SOON = the text says to see a doctor / seek medical advice, but not as an emergency
    TREAT_IN_FIELD = the text says first aid, rest or observation is enough
- level_quote: the exact words from the text that say what help is needed for this sign
  (copy exactly, do not rephrase)
If the text gives no such statements, return an empty list.

Text:
\"\"\"{text}\"\"\""""


def extract_ifrc_rules(cache_file):
    done = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    topics = load_ifrc_topics()
    text_of = {t["topic"]: t["text"] for t in topics}
    for i, t in enumerate(topics, 1):
        if t["topic"] in done:
            continue
        start = time.time()
        rules = chat_json(IFRC_PROMPT.format(topic=t["topic"], text=t["text"]), IFRC_SCHEMA)["rules"]
        done[t["topic"]] = [{"topic": t["topic"], "category": t["category"], "page": t["page"],
                             "warning_sign": r["warning_sign"].strip(), "level": r["level"],
                             "sign_quote": r["sign_quote"], "level_quote": r["level_quote"],
                             # one readable quote for display / citations
                             "quote": f'{r["level_quote"].strip()} ... {r["sign_quote"].strip()}',
                             "source": "IFRC First Aid Guidelines 2020"}
                            for r in rules]
        cache_file.write_text(json.dumps(done, indent=2))      # save after every topic
        print(f"  [{i:2d}/{len(topics)}] {t['topic'][:45]:45s} {len(rules)} rules  ({time.time() - start:.0f}s)")

    # Quality check + remove duplicates (same topic, sign and level)
    kept, rejected, seen = [], [], set()
    for rules in done.values():
        for r in rules:
            key = (r["topic"], r["warning_sign"].lower(), r["level"])
            if key in seen:
                continue
            seen.add(key)
            text = text_of[r["topic"]]
            ok = (passes_checks(r["warning_sign"], r["sign_quote"], text)    # sign is real
                  and quote_is_in_source(r["level_quote"], text)               # level quote is real
                  and level_stated_in_quote(r["level"], r["level_quote"]))     # and states the level
            (kept if ok else rejected).append(r)
    return kept, rejected


# ===========================================================================
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "rules_ifrc_raw.json"
    if "--redo" in sys.argv:
        cache.unlink(missing_ok=True)

    print("A) Drug rules from openFDA labels")
    drug_kept, drug_rej = extract_drug_rules()
    (OUT / "rules_drugs.json").write_text(json.dumps(drug_kept, indent=2))

    print("\nB) Triage rules from IFRC guidelines (one LLM call per topic; resumable)")
    ifrc_kept, ifrc_rej = extract_ifrc_rules(cache)
    (OUT / "rules_ifrc.json").write_text(json.dumps(ifrc_kept, indent=2))
    (OUT / "rules_rejected.json").write_text(json.dumps(drug_rej + ifrc_rej, indent=2))

    print("\nC) Quality checks: quote is word-for-word in the source AND the claim matches its quote")
    for name, k, r in [("drug rules", drug_kept, drug_rej), ("IFRC rules", ifrc_kept, ifrc_rej)]:
        total = len(k) + len(r)
        print(f"  {name}: {len(k)}/{total} kept ({100 * len(k) / max(total, 1):.0f}%)")
    levels = {}
    for r in ifrc_kept:
        levels[r["level"]] = levels.get(r["level"], 0) + 1
    print("  IFRC rules by level:", levels)

    print("\nExamples:")
    for r in [x for x in drug_kept if x["drug"] == "ibuprofen"][:4]:
        print(f"  ibuprofen -{r['relation']}-> {r['target']:25s} \"{r['quote'][:60]}\"")
    for r in [x for x in ifrc_kept if x["topic"] == "Head injury"][:4]:
        print(f"  Head injury: {r['warning_sign'][:35]:35s} -> {r['level']}")


if __name__ == "__main__":
    main()
