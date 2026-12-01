"""
Module 6 — GraphRAG: answer from connected facts in the knowledge graph
=======================================================================

Standard RAG (Module 5) retrieves passages whose TEXT is similar to the question.
GraphRAG retrieves FACTS by following the graph's connections.

The three steps:

  1. EXTRACT  the LLM turns the story into short warning signs
              "At camp Georgia ate fish soup ... lips swelling ... throat tight"
              -> ["lips swelling", "itchy rash", "throat feels tight"]
  2. RETRIEVE fixed Cypher queries (templates) collect:
              a) guideline rules: for each sign, the closest Sign nodes (vector
                 index) -> their triage Level and the IFRC quotes
              b) the person's health record (conditions, medications, allergies)
              c) kit-drug warnings that apply to THIS person, by following
                 Person -> record -> RuleTarget -> KitDrug
  3. GENERATE the LLM answers using only these facts, citing their ids

Same answer format as Module 5 (TRIAGE_SCHEMA), so Module 7 can compare
LLM alone vs RAG vs GraphRAG on exactly the same questions.

Run (Neo4j must be running: ./neo4j.sh start):
    conda activate hrp-kg
    python src/m6_graphrag.py
"""

import json

from m1_patient_history import health_card
from m2_llm import TRIAGE_SCHEMA, TRIAGE_SYSTEM_PROMPT, chat_json, embed
from m4_build_graph import connect

SIGNS_PER_QUERY = 3     # closest Sign nodes per extracted sign


# ===========================================================================
# Step 1 — EXTRACT warning signs from the story
# ===========================================================================
# WHY extract first instead of searching with the whole story: in Module 5 the
# long story ('at camp', 'fish soup', 'a hiker shared') pulled the search towards
# unrelated passages, and the anaphylaxis passages were not even in the top 10.
# Short sign descriptions are compared with short sign descriptions in the graph,
# which is where embeddings work well (see Module 4, query 2).
EXTRACT_SCHEMA = {
    "type": "object", "required": ["signs"],
    "properties": {"signs": {"type": "array", "items": {"type": "string"}}},
}
EXTRACT_PROMPT = """List the signs, symptoms and injuries of the ill or injured person in this situation.
Use short phrases in the words of the situation (do not diagnose, do not add signs that are not mentioned).

Situation: {situation}"""


def extract_signs(situation):
    return chat_json(EXTRACT_PROMPT.format(situation=situation), EXTRACT_SCHEMA)["signs"]


# ===========================================================================
# Step 2 — RETRIEVE with fixed Cypher templates
# ===========================================================================
# WHAT SOUNDS REASONABLE BUT DOESN'T WORK: "give the LLM the graph schema and let
# it write the Cypher query" (text-to-Cypher). We tried it with qwen2.5:7b on 4
# simple questions: 0 of 4 worked.
#   * 3 had syntax errors (e.g. a UNION with different column names)
#   * 1 invented a label that does not exist (:Group, -[:IN_GROUP]->) and quietly
#     returned 0 rows. That is the dangerous case: "no rows" looks like "no warnings".
#   * the queries matched exact text ({name:'head injury'}, {sign:'vomiting'}),
#     which never equals the stored text ('Head injury', 'they vomit more than once').
# Fixed templates are tested once, can't invent labels, and only READ the graph.
# The flexible part (understanding the story) stays with the LLM in step 1.

SIGN_QUERY = """
MATCH (s:Sign)
  SEARCH s IN (VECTOR INDEX sign_embedding FOR $vec LIMIT $k) SCORE AS score
MATCH (t:Topic)-[:HAS_SIGN]->(s)-[n:NEEDS]->(l:Level)
RETURN t.name AS topic, s.sign AS sign, l.name AS level, score,
       n.sign_quote AS sign_quote, n.level_quote AS level_quote
"""

PERSON_WARNINGS_QUERY = """
MATCH (p:Person {id: $pid})-[:HAS|TAKES|ALLERGIC_TO]->(rec)<-[:MATCHES]-(t:RuleTarget)<-[rule]-(d:KitDrug)
RETURN d.name AS drug, type(rule) AS rule, t.name AS label_term, rec.name AS record,
       rule.quote AS quote
ORDER BY drug, rule
"""


def retrieve_guideline_rules(session, signs):
    """For every extracted sign, the closest Sign nodes in the graph (with their level)."""
    found = {}
    for sign in signs:
        vec = embed(sign, kind="query")[0]
        for row in session.run(SIGN_QUERY, vec=vec, k=SIGNS_PER_QUERY):
            key = (row["topic"], row["sign"])
            # keep the best score if two extracted signs hit the same rule
            if key not in found or row["score"] > found[key]["score"]:
                found[key] = {**dict(row), "matched": sign}
    return sorted(found.values(), key=lambda r: -r["score"])


def retrieve_person_warnings(session, person_id):
    # WHY the graph is useful here: the label says 'high blood pressure', the record
    # says 'Essential hypertension'. The MATCHES links built in Module 4 connect them;
    # text similarity search over passages cannot make that hop.
    return [dict(r) for r in session.run(PERSON_WARNINGS_QUERY, pid=person_id)]


# ===========================================================================
# Step 3 — GENERATE from numbered facts
# ===========================================================================
RULE_WORDS = {"DO_NOT_USE_IF": "do NOT give {drug}",
              "ASK_DOCTOR_IF": "ask a doctor before giving {drug}",
              "STOP_USE_IF": "stop {drug} and ask a doctor if symptoms appear"}


def build_facts(rules, warnings, person_name=None):
    """Turn query results into short numbered facts the LLM can cite.

    WHY drug warnings come FIRST and in plain words: in the first version they were
    listed after ~9 guideline facts as 'ibuprofen ask doctor if -> applies because
    of: ...', and the answer recommended ibuprofen to Raymon anyway. Position and
    wording matter for a small model.
    """
    facts = []
    grouped = {}       # one line per (drug, rule): many record entries can trigger the same warning
    for w in warnings:
        grouped.setdefault((w["drug"], w["rule"]), []).append(w["record"])
    for (drug, rule), records in grouped.items():
        facts.append((f"D{len(facts) + 1}",
                      f"Drug warning for {person_name}: {RULE_WORDS[rule].format(drug=drug)} "
                      f"(drug label; because of: {', '.join(dict.fromkeys(records))})"))
    for r in rules:
        facts.append((f"G{len(facts) + 1}",
                      f"Guideline ({r['topic']}): sign '{r['sign']}' -> {r['level']}. "
                      f"Evidence: \"{r['level_quote'][:200]}\""))
    return facts


def answer_graphrag(session, situation, person=None):
    signs = extract_signs(situation)
    rules = retrieve_guideline_rules(session, signs)
    warnings = retrieve_person_warnings(session, person["id"]) if person else []
    facts = build_facts(rules, warnings, person["name"].split()[0] if person else None)

    prompt = ("Facts from the knowledge graph. A guideline fact only applies if the situation "
              "really shows that sign.\n")
    prompt += "\n".join(f"[{fid}] {text}" for fid, text in facts)
    if person:
        prompt += "\n\nHealth card of the injured/ill person:\n" + health_card(person)
    prompt += "\n\nSituation: " + situation

    # Same trick as in Module 5: only real fact ids can be cited.
    schema = json.loads(json.dumps(TRIAGE_SCHEMA))
    if facts:
        schema["properties"]["cited_sources"]["items"]["enum"] = [fid for fid, _ in facts]
    result = chat_json(prompt, schema, system=TRIAGE_SYSTEM_PROMPT)
    result["signs"] = signs
    result["facts"] = facts                        # for inspection / evaluation
    return result


# ===========================================================================
# Demo: LLM alone vs RAG vs GraphRAG on the same situations
# ===========================================================================
def main():
    from m5_rag import answer_llm_only, answer_rag, find_person, open_db

    cases = [
        ("Georgia", "At camp Georgia ate some fish soup that a hiker shared. Twenty minutes later "
                    "her lips are swelling, she has an itchy rash and says her throat feels tight."),
        ("Rhett", "Rhett slipped on a wet rock and hit his head. An hour later he has thrown up "
                  "twice and seems confused about where we are."),
        ("Raymon", "Raymon twisted his ankle on the trail. It is swollen and painful but he can "
                   "still walk on it slowly. We have ibuprofen, naproxen and acetaminophen."),
    ]
    qdrant = open_db()
    driver = connect()
    with driver.session() as session:
        for name, situation in cases:
            person = find_person(name)
            print("=" * 100)
            print(f"{person['name']}: {situation}")
            llm = answer_llm_only(situation, person)
            rag = answer_rag(qdrant, situation, person)
            graph = answer_graphrag(session, situation, person)

            print(f"\n  LLM alone : {llm['level']}")
            print(f"  RAG       : {rag['level']:15s} retrieved: {[r[0] for r in rag['retrieved']][:3]}")
            print(f"  GraphRAG  : {graph['level']:15s} signs extracted: {graph['signs']}")
            print("  GraphRAG facts:")
            for fid, text in graph["facts"]:
                mark = "*" if fid in graph["cited_sources"] else " "
                print(f"   {mark}[{fid}] {text[:120]}")
            print("  GraphRAG reasons:")
            for r in graph["reasons"]:
                print(f"     - {r}")
            for label, res in [("LLM alone", llm), ("RAG", rag), ("GraphRAG", graph)]:
                print(f"  medicine notes ({label}): {res['medicine_notes']}")
    driver.close()
    qdrant.close()


if __name__ == "__main__":
    main()
