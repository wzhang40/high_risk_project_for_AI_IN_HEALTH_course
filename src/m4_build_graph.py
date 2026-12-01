"""
Module 4 — Knowledge graph in Neo4j
===================================

A knowledge graph stores facts as NODES (things) connected by RELATIONSHIPS
(how they are related). Instead of searching for similar text (Module 5), we
can follow connections, e.g.:

    (Raymon)-[:HAS]->(Essential hypertension)<-[:MATCHES]-(high blood pressure)
            <-[:ASK_DOCTOR_IF]-(ibuprofen)

  "Raymon has hypertension, and the ibuprofen label says: ask a doctor first
   if you have high blood pressure."

Graph model (labels in CAPS are relationship types):

  (Person)-[:HAS]->(Condition)          from Synthea (Module 1)
  (Person)-[:TAKES]->(Medication)
  (Person)-[:ALLERGIC_TO]->(Allergen)

  (KitDrug)-[:DO_NOT_USE_IF | ASK_DOCTOR_IF | STOP_USE_IF {quote}]->(RuleTarget)
                                        from drug labels (Module 3); one RuleTarget per rule
  (RuleTarget)-[:MATCHES]->(Condition | Medication | Allergen)
                                        the LINK between label words and record words

  (Topic)-[:HAS_SIGN]->(Sign)-[:NEEDS {sign_quote, level_quote}]->(Level)
                                        from IFRC guidelines (Module 3)
  Sign nodes also store an embedding + a Neo4j VECTOR INDEX, so Module 6 can
  find the warning signs that match a described situation.

Cypher basics used here (Neo4j's query language):
  MERGE (n:Label {key: $value})   create the node if it does not exist yet
  MATCH (a)-[:REL]->(b)           find a pattern
  SET n.prop = $value             set a property
  $value                          a parameter passed from Python (never paste
                                  values into the query string yourself)

Run (Neo4j must be running: ./neo4j.sh start):
    conda activate hrp-kg
    python src/m4_build_graph.py
Then explore in the browser: http://127.0.0.1:7474  (user neo4j, password in .env)
"""

import json
from pathlib import Path

from neo4j import GraphDatabase

from m2_llm import chat_json, cosine_similarity, embed

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
LINKS_FILE = PROC / "rule_links.json"


def connect():
    """Read the connection settings from .env and open a driver."""
    cfg = dict(line.strip().split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line)
    driver = GraphDatabase.driver(cfg["NEO4J_URI"], auth=(cfg["NEO4J_USER"], cfg["NEO4J_PASSWORD"]))
    driver.verify_connectivity()
    return driver


# ===========================================================================
# Step 1 — People and their health records
# ===========================================================================
def load_people(session, persons, group_ids):
    # WHY all 100 people and not only the 6 hikers: it costs nothing, makes the
    # graph more realistic, and lets us later ask "who else has this condition?".
    # WHY MERGE on Condition name: two people with hypertension point to ONE
    # 'Essential hypertension' node; that sharing is what makes it a graph.
    for p in persons:
        session.run("MERGE (x:Person {id: $id}) SET x.name = $name, x.age = $age, "
                    "x.sex = $sex, x.in_group = $g",
                    id=p["id"], name=p["name"], age=p["age"], sex=p["sex"], g=p["id"] in group_ids)
        for c in p["conditions"]:
            session.run("MATCH (x:Person {id: $id}) MERGE (c:Condition {name: $name}) "
                        "SET c.snomed = $code MERGE (x)-[r:HAS]->(c) SET r.since = $since",
                        id=p["id"], name=c["name"], code=c["snomed"], since=c["since"])
        for m in p["medications"]:
            session.run("MATCH (x:Person {id: $id}) MERGE (m:Medication {name: $name}) "
                        "MERGE (x)-[:TAKES]->(m)", id=p["id"], name=m["name"])
        for a in p["allergies"]:
            session.run("MATCH (x:Person {id: $id}) MERGE (a:Allergen {name: $name}) "
                        "SET a.category = $cat MERGE (x)-[r:ALLERGIC_TO]->(a) "
                        "SET r.reaction = $reaction, r.severity = $sev",
                        id=p["id"], name=a["name"], cat=a["category"],
                        reaction=a["reaction"], sev=a["severity"])


# ===========================================================================
# Step 2 — Drug rules from the labels
# ===========================================================================
RELATIONS = {"DO_NOT_USE_IF", "ASK_DOCTOR_IF", "STOP_USE_IF"}


def rule_target_id(rule):
    """One RuleTarget node PER RULE, e.g. 'ibuprofen|DO_NOT_USE_IF|pain reliever/fever reducer'.

    WHAT SOUNDS REASONABLE BUT DOESN'T WORK: one shared node per term (MERGE on the
    name), which looks like the "graph way" of avoiding duplicates. But the same
    words mean different things in different sentences: on the ibuprofen label
    'pain reliever/fever reducer' is part of "had an ALLERGIC REACTION to any other
    pain reliever/fever reducer", elsewhere it is about TAKING other pain relievers.
    A shared node can only have one set of MATCHES links, so one meaning overwrote
    the other and Luke (who TAKES ibuprofen) was flagged 'do not use ibuprofen'.
    Shared nodes are right for things with one meaning (a person, a condition);
    a phrase taken out of a sentence is not such a thing.
    """
    return f"{rule['drug']}|{rule['relation']}|{rule['target']}"


def load_drug_rules(session, rules):
    for r in rules:
        # Cypher cannot take a relationship TYPE as a $parameter, so we put it in
        # the query text. That is only safe because we check it against a fixed
        # list first (never paste free text into a query).
        assert r["relation"] in RELATIONS
        session.run(f"MERGE (d:KitDrug {{name: $drug}}) "
                    f"MERGE (t:RuleTarget {{id: $tid}}) SET t.name = $target, t.type = $ttype "
                    f"MERGE (d)-[rel:{r['relation']}]->(t) "
                    f"SET rel.quote = $quote, rel.source = $source",
                    drug=r["drug"], tid=rule_target_id(r), target=r["target"], ttype=r["target_type"],
                    quote=r["quote"], source=r["source"])


# ===========================================================================
# Step 3 — Link label words to health-record words
# ===========================================================================
# The label says "high blood pressure"; Synthea says "Essential hypertension".
# Without a link, the graph cannot connect the rule to the person.
#
# WHAT SOUNDS REASONABLE BUT DOESN'T WORK: "embed both and link pairs whose
# cosine similarity is above a threshold". We measured it:
#   correct  'high blood pressure' -> 'Essential hypertension'   0.78
#   correct  'kidney disease'      -> 'Chronic kidney disease…'  0.82
#   WRONG    'chronic bronchitis'  -> 'Chronic sinusitis'        0.85
#   WRONG    'allergy'             -> 'Asthma'                   0.83
#   unrelated pairs ('doctor' -> 'Latex') already score ~0.73
#   missing  'blood thinning drug' never gets close to 'clopidogrel' or 'warfarin'
# Wrong pairs can score HIGHER than right ones, so no threshold works. Embeddings
# capture "sounds similar", not "means the same" or "is a kind of".
#
# WHAT WE DO INSTEAD: "propose, then verify" with the LLM.
#   1. PROPOSE candidates two ways: (a) show the LLM the label SENTENCE and the
#      list of record terms of the right kind; structured output (enum) means it
#      can only pick terms that exist. (b) add the 3 closest terms by embedding.
#   2. VERIFY: ask one yes/no question per candidate. Only 'yes' becomes a link.
# It uses the LLM's general knowledge (e.g. clopidogrel is a blood thinner), so
# all decisions are saved to a file you can review.
#
# WHAT ALSO DIDN'T WORK: the propose step alone. Seen in the first run:
#   'amoxicillin tablets' -> amlodipine, lisinopril     (plain wrong)
#   'chronic bronchitis'  -> Chronic sinusitis          (sounds similar, isn't)
#   'anaphylaxis'         -> EVERY allergy, incl. shellfish, although the label means
#                            "anaphylaxis TO AMOXICILLIN" (the term lost its context)
# Two reasons: (a) a bare term like 'anaphylaxis' has lost the sentence that gives
# it meaning -> we now pass the quote; (b) when asked to pick from a long list, a
# small model tends to pick SOMETHING -> a separate yes/no check per candidate is
# an easier question and is answered much more reliably.

PROPOSE_PROMPT = """A drug label section says: "{quote}"
The warning is about: "{target}".
Which of the health-record terms below could be the same thing as "{target}" in this sentence,
or a specific kind of it? Return an empty list if none.

Health-record terms:
{terms}"""

VERIFY_PROMPT = """A drug label section says: "{quote}"
The warning is about: "{target}".
A person's health record contains the {kind}: "{name}".
Does this warning about "{target}" apply to a person because of this record entry? That is: is
"{name}" the same thing as "{target}" as meant in this label section, or a specific kind of it?
Pay attention to whether the label means HAVING an allergy to something or TAKING it.
Similar-sounding but different conditions, or allergies to a different substance, are NOT the same."""

# KNOWN REMAINING ERRORS (after all fixes, with qwen2.5:7b):
#   * 'pain reliever/fever reducer' from "had an ALLERGIC REACTION to any other pain
#     reliever/fever reducer" is still linked to people who TAKE ibuprofen, even with
#     the full sentence and an explicit hint. The model's limit, not the method's.
#   * vague label terms ('drug', 'serious condition') link to many record entries.
#     For 'drug' this is actually what the label says ("ask a doctor ... if you are
#     taking any other drug"), but it makes the warnings long.
# These errors mostly OVER-warn (false alarms), they rarely hide a real warning.
# A bigger model, or a human review of rule_links.json, would reduce them.

YES_NO = {"type": "object", "required": ["answer"],
          "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}}


# Which record kinds a label target may match.
# WHY restrict: in the first verified run, 'aspirin' from "if you are ALLERGIC to
# aspirin" was linked to the MEDICATION aspirin, so aspirin takers were flagged and
# the person with an aspirin ALLERGY was missed. Medication targets may also match
# allergies: 'penicillins' in "hypersensitivity to ... penicillins" means an allergy.
ALLOWED_KINDS = {"condition": ["condition"], "allergy": ["allergy"],
                 "medication": ["medication", "allergy"]}
EMBED_TOP_K = 3
LABEL_DIR = ROOT / "data" / "raw" / "openfda"


def label_section(rule):
    """The full label section a rule came from, e.g. the whole 'Do not use' text.

    WHY: the extracted quotes are short and can lose their meaning. The label says
    "Do not use if you have ever had an allergic reaction to any other pain
    reliever/fever reducer"; the quote kept only "any other pain reliever/fever
    reducer", and the yes/no check then linked it to people who TAKE ibuprofen.
    The full section keeps the context ("allergic reaction to ...").
    """
    field = rule["source"].rsplit("(", 1)[1].rstrip(")")        # e.g. 'do_not_use'
    label = json.loads((LABEL_DIR / f"{rule['drug']}.json").read_text())
    return " ".join(label.get(field, [rule["quote"]]))[:1500]


def link_rule_targets(session, rules, persons):
    vocab = sorted({f"condition: {c['name']}" for p in persons for c in p["conditions"]}
                   | {f"medication: {m['name']}" for p in persons for m in p["medications"]}
                   | {f"allergy: {a['name']}" for p in persons for a in p["allergies"]})
    vocab_vecs = dict(zip(vocab, embed([v.split(": ", 1)[1] for v in vocab])))
    links = json.loads(LINKS_FILE.read_text()) if LINKS_FILE.exists() else {}

    # Only conditions, medications and allergies can be found in a health record;
    # symptoms ('feel faint') describe the current situation, so they are not linked.
    for r in rules:
        if r["target_type"] not in ALLOWED_KINDS:
            continue
        tid, target, ttype, quote = rule_target_id(r), r["target"], r["target_type"], label_section(r)
        if tid not in links:
            options = [v for v in vocab if v.split(": ", 1)[0] in ALLOWED_KINDS[ttype]]

            # 1a. PROPOSE with the LLM (picks from the allowed list only)
            schema = {"type": "object", "required": ["matches"], "properties": {
                "matches": {"type": "array", "items": {"type": "string", "enum": options}}}}
            proposed = chat_json(PROPOSE_PROMPT.format(quote=quote, target=target,
                                                       terms="\n".join(options)), schema)["matches"]
            # 1b. ...plus the closest terms by embedding.
            # WHY both: the LLM missed obvious matches when the quote was short
            # ('heart disease' -> 'Ischemic heart disease' was not proposed), while
            # embeddings rank it first (0.87). Embeddings are good at finding
            # CANDIDATES; they are bad at deciding (see above), so step 2 decides.
            t_vec = embed(target)[0]
            nearest = sorted(options, key=lambda v: -cosine_similarity(t_vec, vocab_vecs[v]))[:EMBED_TOP_K]
            candidates = list(dict.fromkeys(proposed + nearest))

            # 2. VERIFY each candidate with a yes/no question
            accepted = []
            for term in candidates:
                kind, name = term.split(": ", 1)
                answer = chat_json(VERIFY_PROMPT.format(quote=quote, target=target, kind=kind, name=name),
                                   YES_NO)["answer"]
                if answer == "yes":
                    accepted.append(term)
            links[tid] = {"type": ttype, "section": quote, "candidates": candidates, "accepted": accepted}
            LINKS_FILE.write_text(json.dumps(links, indent=2))     # cache: resumable + reviewable
        for term in links[tid]["accepted"]:
            kind, name = term.split(": ", 1)
            label = {"condition": "Condition", "medication": "Medication", "allergy": "Allergen"}[kind]
            session.run(f"MATCH (t:RuleTarget {{id: $tid}}), (n:{label} {{name: $name}}) "
                        f"MERGE (t)-[:MATCHES]->(n)", tid=tid, name=name)
    return links


# ===========================================================================
# Step 4 — Triage rules from IFRC, with a vector index on the warning signs
# ===========================================================================
def load_triage_rules(session, rules):
    for lvl in ["EVACUATE_NOW", "SEEK_CARE_SOON", "TREAT_IN_FIELD"]:
        session.run("MERGE (:Level {name: $n})", n=lvl)

    # WHY embed the signs here: in Module 6 a person describes a situation in
    # their own words ('he threw up twice'). To find the matching Sign node
    # ('vomits more than once') we need meaning-based search, so we store each
    # sign's embedding ON the node and let Neo4j index it. Here embeddings work
    # well: we compare short descriptions of the SAME kind (symptom vs symptom).
    texts = [f"{r['topic']}: {r['warning_sign']}" for r in rules]
    vectors = []
    for i in range(0, len(texts), 32):
        vectors += embed(texts[i:i + 32], kind="document")

    for r, text, vec in zip(rules, texts, vectors):
        session.run("MERGE (t:Topic {name: $topic}) SET t.category = $cat, t.page = $page "
                    "MERGE (s:Sign {text: $text}) SET s.sign = $sign, s.embedding = $vec "
                    "MERGE (t)-[:HAS_SIGN]->(s) "
                    "WITH s MATCH (l:Level {name: $level}) "
                    "MERGE (s)-[n:NEEDS]->(l) "
                    "SET n.sign_quote = $sq, n.level_quote = $lq, n.source = $src",
                    topic=r["topic"], cat=r["category"], page=r["page"], text=text,
                    sign=r["warning_sign"], vec=vec, level=r["level"],
                    sq=r["sign_quote"], lq=r["level_quote"], src=r["source"])

    session.run("CREATE VECTOR INDEX sign_embedding IF NOT EXISTS FOR (s:Sign) ON (s.embedding) "
                "OPTIONS {indexConfig: {`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}",
                dim=len(vectors[0]))
    session.run("CALL db.awaitIndexes()")


# ===========================================================================
def main():
    persons = json.loads((PROC / "persons.json").read_text())
    group_ids = {p["id"] for p in json.loads((PROC / "group.json").read_text())}
    drug_rules = json.loads((PROC / "rules_drugs.json").read_text())
    triage_rules = json.loads((PROC / "rules_ifrc.json").read_text())

    driver = connect()
    with driver.session() as s:
        # WHY start from an empty graph: MERGE never deletes, so facts from an older
        # run (e.g. a rule we later rejected) would silently stay in the graph.
        s.run("MATCH (n) DETACH DELETE n")
        s.run("DROP INDEX sign_embedding IF EXISTS")
        # Constraints from an older version of this script would also survive
        # (e.g. 'RuleTarget.name is unique'), so drop them too and recreate below.
        for name in [row["name"] for row in s.run("SHOW CONSTRAINTS YIELD name")]:
            s.run(f"DROP CONSTRAINT `{name}`")
        # Uniqueness constraints also create indexes, which makes MERGE fast.
        for label, key in [("Person", "id"), ("Condition", "name"), ("Medication", "name"),
                           ("Allergen", "name"), ("KitDrug", "name"), ("RuleTarget", "id"),
                           ("Topic", "name"), ("Sign", "text"), ("Level", "name")]:
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")

        print("Step 1  people and health records");      load_people(s, persons, group_ids)
        print("Step 2  drug rules from labels");          load_drug_rules(s, drug_rules)
        print("Step 3  linking label terms to record terms (LLM, cached)")
        links = link_rule_targets(s, drug_rules, persons)
        print("Step 4  IFRC triage rules + vector index"); load_triage_rules(s, triage_rules)

        print("\nGraph contents:")
        for row in s.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY n DESC"):
            print(f"  {row['label']:12s} {row['n']}")
        for row in s.run("MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS n ORDER BY n DESC"):
            print(f"  -[{row['rel']}]-> {row['n']}")

        n_cand = sum(len(v["candidates"]) for v in links.values())
        n_acc = sum(len(v["accepted"]) for v in links.values())
        print(f"\nLinking: {n_cand} candidates (LLM + embeddings), yes/no check kept {n_acc}. "
              f"Rejected (first 12):")
        rejected = [(t, x) for t, v in links.items() for x in v["candidates"] if x not in v["accepted"]]
        for target, term in rejected[:12]:
            print(f"  {target[:35]:35s} -x- {term}")

        # ---- Example queries: this is what GraphRAG (Module 6) will use ----
        print("\nQuery 1: which kit drugs have a warning that applies to someone in the group?")
        q = ("MATCH (p:Person {in_group: true})-[:HAS|TAKES|ALLERGIC_TO]->(rec)"
             "<-[:MATCHES]-(t:RuleTarget)<-[rule]-(d:KitDrug) "
             "RETURN p.name AS person, d.name AS drug, type(rule) AS rule, t.name AS label_says, "
             "rec.name AS record ORDER BY person, drug")
        for row in s.run(q):
            print(f"  {row['person']:18s} {row['drug']:15s} {row['rule']:14s} "
                  f"label: '{row['label_says']}'  record: '{row['record']}'")

        print("\nQuery 2: vector search on warning signs: 'he threw up twice after hitting his head'")
        vec = embed("he threw up twice after hitting his head", kind="query")[0]
        # SEARCH = Neo4j's vector search clause (the older db.index.vector.queryNodes
        # procedure still works but is deprecated in this Neo4j version).
        q = ("MATCH (s:Sign) SEARCH s IN (VECTOR INDEX sign_embedding FOR $vec LIMIT 3) SCORE AS score "
             "MATCH (s)-[n:NEEDS]->(l:Level) "
             "RETURN s.text AS sign, l.name AS level, score, n.level_quote AS evidence")
        for row in s.run(q, vec=vec):
            print(f"  {row['score']:.3f}  {row['sign'][:55]:55s} -> {row['level']}")
            print(f"         evidence: \"{row['evidence'][:90]}\"")
    driver.close()


if __name__ == "__main__":
    main()
