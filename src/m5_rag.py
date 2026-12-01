"""
Module 5 — Standard RAG with a vector database (Qdrant)
=======================================================

RAG = Retrieval-Augmented Generation: before the LLM answers, we look up
relevant passages in our own documents and paste them into the prompt.
The LLM then answers FROM those passages instead of from memory.

The five basic steps:

  INDEXING (done once)
    1. Chunk  — cut the IFRC first-aid guidelines into small passages
                (+ one passage per drug-label warning section, same sources as GraphRAG)
    2. Embed  — turn each passage into a vector (Module 2: embed)
    3. Store  — save vectors + the passage text in a vector database (Qdrant)

  ANSWERING (for every question)
    4. Search   — embed the question, ask Qdrant for the most similar passages
    5. Generate — prompt = question + person's health card + passages -> LLM

This file also contains the baseline "LLM alone" (step 5 without steps 1-4),
so the two can be compared directly.

Vector-database words you will see:
  collection  a named table of vectors (like a table in SQL)
  point       one stored item: id + vector + payload
  payload     extra data stored with the vector (here: text, topic, page)
  distance    how "closeness" is measured (here: cosine)

Run:
    conda activate hrp-kg
    python src/m5_rag.py            # builds the index the first time, then runs a demo
    python src/m5_rag.py --rebuild  # rebuild the index from scratch
"""

import json
import re
import sys
from pathlib import Path

import pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from m1_patient_history import health_card
from m2_llm import TRIAGE_SCHEMA, TRIAGE_SYSTEM_PROMPT, chat_json, embed

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "raw" / "guidelines" / "IFRC_first_aid_2020.pdf"
GROUP = ROOT / "data" / "processed" / "group.json"
CHUNKS_FILE = ROOT / "data" / "processed" / "ifrc_chunks.json"
QDRANT_DIR = ROOT / "qdrant_db"
COLLECTION = "first_aid"

MAX_CHUNK_CHARS = 1500   # ~350 words: small enough to be specific, big enough to keep context
TOP_K = 5                # how many passages to retrieve per question


# ===========================================================================
# STEP 1 — Chunk: PDF -> topics -> small passages
# ===========================================================================
def clean_page_text(text):
    """Remove page footers and page numbers; join bullet points to their text."""
    text = re.sub(r"\|?\s*International first aid, resuscitation, and education guidelines 2020\s*\|?", " ", text)
    text = re.sub(r"First aid – [A-Za-z ]+\s*\|", " ", text)   # running header, e.g. 'First aid – Trauma |'
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)             # lines that are only a page number
    text = re.sub(r"•\s*\n\s*", "• ", text)                      # '•' alone on a line -> join with next line
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def load_ifrc_topics(pdf_path=PDF):
    """
    The PDF has a built-in table of contents (bookmarks). We use it to cut out
    each first-aid topic (e.g. 'Snakebites', 'Hypothermia') by its page range.

    WHAT SOUNDS REASONABLE BUT DIDN'T WORK: "every topic starts with the words
    'Key action', so split the text there". 'Key action' also appears in the
    introduction and education chapters, and the line before it is not always
    the title: titles came out as '24', '•' or 'could be sensitive to context.'.
    The bookmarks give clean titles and exact page ranges for free.
    WHY drop 'Education considerations': that part is advice for TRAINERS (how
    to teach first aid). It is long, rarely useful for triage, and it would
    compete with the real first-aid passages during search.
    """
    doc = pymupdf.open(pdf_path)
    toc = doc.get_toc()                      # list of [level, title, page]
    first = next(i for i, t in enumerate(toc) if t[0] == 2 and t[1].strip() == "First aid")
    last = next(i for i, t in enumerate(toc) if t[0] == 2 and t[1].strip() == "Glossary")

    topics, category = [], None
    for i in range(first + 1, last):
        level, title, page = toc[i]
        if level == 3:                       # e.g. 'Trauma', 'Environmental'
            category = title.strip()
            continue
        next_page = toc[i + 1][2] if i + 1 <= last else page + 1
        text = "".join(doc[p - 1].get_text() for p in range(page, max(next_page, page + 1)))
        # Keep the first-aid part; drop the 'Education considerations' part (for trainers).
        text = clean_page_text(text.split("Education considerations")[0])
        topics.append({"topic": title.strip(), "category": category,
                       "page": page, "text": text.strip()})
    return topics


def split_into_chunks(topic, max_chars=MAX_CHUNK_CHARS):
    """Cut one topic into passages of at most ~max_chars, at line breaks
    (never in the middle of a sentence line).

    WHAT SOUNDS REASONABLE BUT DIDN'T WORK:
      * "split at paragraphs (blank lines)": this PDF has few blank lines, so
        'paragraphs' were up to 5,000 characters. One vector then has to stand
        for many different things and search gets worse ('fell and hit his head'
        found only 1 of 3 Head-injury passages; after this fix: 3 of 3).
      * "one chunk per topic, cut at 3,000 characters": simply loses the end of
        long topics (often the 'Access help' part we need most).
    WHY ~1,500 characters: small enough that one passage is about one thing,
    big enough to keep a list together with its heading.
    """
    lines = [ln for ln in topic["text"].split("\n") if ln.strip()]
    chunks, current = [], ""
    for line in lines:
        if current and len(current) + len(line) > max_chars:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current:
        chunks.append(current)
    return chunks


LABEL_DIR = ROOT / "data" / "raw" / "openfda"
LABEL_SECTIONS = ["do_not_use", "ask_doctor", "ask_doctor_or_pharmacist", "stop_use", "contraindications"]


def make_label_chunks():
    """One chunk per drug-label warning section (downloaded in Module 3).

    WHY: for a FAIR comparison, standard RAG must have the same sources as GraphRAG
    (IFRC guidelines + drug labels). Otherwise GraphRAG would 'win' on medicine
    questions only because it saw more information.
    """
    chunks = []
    for path in sorted(LABEL_DIR.glob("*.json")):
        label = json.loads(path.read_text())
        for field in LABEL_SECTIONS:
            for text in label.get(field, []):
                chunks.append({
                    "id": f"Label: {path.stem} ({field})",
                    "source": "openFDA drug label", "topic": path.stem, "category": "drug label",
                    "page": None,
                    "text": f"Drug label: {path.stem} — section '{field.replace('_', ' ')}'\n{text}",
                })
    return chunks


def make_chunks():
    chunks = make_label_chunks()
    for t in load_ifrc_topics():
        for n, text in enumerate(split_into_chunks(t), start=1):
            chunks.append({
                "id": f"IFRC: {t['topic']} #{n}",   # readable id the LLM can cite
                "source": "IFRC First Aid Guidelines 2020",
                "topic": t["topic"], "category": t["category"], "page": t["page"],
                # Put the topic name in the text: 'Snakebites' helps match 'bitten by a snake'.
                "text": f"Topic: {t['topic']} ({t['category']})\n{text.strip()}",
            })
    return chunks


# ===========================================================================
# STEPS 2 + 3 — Embed and store in Qdrant
# ===========================================================================
def open_db():
    # Local mode: the database is just a folder; no server to run.
    return QdrantClient(path=str(QDRANT_DIR))


def build_index(db):
    chunks = make_chunks()
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_FILE.write_text(json.dumps(chunks, indent=2))   # saved so you can read them
    print(f"Step 1  chunked {len(chunks)} passages from {len({c['topic'] for c in chunks})} topics "
          f"-> {CHUNKS_FILE.relative_to(ROOT)}")

    vectors = []
    for i in range(0, len(chunks), 32):                    # embed in batches of 32
        vectors += embed([c["text"] for c in chunks[i:i + 32]], kind="document")
    print(f"Step 2  embedded each passage into {len(vectors[0])} numbers")

    if db.collection_exists(COLLECTION):
        db.delete_collection(COLLECTION)
    db.create_collection(COLLECTION, vectors_config=VectorParams(size=len(vectors[0]),
                                                                 distance=Distance.COSINE))
    db.upsert(COLLECTION, points=[PointStruct(id=i, vector=v, payload=c)
                                  for i, (c, v) in enumerate(zip(chunks, vectors))])
    print(f"Step 3  stored {db.count(COLLECTION).count} points in Qdrant collection "
          f"'{COLLECTION}' ({QDRANT_DIR.relative_to(ROOT)}/)")


# ===========================================================================
# STEP 4 — Search
# ===========================================================================
def search(db, question, k=TOP_K):
    """Return the k passages whose vectors are closest to the question's vector.

    KNOWN WEAKNESS (kept on purpose, this is "standard" RAG): a long story full of
    everyday words ('at camp', 'fish soup', 'a hiker shared') pulls the question
    vector away from medical passages. For Georgia's allergic reaction the
    anaphylaxis passages were not even in the top 10. A common fix is to let the
    LLM rewrite the story into medical keywords before searching; GraphRAG
    (Module 6) extracts warning signs first, which is the comparison we measure.
    """
    q_vec = embed(question, kind="query")[0]
    hits = db.query_points(COLLECTION, query=q_vec, limit=k).points
    return [{**h.payload, "score": round(h.score, 3)} for h in hits]


# ===========================================================================
# STEP 5 — Generate (and the "LLM alone" baseline)
# ===========================================================================
def load_group():
    return json.loads(GROUP.read_text())


def find_person(name, group=None):
    group = group or load_group()
    return next(p for p in group if p["name"].lower().startswith(name.lower()))


def answer_llm_only(situation, person=None):
    """Baseline: the LLM answers from its own memory, no retrieved documents."""
    prompt = ""
    if person:
        prompt += "Health card of the injured/ill person:\n" + health_card(person) + "\n\n"
    prompt += "Situation: " + situation
    return chat_json(prompt, TRIAGE_SCHEMA, system=TRIAGE_SYSTEM_PROMPT)


def answer_rag(db, situation, person=None, k=TOP_K):
    """Standard RAG: retrieve passages, then let the LLM answer from them."""
    passages = search(db, situation, k)
    prompt = "Sources:\n"
    for p in passages:
        prompt += f"\n[{p['id']}]\n{p['text']}\n"
    if person:
        prompt += "\nHealth card of the injured/ill person:\n" + health_card(person) + "\n"
    prompt += "\nSituation: " + situation
    # Structured output trick: only the ids we actually retrieved are allowed as
    # citations, so the LLM cannot invent a source.
    # WHAT DIDN'T WORK: only asking "list the ids of the sources you used" -> the
    # model returned an empty list. With the enum it must pick real ids. (It can
    # still pick a retrieved passage that doesn't fit, e.g. 'Sore throat'.)
    schema = json.loads(json.dumps(TRIAGE_SCHEMA))
    schema["properties"]["cited_sources"]["items"]["enum"] = [p["id"] for p in passages]
    result = chat_json(prompt, schema, system=TRIAGE_SYSTEM_PROMPT)
    result["retrieved"] = [(p["id"], p["score"]) for p in passages]   # for inspection/evaluation
    return result


# ===========================================================================
# Demo
# ===========================================================================
def show(title, result):
    print(f"\n--- {title} ---")
    print(f"level:   {result['level']}")
    for r in result["reasons"]:
        print(f"reason:  {r}")
    if result.get("cited_sources"):
        print(f"cites:   {result['cited_sources']}")


def main():
    db = open_db()
    if "--rebuild" in sys.argv or not db.collection_exists(COLLECTION):
        build_index(db)
    else:
        print(f"Using existing index: {db.count(COLLECTION).count} points (use --rebuild to redo)")

    print("\n=== Step 4: search only (what does the vector database find?) ===")
    for q in ["bitten by a snake on the leg while hiking",
              "friend is shivering, confused and very cold",
              "fell and hit his head, now has a headache and feels sleepy"]:
        print(f"\nQ: {q}")
        for hit in search(db, q, k=3):
            print(f"   {hit['score']:.3f}  {hit['id']}")

    print("\n=== Step 5: LLM alone vs RAG (same person, same situation) ===")
    person = find_person("Georgia")     # severe shellfish allergy, carries epinephrine, pregnant
    situation = ("At camp Georgia ate some fish soup that a hiker shared. Twenty minutes later "
                 "her lips are swelling, she has an itchy rash and says her throat feels tight.")
    print("Situation:", situation)
    print(health_card(person))
    show("LLM alone", answer_llm_only(situation, person))
    rag = answer_rag(db, situation, person)
    show("RAG", rag)
    print("retrieved:", rag["retrieved"])
    db.close()


if __name__ == "__main__":
    main()
