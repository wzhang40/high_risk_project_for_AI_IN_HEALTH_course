"""
Module 2 — Ollama basics: talking to a local LLM
================================================

Goal: one small helper file that every later module uses to talk to the
local models. Ollama runs the models on this laptop (no internet needed);
Python talks to it through the `ollama` package (it uses http://127.0.0.1:11434).

Three functions, three ideas:

  chat(prompt)               -> text        "ask a question, get an answer"
  chat_json(prompt, schema)  -> dict        "get an answer in a FIXED format"
                                             (so a program, not a human, can read it)
  embed(texts)               -> vectors     "turn text into numbers that capture meaning"
                                             (used by the vector database in Module 5
                                              and for linking terms in Module 4)

Run the demo:
    conda activate hrp-kg
    python src/m2_llm.py
"""

import json
import math

import ollama

CHAT_MODEL = "qwen2.5:7b"          # main model (fits the 8 GB laptop GPU)
# WHY functions use `model=None` and look up CHAT_MODEL at call time: a default
# like `def chat(..., model=CHAT_MODEL)` is fixed when Python reads the file, so
# setting m2_llm.CHAT_MODEL = "qwen2.5:3b" later (Module 7) would silently do nothing.
SMALL_MODEL = "qwen2.5:3b"         # smaller model, for comparison in Module 7
EMBED_MODEL = "nomic-embed-text"   # embedding model

# temperature 0 = always pick the most likely next word -> (nearly) the same
# answer every time. Important for a fair, repeatable evaluation.
# WHAT SOUNDS REASONABLE BUT ISN'T FULLY TRUE: "temperature 0 + a seed = identical
# answers". We saw the same prompt give different 'medicine_notes' in two runs:
# GPU arithmetic is not perfectly deterministic. Levels were stable, but Module 7
# should not assume every run is identical.
# num_ctx = how much text (in tokens) the model can read at once. Ollama's
# default is small and longer prompts are cut off SILENTLY, so we raise it.
# WHAT SOUNDS REASONABLE BUT DOESN'T WORK: "the model supports long context, so
# just send the whole text". The model may support 32k tokens, but Ollama only
# uses num_ctx of them; the rest is dropped without any error. Long IFRC topics
# (up to ~10k characters ≈ 2.5k tokens) plus instructions need the larger value.
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}


# ---------------------------------------------------------------------------
# 1) chat: free text in, free text out
# ---------------------------------------------------------------------------
def chat(prompt, system=None, model=None):
    """Send one question to the local LLM and return its answer as text."""
    messages = []
    if system:
        # The 'system' message sets the role/rules; the 'user' message is the question.
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = ollama.chat(model=model or CHAT_MODEL, messages=messages, options=OPTIONS)
    return response["message"]["content"]


# ---------------------------------------------------------------------------
# 2) chat_json: force the answer into a fixed structure (a JSON schema)
# ---------------------------------------------------------------------------
def chat_json(prompt, schema, system=None, model=None):
    """
    Like chat(), but the answer must follow `schema` (a JSON Schema dict).
    Ollama restricts the model's output so it can only produce valid JSON with
    the requested fields ("structured output"). We get back a Python dict.

    WHY NOT just write "answer in JSON" in the prompt: that is a request, not a
    guarantee. Small models may add text around the JSON, wrap it in ``` fences,
    rename fields or invent a 4th triage level, and every such answer would break
    the automatic evaluation. With `format=schema` the output can only contain
    the allowed fields and values (e.g. `enum` = exactly our three levels).
    Note: the schema guarantees the FORMAT, not that the content is correct.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = ollama.chat(model=model or CHAT_MODEL, messages=messages, format=schema, options=OPTIONS)
    return json.loads(response["message"]["content"])


# ---------------------------------------------------------------------------
# 3) embed: text -> vector (list of numbers)
# ---------------------------------------------------------------------------
def embed(texts, kind="document"):
    """
    Turn one text or a list of texts into vectors (768 numbers each).
    Texts with similar meaning get vectors that point in similar directions.

    nomic-embed-text expects a short prefix that says what the text is for:
      kind="document" -> text we store and search IN   (guideline chunks, labels)
      kind="query"    -> text we search WITH           (the user's question)

    WHAT EMBEDDINGS ARE GOOD AND BAD AT (seen in this project):
      good: "bitten by a snake" -> finds the 'Snakebites' passage (same topic)
      bad:  similarity scores of UNRELATED texts are already ~0.65-0.75, so a
            score alone is a weak signal; and they don't know facts, e.g.
            "blood thinning drug" is NOT close to "clopidogrel" (see Module 4).
    """
    if isinstance(texts, str):
        texts = [texts]
    prefix = "search_query: " if kind == "query" else "search_document: "
    response = ollama.embed(model=EMBED_MODEL, input=[prefix + t for t in texts])
    return response["embeddings"]


def cosine_similarity(a, b):
    """How similar two vectors are: 1 = same direction, 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# The answer format that every method (LLM alone, RAG, GraphRAG) will use later.
TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "level": {"type": "string", "enum": ["EVACUATE_NOW", "SEEK_CARE_SOON", "TREAT_IN_FIELD"]},
        "reasons": {"type": "array", "items": {"type": "string"}},
        # ids of the retrieved sources the answer is based on (empty for "LLM alone")
        "cited_sources": {"type": "array", "items": {"type": "string"}},
        # which kit medicines to avoid / ask about for THIS person (may be empty).
        # WHY a separate field: an instruction in the prompt alone was ignored (see
        # TRIAGE_SYSTEM_PROMPT); a required slot makes the model address it, and
        # Module 7 can check it automatically.
        "medicine_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["level", "reasons", "cited_sources", "medicine_notes"],
}

# Shared instructions for every triage method. These only DEFINE the three
# answer categories; they contain no medical rules.
TRIAGE_SYSTEM_PROMPT = """You are a first-aid assistant for laypeople in the wilderness, far from roads and hospitals.
Read the situation and choose ONE triage level:
- EVACUATE_NOW: possibly life- or limb-threatening; get professional help immediately.
- SEEK_CARE_SOON: needs a doctor, but not an emergency (within a day or so).
- TREAT_IN_FIELD: first aid / self-care is reasonable; keep monitoring.
Give 1-4 short reasons in plain language. If you were given sources, base your answer on them
and list the ids of the sources you used in cited_sources; otherwise return an empty list.
In medicine_notes, list first-aid-kit medicines that this person should avoid or only take after
a doctor's advice, with the reason (empty list if none). Never recommend a medicine that a
drug warning says to avoid or to ask a doctor about."""
# WHY the last sentence: in the first GraphRAG run the graph DID retrieve
# "ibuprofen: ask a doctor if high blood pressure" for Raymon, yet the answer
# recommended ibuprofen. Retrieving a fact is not the same as the LLM using it.
# It is in the shared prompt (not only GraphRAG's) so the comparison stays fair.


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def demo():
    print("=== 1) chat: free text ===")
    print(chat("In one sentence: what is the first thing to do for a bleeding cut?"))

    print("\n=== 2) chat_json: fixed format (this is how triage answers will look) ===")
    situation = ("We are hiking, 2 days from the nearest road. My friend twisted her ankle. "
                 "It is swollen but she can walk on it slowly.")
    answer = chat_json(
        situation,
        schema=TRIAGE_SCHEMA,
        system="You are a first-aid assistant for laypeople in the wilderness. "
               "Choose a triage level and give short reasons.",
    )
    print(json.dumps(answer, indent=2))
    print("A program can now read answer['level'] ->", answer["level"])

    print("\n=== 3) embed: meaning as numbers ===")
    question = "my friend got bitten by a snake"
    docs = ["Snakebites: keep the person still and get medical help.",
            "Hypothermia: move the person out of the cold and warm them.",
            "Sprained ankle: rest, ice and elevate the limb."]
    q_vec = embed(question, kind="query")[0]
    d_vecs = embed(docs, kind="document")
    print(f"Each text becomes {len(q_vec)} numbers, e.g. {[round(x, 3) for x in q_vec[:5]]} ...")
    print(f"Similarity to: '{question}'")
    for doc, vec in sorted(zip(docs, d_vecs), key=lambda dv: -cosine_similarity(q_vec, dv[1])):
        print(f"  {cosine_similarity(q_vec, vec):.3f}  {doc}")
    print("-> The most similar text is what a RAG system would retrieve (Module 5).")


if __name__ == "__main__":
    demo()
