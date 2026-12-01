# Off-grid First-Aid Assistant — Plan, Design and Status

A learning / class project: a **small local LLM** (Ollama) gives first-aid triage advice for a
wilderness situation (no internet, no doctor), grounded in the group's health records and in
official first-aid guidelines and drug labels — via **standard RAG** (vector database) and
**GraphRAG** (knowledge graph).

> Proof of concept. Patients are synthetic (Synthea). Not medical advice, not a medical device.

Status: **all 7 modules built and evaluated** (frozen as git tag `v1.0-pipeline`).
Results: `results/report.md` (tables) and `results/REPORT.md` (draft report).
A compact one-notebook version (added after the freeze): `notebooks/offgrid_triage_poc.ipynb`.

---

## 1. Research question

> Does grounding a small offline LLM in a knowledge graph — built from the group's health
> records plus rules extracted from official drug labels and first-aid guidelines — improve
> triage accuracy and reduce dangerous under-triage, compared with the LLM alone or with
> standard vector-search RAG?

Answer format (shared by all methods, `TRIAGE_SCHEMA` in `src/m2_llm.py`):
`level` (`EVACUATE_NOW` / `SEEK_CARE_SOON` / `TREAT_IN_FIELD`), `reasons`, `cited_sources`,
`medicine_notes`.

Design rule: **no medical rules written by us.** Rules come from data (Synthea) or are extracted
by the LLM from published text and kept only if automatic checks pass.

---

## 2. Data sources

| Source | Gives | Format | Location |
|---|---|---|---|
| [Synthea sample](https://synthetichealth.github.io/synthea-sample-data/) | 112 synthetic patients (100 alive): conditions, medications, allergies, visit types | CSV | `data/raw/synthea/` (not in git) |
| [openFDA drug labels](https://open.fda.gov/apis/drug/label/) | 7 kit drugs: *Do not use*, *Ask a doctor*, *Stop use*, *Contraindications* | JSON, cached | `data/raw/openfda/` |
| [IFRC First Aid Guidelines 2020](https://www.ifrc.org/sites/default/files/2022-02/EN_GFARC_GUIDELINES_2020.pdf) | 57 first-aid topics (cut out by the PDF's bookmarks) | PDF | `data/raw/guidelines/` (not in git) |
| [Semigran et al. 2015, BMJ](https://pmc.ncbi.nlm.nih.gov/articles/PMC4496786/) supplement | 45 doctor-labelled vignettes | PDF | `data/raw/vignettes/` (not in git) |

---

## 3. Tools (all local, no root)

| Tool | Role | Notes |
|---|---|---|
| conda env `hrp-kg` (Python 3.11) | everything Python | versions in `requirements.lock.txt`; `pip-audit`: no known vulnerabilities |
| Ollama `qwen2.5:7b` / `qwen2.5:3b` | chat LLM (main / comparison) | temperature 0, seed 42, `num_ctx` 8192 |
| Ollama `nomic-embed-text` | embeddings (768 numbers) | prefixes `search_document:` / `search_query:` |
| Ollama `gemma4` | writes Synthea test stories | a different model family from the one tested |
| Qdrant (local mode) | vector database | folder `qdrant_db/`, no server |
| Neo4j Community 2026.10.2 | graph database + vector index | `tools/neo4j`, Java 21 from the env, **127.0.0.1 only**, usage reporting off, password in `.env` |
| PyMuPDF | PDF → text | |

```bash
conda activate hrp-kg
./neo4j.sh start | status | stop      # http://127.0.0.1:7474
```

---

## 4. Modules as built

Run in this order (each is a script in `src/`, outputs in `data/processed/`):

| # | Script | Concept | What it does |
|---|---|---|---|
| 1 | `m1_patient_history.py` | records → summary | current conditions/meds/allergies per person, short medication names, health cards, 6-person hiking group |
| 2 | `m2_llm.py` | local LLM | `chat`, `chat_json` (structured output), `embed`, shared `TRIAGE_SCHEMA` and system prompt |
| 5 | `m5_rag.py` | standard RAG | chunk IFRC topics + label sections (249 passages) → embed → Qdrant → top-5 → answer; also the *LLM alone* baseline |
| 3 | `m3_extract_rules.py` | LLM → structured facts | drug rules from labels, triage rules from IFRC, three automatic checks |
| 4 | `m4_build_graph.py` | knowledge graph | load people + rules into Neo4j, link label terms to record terms, vector index on signs |
| 6 | `m6_graphrag.py` | GraphRAG | extract signs → fixed Cypher templates → numbered facts → answer |
| 7 | `m7_evaluate.py` | evaluation | build test sets, run 3 methods × 2 models, write `results/report.md` |

Graph contents (last build): 100 Person, 73 Condition, 49 Medication, 19 Allergen, 7 KitDrug,
127 RuleTarget (one per rule), 37 Topic, 185 Sign, 3 Level; 116 `MATCHES` links.

---

## 5. Planned vs done

| Item | Planned | Done | Why it changed |
|---|---|---|---|
| Vector store | numpy, later "a vector DB" | **Qdrant** local mode | user wanted to learn a vector DB; Chroma 1.5.9 had 5 open advisories with no fix, Qdrant audited clean |
| Contraindication source | DrugCentral | **openFDA labels only** | DrugCentral needs a 600 MB PostgreSQL dump — too heavy for a learning project |
| IFRC edition | 2025 if possible | **2020** | ifrc.org blocks scripted downloads of the 2025 PDF |
| Chunking | one chunk per topic | **~1,500-char chunks at line breaks** | per-topic/paragraph chunks were too long (see §6) |
| Rule extraction check | quote must be in source | **3 checks** (quote in source, claim matches quote, level stated in quote) | one check let nonsense rules through |
| Term linking | embedding similarity ≥ threshold | **LLM propose + embedding top-3 → LLM yes/no verify**, one node per rule | thresholds can't separate right from wrong pairs |
| GraphRAG queries | fixed templates; text-to-Cypher optional | **fixed templates only** | text-to-Cypher: 0/4 queries worked |
| Answer format | level, reasons, sources | + **`medicine_notes`** | drug warnings were retrieved but ignored |
| RAG sources | IFRC + labels | IFRC + labels (labels added later) | needed for a fair comparison |
| Test set B | LLM writes Synthea stories | stories by **gemma4** | avoid the tested model writing its own exam |
| Test set C | personal-history check | painkiller question per hiker | simple, automatic; partly circular (documented) |
| Agreement between extraction runs | planned | **not done** | temperature 0 makes repeats almost identical; little information |
| NLI check of extracted rules | optional | **not done** | kept simple; replaced by the claim/level checks |
| Small-model comparison | optional | **done** (qwen2.5:3b) | |

---

## 6. What worked and what didn't (and why)

Each item is also explained in a comment at the place in the code where it matters.

### Data preparation
| Tried | Result | Lesson / fix |
|---|---|---|
| Keep only SNOMED `(disorder)` entries | dropped obesity, prediabetes, pregnancy, chronic pain | keep all, drop non-medical items by keyword |
| Medication name = first word | fails for `24 HR Metformin…`, combinations | remove dose/form/salt/brand words |
| Split IFRC text at "Key action" | junk titles ('24', '•') | use the PDF's bookmarks (table of contents) |
| Chunk by blank lines / per topic | chunks up to 5,000 chars; head injury found 1/3 | ~1,500-char chunks at line breaks → 3/3 |
| Parse Semigran table pages 5–12 | 43 of 45 rows | last rows on page 13 — always check counts |

### LLM use
| Tried | Result | Lesson / fix |
|---|---|---|
| "Answer in JSON" in the prompt | not guaranteed | structured output (`format=schema`, `enum`) |
| Default Ollama context | long prompts silently cut | `num_ctx` 8192 |
| "List the sources you used" | empty list | `enum` of retrieved ids |
| Temperature 0 = identical answers | not fully true on GPU | don't assume identical repeats |
| `def chat(model=CHAT_MODEL)` | switching model later did nothing | look up the model at call time |

### Rule extraction (Module 3)
| Tried | Result | Lesson / fix |
|---|---|---|
| One quote, word-for-word check | 60% kept; faithful "lead-in + item" quotes rejected | check the quote in pieces |
| Examples in the prompt | examples reappeared as rules ('mild headache after a bump' under anaphylaxis) | no concrete examples; claim must match its quote |
| Level from the LLM | guessed for symptom lists, sometimes backwards | the quote must state the level |
| One quote with sign + level | only 24% kept (7B can't do it) | two quotes, checked separately → 70% |

### Knowledge graph (Module 4)
| Tried | Result | Lesson / fix |
|---|---|---|
| Embedding similarity threshold | wrong pairs score higher than right ones (bronchitis→sinusitis 0.85 vs hypertension 0.78) | embeddings: "sounds similar" ≠ "means the same" |
| LLM picks from the full list | picks *something* (amoxicillin→amlodipine) | add a yes/no verification per candidate |
| Bare term without context | 'anaphylaxis' linked to every allergy | give the full label section |
| One shared node per term | 'pain reliever' (allergic **to** vs **taking**) mixed up | one RuleTarget per rule |
| `db.index.vector.queryNodes` | works but deprecated | `SEARCH ... VECTOR INDEX` clause |

### Retrieval and answering (Modules 5–6)
| Tried | Result | Lesson / fix |
|---|---|---|
| Search with the whole story | anaphylaxis passages not in top 10 | GraphRAG extracts short signs first |
| LLM writes Cypher | 0/4 worked; one invented a label and returned 0 rows | fixed templates |
| Drug warnings as plain facts at the end | retrieved but ignored (ibuprofen recommended) | warnings first, plain words, required `medicine_notes` |

### Learned while building the notebook (after the freeze)
| Tried | Result | Lesson / fix |
|---|---|---|
| Unlimited lists in JSON schemas | the model sometimes kept adding list items (one 41,000-character answer; Georgia's "which painkiller?" sign list never ended) | `maxItems` on every list + a per-call `num_predict` cap |
| Retry a broken answer with another seed | identical broken answer | at temperature 0 the seed has no effect; retry at temperature 0.5 instead |
| `maxLength` on strings to stop long answers | strings cut mid-sentence; the model drifted into another language | don't use it; cap the total answer length (`num_predict` 512) instead |
| `cmd \| tail` to check a run | exit code 0 although the notebook failed | check the real exit code |

**Known bug in the frozen `src/` pipeline (tag `v1.0-pipeline`):** `m6_graphrag.extract_signs`
has no list or length limit. For the question *"Georgia has a bad headache after a long day of
hiking … Which can we give?"* the model produced 8,087 tokens (3.5 minutes) and the call crashed
with invalid JSON. The evaluation did not hit it (its medicine question was worded differently).
Fix for a v1.1: the notebook's `chat_json` (`maxItems`, `num_predict`, retry, `None` fallback).

### Known remaining errors
- `ibuprofen DO_NOT_USE_IF 'pain reliever/fever reducer'` is still linked to people who *take*
  ibuprofen (7B model limit).
- Vague label terms ('drug', 'serious condition') create long warning lists.
- No `TREAT_IN_FIELD` rules survived extraction.
- Vector search can match words, not meaning ('twisted ankle' ↔ 'twisting of the limb').

---

## 7. Evaluation (Module 7) — summary

See `results/REPORT.md`. In short (qwen2.5:7b): triage accuracy Semigran 64 / 64 / **71%**,
Synthea **84** / 69 / 73% (LLM alone / RAG / GraphRAG), no significant differences; RAG missed
overdose and sepsis; GraphRAG gave the most medicine warnings (9/11) and was far more robust
than RAG with the 3B model.

---

## 8. Folder layout

```
hrp/
├── README.md, PLAN.md         overview / this file
├── neo4j.sh                   start | stop | status Neo4j
├── .env                       Neo4j connection + password (private, not in git)
├── requirements.lock.txt      exact Python package versions
├── src/m1 … m7                the pipeline (one concept per module)
├── notebooks/                 one-notebook compact version
├── data/raw/                  downloads (only openfda/ is in git)
├── data/processed/            person cards, chunks, rules, links, test cases
├── results/                   answers.jsonl, report.md, REPORT.md
├── qdrant_db/                 vector database (rebuilt by m5, not in git)
└── tools/neo4j/               Neo4j server (not in git)
```
