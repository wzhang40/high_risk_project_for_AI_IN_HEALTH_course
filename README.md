# Off-grid First-Aid Assistant (POC)

Offline first-aid triage for a hiking group, on a laptop: a small local LLM (Ollama) answers
*"evacuate now / see a doctor soon / treat here"*, grounded in the hikers' health records
(Synthea, synthetic), IFRC first-aid guidelines and FDA drug labels. Three methods are
compared: **LLM alone**, **standard RAG** (Qdrant vector database) and **GraphRAG** (Neo4j
knowledge graph).

> Class project / proof of concept. Synthetic patients. Not medical advice.

- Design, planned vs done, what worked and what didn't: [`PLAN.md`](PLAN.md)
- Draft report: [`results/REPORT.md`](results/REPORT.md); result tables: [`results/report.md`](results/report.md)
- Compact version in one notebook: [`notebooks/offgrid_triage_poc.ipynb`](notebooks/offgrid_triage_poc.ipynb) —
  runnable pipeline **and** report/tutorial (abstract, introduction, related work with 32 references,
  research question, background for every method, results, discussion, limitations)

## Requirements

- Linux laptop, NVIDIA GPU with ~8 GB (CPU works, slower), ~2 GB disk
- [Ollama](https://ollama.com) with models: `qwen2.5:7b`, `qwen2.5:3b`, `nomic-embed-text`, `gemma4`
- conda env `hrp-kg` (Python 3.11): `pip install -r requirements.lock.txt`, plus `openjdk=21` from conda-forge for Neo4j
- Neo4j Community in `tools/neo4j` (tarball from neo4j.com, configured for 127.0.0.1 only) and a
  `.env` file:
  ```
  NEO4J_URI=bolt://127.0.0.1:7687
  NEO4J_USER=neo4j
  NEO4J_PASSWORD=<your password>
  ```
- Raw data in `data/raw/` (see `PLAN.md` §2): Synthea CSVs, IFRC 2020 PDF, Semigran BMJ supplement PDF.
  The openFDA labels are cached in `data/raw/openfda/` (re-downloaded by Module 3 if missing).

## Run the full pipeline

```bash
conda activate hrp-kg
./neo4j.sh start
python src/m1_patient_history.py     # health cards                       (seconds)
python src/m2_llm.py                 # Ollama demo                         (seconds)
python src/m5_rag.py --rebuild       # vector index + RAG demo             (~1 min)
python src/m3_extract_rules.py       # rules from labels + IFRC (cached)   (~10 min first time)
python src/m4_build_graph.py         # Neo4j graph + linking (cached)      (~5 min first time)
python src/m6_graphrag.py            # LLM alone vs RAG vs GraphRAG demo   (~1 min)
python src/m7_evaluate.py            # evaluation (cached, resumable)      (~45 min first time)
./neo4j.sh stop
```

Cached LLM outputs (`data/processed/*.json`, `results/answers.jsonl`) make reruns fast;
delete them (or use `--redo` / `--rebuild`) to recompute.

## Run the notebook

```bash
conda activate hrp-kg
./neo4j.sh start
jupyter lab notebooks/offgrid_triage_poc.ipynb
```
The notebook checks packages, Ollama models, Neo4j and raw data first and stops if something is
missing. It runs in about 9 minutes on a laptop with an RTX 4070 (8 GB), on a subset: 6 hikers,
8 IFRC topics, 3 painkillers, 9 test vignettes. It **clears the Neo4j graph** (Community edition has one database); rebuild the full
graph afterwards with `python src/m4_build_graph.py`.

## Results in one paragraph

With `qwen2.5:7b`, triage accuracy was 64 / 64 / 71% on 45 doctor-labelled vignettes and
84 / 69 / 73% on 49 Synthea cases (LLM alone / RAG / GraphRAG) — no significant differences.
Standard RAG answered "treat in the field" for overdose and sepsis; GraphRAG surfaced the most
personal drug-label warnings (9 of 11) and stayed far more robust than RAG with the 3B model.
