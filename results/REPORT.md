# Grounding a Small Offline LLM for Wilderness First-Aid Triage: Standard RAG vs GraphRAG

*Draft report — class project, proof of concept. Synthetic patients only; not medical advice.*

## 1. Question

> Does grounding a small offline LLM in a knowledge graph — built from the group's health
> records plus rules extracted from official drug labels and first-aid guidelines — improve
> triage accuracy and reduce dangerous under-triage, compared with the LLM alone or with
> standard vector-search RAG?

Setting: a group of hikers, days from a road, no internet and no doctor. Everything runs on a
laptop (Ollama `qwen2.5:7b` on an 8 GB GPU; a `qwen2.5:3b` run for comparison).

Each question is answered with one of three levels: `EVACUATE_NOW`, `SEEK_CARE_SOON`,
`TREAT_IN_FIELD`, plus reasons, cited sources and `medicine_notes` (kit medicines to avoid or
ask a doctor about).

## 2. Data (all free; no medical rules written by us)

| Source | Use |
|---|---|
| Synthea sample (112 synthetic patients, CSV) | health records of the hikers; visit types as one answer key |
| openFDA drug labels (7 first-aid-kit drugs) | *Do not use / Ask a doctor / Stop use* warnings |
| IFRC International First Aid Guidelines 2020 (PDF) | first-aid topics, warning signs and when to get help |
| Semigran et al. 2015, BMJ — 45 vignettes | doctor-labelled triage answer key |

## 3. Methods

Three methods answer the same questions, with the same model, the same system prompt and the
same answer format:

1. **LLM alone** — question + the person's health card.
2. **Standard RAG** — 249 passages (IFRC topics split into ~1,300-character chunks + drug-label
   sections) embedded with `nomic-embed-text`, stored in **Qdrant**; top-5 passages added to the prompt.
3. **GraphRAG** — a **Neo4j** knowledge graph:
   `Person → Condition / Medication / Allergen`,
   `KitDrug → (DO_NOT_USE_IF | ASK_DOCTOR_IF | STOP_USE_IF) → RuleTarget → MATCHES → record entry`,
   `Topic → Sign → NEEDS → Level` (with a vector index on signs).
   The LLM extracts warning signs from the story, fixed Cypher templates retrieve matching
   guideline rules and the person's drug warnings, and the LLM answers from numbered facts.

**Building the graph without writing rules ourselves.** The LLM extracted rules from the label
and guideline text; a rule was kept only if (1) its quotes are word-for-word in the source,
(2) the extracted sign/target matches its quote and (3) for IFRC, the quote states the level of
help. Kept: 127/131 drug rules (97%) and 185/266 IFRC rules (70%). Label terms were linked to
record terms by LLM proposals + embedding candidates, each confirmed by a yes/no LLM check
(116 links).

**Evaluation (fully automatic).**
- A. Semigran-45 (15 emergent / 15 non-emergent / 15 self-care), plain-language versions.
- B. Synthea: 49 conditions recorded ≥80% at one visit type; story written by a different model
  family (`gemma4`); emergency visit → `EVACUATE_NOW`, ordinary visit → not urgent. 3 stories
  that named the condition were dropped.
- C. Medicines: each of 6 hikers asks which of 4 painkillers they can take; answer key = label
  warnings that apply to them (from the graph — partly circular for GraphRAG).
- Metrics: accuracy, **under-triage** (emergency answered lower), over-triage, bootstrap 95% CI,
  exact McNemar test.

## 4. Results (full tables: `results/report.md`)

**Triage accuracy, qwen2.5:7b**

| Test set | LLM alone | RAG | GraphRAG |
|---|---|---|---|
| A. Semigran-45 | 64% [51–78] | 64% [51–78] | **71%** [58–84] |
| B. Synthea | **84%** [73–94] | 69% [55–82] | 73% [61–86] |

**Under-triage (emergencies answered below `EVACUATE_NOW`), qwen2.5:7b**

| Test set | LLM alone | RAG | GraphRAG |
|---|---|---|---|
| A. Semigran (15 emergencies) | 2 | **0** | 2 |
| B. Synthea (25 emergencies) | **2** | 9 | 7 |

No difference between methods is statistically significant (all McNemar p ≥ 0.06).

**Which emergencies were missed** matters more than the rate:
- RAG answered `TREAT_IN_FIELD` for **overdose and sepsis** — the most dangerous errors observed.
  GraphRAG and the LLM alone evacuated both.
- 4 of GraphRAG's 7 Synthea misses were **cuts (lacerations)** — "emergencies" in Synthea because
  they were treated in an emergency room, while the IFRC guideline GraphRAG retrieved says cuts
  can be treated with first aid. This is a conflict between answer keys, not clearly an unsafe answer.
- GraphRAG missed pneumonia and Rocky Mountain spotted fever in the doctor-labelled set.

**Small model (qwen2.5:3b).** Standard RAG collapsed (under-triage 87% on Semigran, 96% on
Synthea). GraphRAG roughly halved that (47%, 44%); the LLM alone was most accurate.

**Medicine warnings (test C).** Warned painkillers mentioned in `medicine_notes`:
7B — LLM alone 7/11, RAG 4/11, **GraphRAG 9/11**; 3B — 2/11, 6/11, **8/11** (GraphRAG with
0 wrong flags). The LLM alone sometimes gave invented reasons (e.g. "his liver condition" for a
hiker without liver disease).

## 5. Discussion

- On this small test, **grounding did not significantly improve triage accuracy** over a 7B model
  answering from memory; medical triage of common conditions seems to be well covered by the
  model's training.
- Grounding **did help where personal facts matter**: GraphRAG surfaced the most drug-label
  warnings for the specific person, and every claim can be traced to a quote.
- **Standard RAG can make things worse**: irrelevant passages (a long story pulls the search
  towards everyday words) led to dangerous under-triage, especially with the 3B model. Short,
  numbered graph facts were easier for a small model to use.
- **Most of the work was in building a trustworthy graph**, not in querying it. Each step needed
  an automatic check, and several "obvious" approaches failed (see `PLAN.md`, section 6).

## 6. Limitations

- Answer keys measure agreement with labels, not clinical truth; no expert review.
- Small test sets (45 / 49 / 6) → wide confidence intervals.
- Synthea labels reflect where care happened (emergency room vs doctor), not urgency on a trail;
  some labels don't fit their story (e.g. chronic heart failure labelled "not urgent").
- Semigran vignettes may be in the models' training data.
- Test C reuses the graph's links as answer key, including a known linking error
  (Luke's ibuprofen "do not use").
- IFRC extraction produced no `TREAT_IN_FIELD` rules, so GraphRAG has only "escalate" rules.
- Temperature 0 is not fully deterministic on a GPU; repeated runs can differ slightly.

## 7. Conclusion

A fully offline pipeline (Ollama + Qdrant + Neo4j) that builds its knowledge graph only from
published sources is feasible on a laptop. In this proof of concept, GraphRAG did not beat a
7B model on triage accuracy, but it gave the most complete personal medicine warnings with
checkable evidence and was far more robust than standard RAG with a small model.
