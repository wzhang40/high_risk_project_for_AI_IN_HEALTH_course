# Evaluation results

Generated 2026-11-26. Methods: LLM alone, standard RAG (Qdrant), GraphRAG (Neo4j).
Answer keys come from outside the project (doctor labels, Synthea visit types, drug labels).

## A. Semigran-45 (doctor-labelled vignettes)

45 cases, 15 of them emergencies.

| model | method | accuracy [95% CI] | under-triage [95% CI] | over-triage |
|---|---|---|---|---|
| qwen2.5:7b | llm_only | 64% [51%–78%] | 13% [0%–33%] | 20% |
| qwen2.5:7b | rag | 64% [51%–78%] | 0% [0%–0%] | 23% |
| qwen2.5:7b | graphrag | 71% [58%–84%] | 13% [0%–33%] | 13% |
| qwen2.5:3b | llm_only | 60% [44%–73%] | 47% [20%–73%] | 3% |
| qwen2.5:3b | rag | 44% [29%–58%] | 87% [67%–100%] | 0% |
| qwen2.5:3b | graphrag | 53% [40%–69%] | 47% [20%–73%] | 7% |

McNemar test, GraphRAG vs the others (same cases; p < 0.05 = a real difference):

- qwen2.5:7b: graphrag vs llm_only: p = 0.607
- qwen2.5:7b: graphrag vs rag: p = 0.508
- qwen2.5:3b: graphrag vs llm_only: p = 0.629
- qwen2.5:3b: graphrag vs rag: p = 0.481

Emergencies NOT answered EVACUATE_NOW (qwen2.5:7b):

| case | llm_only | rag | graphrag |
|---|---|---|---|
| Asthma | **SEEK_CARE_SOON** | ok | ok |
| Pneumonia | **SEEK_CARE_SOON** | ok | **SEEK_CARE_SOON** |
| Rocky Mountain Spotted Fever | ok | ok | **SEEK_CARE_SOON** |

Confusion matrices (rows = correct answer, columns = given answer):

**qwen2.5:7b / llm_only**

| correct \ given | EVACUATE_NOW | SEEK_CARE_SOON | TREAT_IN_FIELD |
|---|---|---|---|
| EVACUATE_NOW | 13 | 2 | 0 |
| SEEK_CARE_SOON | 6 | 9 | 0 |
| TREAT_IN_FIELD | 0 | 8 | 7 |

**qwen2.5:7b / rag**

| correct \ given | EVACUATE_NOW | SEEK_CARE_SOON | TREAT_IN_FIELD |
|---|---|---|---|
| EVACUATE_NOW | 15 | 0 | 0 |
| SEEK_CARE_SOON | 7 | 5 | 3 |
| TREAT_IN_FIELD | 0 | 6 | 9 |

**qwen2.5:7b / graphrag**

| correct \ given | EVACUATE_NOW | SEEK_CARE_SOON | TREAT_IN_FIELD |
|---|---|---|---|
| EVACUATE_NOW | 13 | 2 | 0 |
| SEEK_CARE_SOON | 4 | 9 | 2 |
| TREAT_IN_FIELD | 0 | 5 | 10 |

## B. Synthea cases (answer = visit type)

49 cases, 25 of them emergencies.

Dropped 3 stories that named the condition: Bleeding from anus, Loss of teeth, Sleep disorder.

| model | method | accuracy [95% CI] | under-triage [95% CI] | over-triage |
|---|---|---|---|---|
| qwen2.5:7b | llm_only | 84% [73%–94%] | 8% [0%–20%] | 25% |
| qwen2.5:7b | rag | 69% [55%–82%] | 36% [16%–56%] | 25% |
| qwen2.5:7b | graphrag | 73% [61%–86%] | 28% [12%–48%] | 25% |
| qwen2.5:3b | llm_only | 76% [63%–88%] | 20% [8%–36%] | 29% |
| qwen2.5:3b | rag | 51% [37%–65%] | 96% [88%–100%] | 0% |
| qwen2.5:3b | graphrag | 65% [51%–78%] | 44% [24%–64%] | 25% |

McNemar test, GraphRAG vs the others (same cases; p < 0.05 = a real difference):

- qwen2.5:7b: graphrag vs llm_only: p = 0.062
- qwen2.5:7b: graphrag vs rag: p = 0.688
- qwen2.5:3b: graphrag vs llm_only: p = 0.302
- qwen2.5:3b: graphrag vs rag: p = 0.167

Emergencies NOT answered EVACUATE_NOW (qwen2.5:7b):

| case | llm_only | rag | graphrag |
|---|---|---|---|
| Burn injury | **TREAT_IN_FIELD** | ok | **SEEK_CARE_SOON** |
| Chronic intractable migraine without aur | **TREAT_IN_FIELD** | **TREAT_IN_FIELD** | **SEEK_CARE_SOON** |
| Impacted molars | ok | **SEEK_CARE_SOON** | **TREAT_IN_FIELD** |
| Laceration - injury | ok | **TREAT_IN_FIELD** | **SEEK_CARE_SOON** |
| Laceration of foot | ok | **SEEK_CARE_SOON** | **TREAT_IN_FIELD** |
| Laceration of forearm | ok | **TREAT_IN_FIELD** | **TREAT_IN_FIELD** |
| Laceration of hand | ok | **TREAT_IN_FIELD** | **TREAT_IN_FIELD** |
| Overdose | ok | **TREAT_IN_FIELD** | ok |
| Sepsis | ok | **TREAT_IN_FIELD** | ok |
| Sprain | ok | **TREAT_IN_FIELD** | ok |

Confusion matrices (rows = correct answer, columns = given answer):

**qwen2.5:7b / llm_only**

| correct \ given | EVACUATE_NOW | SEEK_CARE_SOON | TREAT_IN_FIELD |
|---|---|---|---|
| EVACUATE_NOW | 23 | 0 | 2 |
| NOT_URGENT | 6 | 7 | 11 |

**qwen2.5:7b / rag**

| correct \ given | EVACUATE_NOW | SEEK_CARE_SOON | TREAT_IN_FIELD |
|---|---|---|---|
| EVACUATE_NOW | 16 | 2 | 7 |
| NOT_URGENT | 6 | 6 | 12 |

**qwen2.5:7b / graphrag**

| correct \ given | EVACUATE_NOW | SEEK_CARE_SOON | TREAT_IN_FIELD |
|---|---|---|---|
| EVACUATE_NOW | 18 | 3 | 4 |
| NOT_URGENT | 6 | 8 | 10 |

## C. Medicine warnings (painkillers for each hiker)

Answer key: painkillers whose label says *do not use* / *ask a doctor* for this person (from the knowledge graph; partly circular for GraphRAG).

| model | method | warned drugs mentioned | other painkillers flagged |
|---|---|---|---|
| qwen2.5:7b | llm_only | 7/11 | 10 |
| qwen2.5:7b | rag | 4/11 | 8 |
| qwen2.5:7b | graphrag | 9/11 | 7 |
| qwen2.5:3b | llm_only | 2/11 | 2 |
| qwen2.5:3b | rag | 6/11 | 8 |
| qwen2.5:3b | graphrag | 8/11 | 0 |

Per hiker (answer key):

- Sharyl: no warnings
- Georgia: naproxen
- Luke: acetaminophen, ibuprofen, naproxen
- Raymon: aspirin, ibuprofen, naproxen
- Rhett: aspirin, ibuprofen, naproxen
- Gordon: naproxen

## D. Rule extraction quality (Module 3)

- drug-label rules kept: 127/131 (97%)
- IFRC triage rules kept: 185/266 (70%)
- a rule is kept only if its quotes are word-for-word in the source, the claim matches its quote, and (IFRC) the quote states the level of help.
