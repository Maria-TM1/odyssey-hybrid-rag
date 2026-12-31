# Auditable Hybrid RAG · *The Odyssey*

**Hierarchical hybrid retrieval (dense + lexical, RRF) over Qdrant for controlled, traceable text generation.**
Master's thesis in Artificial Intelligence · UDIT · 2026 · Grade 8.5/10 · [Featured by UDIT ↗](https://www.udit.es/puede-una-inteligencia-artificial-introducir-nuevos-personajes-en-la-odisea-sin-traicionar-a-homero/)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C)
![FastEmbed](https://img.shields.io/badge/Embeddings-FastEmbed-0f8f82)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Llama%203.3%2070B%20%C2%B7%20Groq-F55036)

> 🇪🇸 **Resumen:** sistema RAG auditable que recupera pasajes de *La Odisea* con búsqueda híbrida jerárquica (canto → fragmento) sobre Qdrant, para generar nuevos personajes sin romper la coherencia de la obra. Validación estadística sobre 108 historias generadas.

---

## The problem

LLMs write fluent text but have no controlled access to a source, so they can contradict it. The goal: **introduce new characters into a classic work without altering its events, relationships, chronology or ending**, and make every generation **traceable** to the passages it was grounded on.

## Architecture

```mermaid
flowchart LR
    A[Narrative request] --> B[Canto selection<br/>24 canto profiles]
    B --> C[Passage retrieval<br/>within selected cantos]
    C --> D[Context builder<br/>traceable IDs]
    D --> E[LLM generation<br/>Llama 3.3 70B · Groq]
    E --> F[Automatic review<br/>+ rubric evaluation]
    subgraph Hybrid retrieval
      B
      C
    end
    Q[(Qdrant<br/>dense vectors)] -.-> B & C
    S[(SQLite FTS5<br/>lexical index)] -.-> B & C
```

| Component | Choice |
|---|---|
| Corpus | Spanish edition of *The Odyssey* · 24 cantos · **388 retrievable passages** with provenance metadata |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` via **FastEmbed** · 384-d · cosine |
| Vector DB | **Qdrant** (Docker or local mode) |
| Lexical search | SQLite **FTS5** |
| Fusion | Weighted **Reciprocal Rank Fusion** (passages: 0.25 dense / 0.75 lexical · cantos: 0.35 / 0.65) |
| Retrieval strategy | **Hierarchical**: top-5 cantos → 3 passages per canto → top-8 |
| Generator | Llama 3.3 70B through the Groq API |

## Results

**Retrieval** — evaluated on two separate sets of 24 control queries.

*Development set* (used to tune the weights and design the hierarchy):

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| Dense only | 0.375 | 0.583 | 0.625 | 0.501 |
| Lexical only | 0.625 | 0.875 | 0.917 | 0.738 |
| Flat hybrid (RRF) | 0.458 | 0.708 | 0.750 | 0.584 |
| **Hierarchical hybrid** | **0.750** | **0.958** | **1.000** | **0.858** |

*Independent validation set* (new queries, not used during tuning) — final hierarchical retriever:

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| **Hierarchical hybrid (final)** | **1.000** | **1.000** | **1.000** | **1.000** |

Proper names and places carry a strong lexical signal in this corpus, which is why lexical weight dominates and why selecting the canto first removes most errors.

**Generation** — 108 stories (12 scenarios × 3 configurations × 3 seeds), scored using a common automated 1–5 rubric (canonical coherence, scenario compliance, narrative integration, temporal knowledge control and literary quality; higher is better):

- Friedman test over 36 complete blocks: χ² = 8.07, **p = 0.018**, Kendall's W = 0.11
- Recorded mean scores: Base **4.6833**, RAG **4.5222**, RAG + revision **4.5944** (36 stories per configuration).
- Wilcoxon with Holm correction: **Base scored higher than RAG** (adjusted p = 0.0267). Neither Base vs. RAG + revision (p = 0.0737) nor RAG vs. RAG + revision (p = 0.2702) reached the 0.05 threshold.

The recorded generation results therefore do not support claiming that RAG improved overall narrative scores. The judge was automated and the effect size was small; this does not replace expert human evaluation. The original evaluation's recorded overall scores are retained, including two that differ from their component-score mean.

**Complementary exploratory evaluation** — LudicMetrics, 12 stories: mean LPI 0.4374 and mean PCV 136.75; this separate metric sample does not establish a comparative benefit across configurations.

**Honest limitation:** perfect retrieval on control queries does not mean full coverage in real multi-canto scenarios — mean recall of target cantos during generation was **0.679**. Retrieval improves contextual traceability; narrative fidelity still needs explicit constraints and separate evaluation.

## What's in this repository

This research showcase includes the retrieval, generation and evaluation code recovered from the original thesis experiment:

```
src/
  embedding_backends.py     FastEmbed backend (+ offline hashing backend for tests)
  qdrant_index.py           Passage indexing in Qdrant
  qdrant_index_cantos.py    Canto-profile indexing
  retriever.py              Flat hybrid retriever (dense + FTS5 + RRF)
  hierarchical_retriever.py Canto → passage hierarchical retriever
  benchmark_*.py            Hit@k / MRR evaluation
  build_generation_prompts.py  Construct baseline, RAG and revision prompts
  prepare_full_generation_108.py  Prepare the experimental matrix
  generate_stories_groq_rate_safe.py  Generation with resumption and rate handling
  *_ludicmetrics_*.py       Complementary evaluation workflow
scripts/                    Index validation, rubric scoring and statistical analysis
tests/                      Offline regression checks
config/                     Retrieval configurations used in the experiments
results/                    Retrieval metrics + historical generation evaluation CSVs
docker-compose.yml          Qdrant service
```

The original corpus, scenario sheets, populated prompts, generated stories, evaluator comments, credentials and external LudicMetrics library are not distributed. Generic prompt-building and rubric logic are included in the recovered scripts. Complete end-to-end generation requires the original authorized inputs and API access; statistical reproduction and offline tests do not.

## Reproduce the statistical analysis

From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/03_generar_estadisticas_y_tablas.py --input results/generation/evaluation_scores_108.csv --output-dir outputs/recomputed_stats
python -m unittest discover -s tests -v
```

See [the evaluation data notes](results/generation/README.md) for provenance, limitations and the historical data exclusions. All four original statistical tables reproduced from the published score projection (SciPy 1.17.0); five offline tests passed. No external API or full generation run was performed for this recovery.

## Tech stack

Python · Qdrant · FastEmbed · SQLite FTS5 · NumPy · pandas · Docker · Groq API · non-parametric statistics (Friedman, Wilcoxon-Holm)

---

**María Tocado Murillo** · Applied AI & Data Scientist · [LinkedIn](https://www.linkedin.com/in/mar%C3%ADa-tocado-murillo/)

© 2026 María Tocado Murillo. All rights reserved — see [LICENSE](LICENSE).
