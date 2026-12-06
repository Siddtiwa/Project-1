# Retrieval-Augmented Generation (RAG) System

A document-question-answering application built with Python, FastAPI,
Streamlit, dense retrieval, BM25, Reciprocal Rank Fusion (RRF), and
cross-encoder reranking.

This repository contains two separate areas of work:

1.  **QASPER retrieval experiments** --- experiments on a research-paper
    question-answering dataset.
2.  **ISO/IEC 27001:2022 RAG application** --- a working application for
    querying an ingested standards document.

The benchmark experiments and application evaluation are separate. Their
metrics must not be combined.

> **Implementation status:** This README documents only features
> currently confirmed. Guardrails are incomplete. Observability and
> Dockerization have not been implemented. This is not presented as a
> production-ready system.

## Contents

-   [Project goals](#project-goals)
-   [Architecture](#architecture)
-   [Implemented workflow](#implemented-workflow)
-   [Retrieval methods](#retrieval-methods)
-   [QASPER experiments](#qasper-experiments)
-   [Application evaluation](#application-evaluation)
-   [Repository structure](#repository-structure)
-   [Technology](#technology)
-   [Run locally](#run-locally)
-   [Limitations](#limitations)
-   [Planned improvements](#planned-improvements)

## Project goals

The project explores and implements the main stages of a RAG workflow:

-   Parse and ingest a document.
-   Split extracted text into passages.
-   Generate embeddings and index passages.
-   Retrieve relevant passages using semantic and lexical signals.
-   Combine rankings and rerank candidates.
-   Generate answers using retrieved context.
-   Evaluate retrieval and answer quality.

## Architecture

The application has a Streamlit user interface and a FastAPI backend.

``` text
                 User
                  |
                  v
             Streamlit UI
                  |
                  v
              FastAPI
                  |
          +-------+--------+
          |                |
          v                v
    Document ingestion   User query
          |                |
          v                v
    Parsing/chunking    Hybrid retrieval
          |                |
          v                v
       Embeddings       Dense + BM25
          |                |
          v                v
      Vector index      RRF fusion
                           |
                           v
                    Candidate passages
                           |
                           v
                    Cross-encoder
                      reranking
                           |
                           v
                    Retrieved context
                           |
                           v
                    Answer generation
                           |
                           v
                     Response to UI
```

This is a high-level application workflow, not a deployment diagram. It
does not imply Docker, distributed infrastructure, monitoring, or
production deployment.

## Implemented workflow

### 1. Document ingestion, parsing, and chunking

The application accepts a document, parses its content, and divides the
extracted text into passages suitable for retrieval. Parsing and
chunking are separated into service modules.

### 2. Embeddings and vector indexing

Passages are converted into embeddings and stored in the application's
vector store for semantic retrieval. `BAAI/bge-small-en-v1.5` was used
in the recorded retrieval experiments; check the current application
configuration for the exact configured model.

### 3. Hybrid retrieval

The query workflow uses two retrieval signals:

-   **Dense retrieval:** semantic similarity between query and passage
    embeddings.
-   **BM25 retrieval:** lexical term matching.

The rankings are combined using **Reciprocal Rank Fusion (RRF)**.

### 4. Cross-encoder reranking

Candidate passages are scored using a cross-encoder and reordered before
answer generation. The QASPER experiments used
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Verify the current application
configuration for its exact reranker.

### 5. Answer generation

Retrieved passages are supplied as context to an LLM to generate an
answer. The system is intended to ground answers in document content,
but the guardrail implementation is incomplete. It is not a guarantee
that unsupported answers are always detected or blocked.

## Retrieval methods

  -----------------------------------------------------------------------
  Method                              Purpose
  ----------------------------------- -----------------------------------
  Dense retrieval                     Semantic passage retrieval using
                                      embeddings

  BM25                                Lexical retrieval

  Hybrid retrieval                    Combines dense and BM25 rankings

  RRF                                 Fuses ranked result lists

  Cross-encoder reranking             Reorders candidates using
                                      query-passage relevance
  -----------------------------------------------------------------------

## QASPER experiments

QASPER was used as a research-paper question-answering benchmark. Its
questions are associated with research papers and relevant passage
identifiers. The experiments used paragraph-level passages with paper
and section metadata, unlike the ISO standards application, which parses
and chunks its source document during ingestion.

### Experimental setup

Recorded QASPER experiments used:

-   Embeddings: `BAAI/bge-small-en-v1.5`
-   Vector database: Qdrant
-   Lexical retrieval: BM25
-   Rank fusion: Reciprocal Rank Fusion
-   Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

### Recorded results

These results come from distinct experiment configurations. They should
not be interpreted as one controlled comparison.

**Paper-scoped retrieval: dense vs. hybrid**

  Metric           Dense   Hybrid (BM25 + BGE + RRF)
  ------------- -------- ---------------------------
  Recall@5        51.02%                      50.21%
  Recall@10       69.62%                      68.46%
  Recall@20       86.41%                      85.95%
  Precision@5     16.90%                      16.09%
  MRR@20          45.28%                      45.19%

**Paper-scoped dense retrieval with reranking**

  Metric        Recorded result
  ----------- -----------------
  Recall@5               56.02%
  Recall@10              72.61%
  MRR@20                 49.52%

**Separate global hybrid + reranking run**

  Metric              Recorded result
  ----------------- -----------------
  Recall@5                     13.57%
  Recall@10                    17.16%
  Recall@20                    20.00%
  Precision@5                   4.36%
  MRR@20                       12.60%
  Average latency       0.755 seconds

The global run used a different retrieval scope from the paper-scoped
experiments. Its results are therefore reported separately.

## Application evaluation

The ISO/IEC 27001:2022 application was evaluated using a 30-question
dataset and RAGAS metrics:

-   **Faithfulness:** whether the answer is supported by retrieved
    context.
-   **Answer relevancy:** whether the answer addresses the question.
-   **Context precision:** whether retrieved passages are relevant.
-   **Context recall:** whether retrieved context contains the
    information needed to answer.

The recorded evaluation used Groq with `openai/gpt-oss-120b` as the
judge model and `BAAI/bge-small-en-v1.5` for evaluator embeddings.

### Evaluation status

The evaluation is incomplete. Some metric values are missing because the
judge API reached its token-per-day rate limit. Partial averages must
not be presented as final project scores. The evaluation files were
recorded under `app/evaluation/`; rerun missing evaluations and verify
all expected rows before publishing aggregate metrics.

## Repository structure

This is the structure recorded during development. Verify it against the
final repository before publishing.

``` text
project-1/
├── app/
│   ├── core/
│   │   ├── embeddings.py
│   │   └── vector_store.py
│   ├── routes/
│   │   ├── documents.py
│   │   └── query.py
│   ├── schemas/
│   │   └── query.py
│   ├── services/
│   │   ├── chunker.py
│   │   ├── generation.py
│   │   ├── ingestion.py
│   │   ├── parser.py
│   │   └── retrieval.py
│   ├── evaluation/
│   │   ├── eval_dataset_populated.json
│   │   ├── evaluate_rag.py
│   │   └── ragas_results.csv
│   ├── config.py
│   ├── main.py
│   └── frontend.py
├── requirements.txt
├── setup.py
└── README.md
```

Do not commit virtual environments, API keys, `.env` files, generated
vector database files, or private source documents.

## Technology

The following technologies were used in the project or its recorded
experiments. Check `requirements.txt` and the current configuration for
exact versions and settings.

  -----------------------------------------------------------------------
  Component                           Technology
  ----------------------------------- -----------------------------------
  Language                            Python

  Backend                             FastAPI

  Frontend                            Streamlit

  Embeddings                          BGE small
                                      (`BAAI/bge-small-en-v1.5`) in
                                      recorded experiments

  Lexical retrieval                   BM25

  Rank fusion                         Reciprocal Rank Fusion

  Reranking                           Cross-encoder

  Vector database                     Qdrant in QASPER experiments;
                                      verify application configuration

  LLM API                             Groq in the recorded workflow

  Evaluation                          RAGAS
  -----------------------------------------------------------------------

## Run locally

The application was developed to run locally. Confirm the exact
commands, environment variables, routes, and ports against the current
repository.

### Prerequisites

-   Python
-   Git
-   A Groq API key if the configured generation model uses Groq

### Setup

``` bash
git clone <your-repository-url>
cd <repository-directory>

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Configure the environment variables required by `app/config.py` in a
local `.env` file or your shell. Do not commit credentials.

### Start the application

The project has a FastAPI entry point in `app/main.py` and a Streamlit
frontend in `app/frontend.py`. If these module paths match the final
code, the typical commands are:

``` bash
uvicorn app.main:app --reload
```

``` bash
streamlit run app/frontend.py
```

Run the backend and frontend in separate terminals. Use the actual
configured ports and settings from the repository.

## Limitations

This is a working RAG application and an experimentation project, not a
fully production-hardened platform.

-   **Guardrails are incomplete.** The application does not yet have a
    complete, systematically tested set of protections for unsupported
    questions, prompt injection, unsafe or irrelevant input, and
    unreliable retrieved evidence.
-   **Observability is not implemented.** No completed end-to-end
    tracing, structured monitoring, or production metrics pipeline is
    claimed.
-   **Dockerization is not implemented.** The documented setup is local;
    no Docker deployment workflow is claimed.
-   **Evaluation is incomplete.** The recorded RAGAS run has missing
    metric values, so final aggregate scores are not available.
-   **Retrieval has known weaknesses.** Q17 and Q20 in the recorded
    evaluation set and duplicate retrieved passages were identified for
    further investigation.
-   **Some configuration details require verification.** Exact model
    identifiers, API routes, ports, and vector-store settings should be
    taken from the final code.

## Planned improvements

These are future tasks, not implemented features:

1.  Complete and test guardrails, including evidence sufficiency and
    behavior when the answer is absent from the source.
2.  Investigate duplicate passages and weak retrieval cases.
3.  Finish the RAGAS evaluation and publish complete, reproducible
    results.
4.  Add observability for request flow, retrieval, reranking,
    generation, latency, and errors.
5.  Add Docker support once the local application and configuration are
    stable.

------------------------------------------------------------------------

## Project status

The project demonstrates document ingestion, hybrid retrieval,
reranking, and LLM-based answer generation, alongside separate retrieval
experiments on QASPER. The remaining work is to strengthen reliability,
complete guardrails, finish evaluation, and add operational visibility
and deployment support.
