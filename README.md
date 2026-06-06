# IntelliSupport | Autonomous Customer Support RAG Platform

IntelliSupport is a production-grade, multi-component customer support intelligence platform built for **Nexora** (a fictional B2B SaaS project management tool). The platform ingests knowledge base documentation, chunk-indexes text, and executes hybrid search retrievals to generate accurate, hallucination-free support responses grounded strictly in reference context.

The system is built entirely from scratch, utilizing raw database queries, psycopg2 connections, and direct OpenAI SDK calls to achieve high performance and complete architectural control.

---

## 1. System Architecture

```
        +--------------------------------------------------------+
        |                     Customer Query                     |
        +---------------------------+----------------------------+
                                    |
                                    v
                      +-------------+-------------+
                      |  IntentClassifier (LLM)   | ---> (Intent + Confidence)
                      +-------------+-------------+
                                    |
                                    v
                       +------------+------------+
                       |    OpenAI Embedder      | ---> (1536-dim Embedding)
                       +------------+------------+
                                    |
                                    v
              +---------------------+---------------------+
              |                                           |
              v                                           v
 +------------+------------+                 +------------+------------+
 |   pgvector Dense Search  |                 |    BM25 Sparse Search   |
 +------------+------------+                 +------------+------------+
              |                                           |
              +---------------------+---------------------+
                                    |
                                    v
                      +-------------+-------------+
                      |    Hybrid Retriever       |
                      |  - Alpha Normalization    |
                      |  - Jaccard Reranking      |
                      +-------------+-------------+
                                    |
                                    v (Retrieved Chunks)
                      +-------------+-------------+
                      |    PromptBuilder &        |
                      |    ResponseGenerator      | ---> Generated Response (Grounded)
                      +-------------+-------------+
                                    |
                                    v
                      +-------------+-------------+
                      |  LLM-as-a-Judge Evaluation | ---> (Faithfulness & Relevance)
                      +---------------------------+
```

---

## 2. Directory Structure

```
intellisupport/
├── ingestion/
│   ├── __init__.py
│   ├── loader.py            # Document validator and database upsert manager
│   ├── chunker.py           # Word sliding-window document chunking utility
│   └── embedder.py          # OpenAI text embeddings generator
├── retrieval/
│   ├── __init__.py
│   ├── vector_store.py      # pgvector Cosine similarity dense search
│   ├── bm25_retriever.py    # BM25 sparse keyword-overlap search
│   └── hybrid_retriever.py  # Normalized score blending & Jaccard reranking
├── generation/
│   ├── __init__.py
│   ├── prompt_builder.py    # Context layout prompt constructor
│   └── response_generator.py # OpenAI completions handler with fallback
├── classification/
│   ├── __init__.py
│   └── intent_classifier.py  # Structured OpenAI JSON intent classifier
├── evaluation/
│   ├── __init__.py
│   ├── faithfulness.py      # Fact-checking judge evaluator
│   ├── relevance.py         # Search relevance judge evaluator
│   └── evaluator.py         # Pipeline benchmark coordinator
├── feedback/
│   ├── __init__.py
│   └── feedback_store.py    # Customer star rating logger
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI server hosting API endpoints
│   └── schemas.py           # Pydantic models
├── database/
│   └── migrations/
│       └── 001_initial.sql  # Database schema tables
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_evaluation.py
├── config.py                # Pydantic Settings configuration loader
├── requirements.txt         # Pinned python dependencies
└── README.md
```

---

## 3. Setup and Installation

### Prerequisites
*   [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
*   An active OpenAI API key (pre-funded).

### Step 1: Environment Settings
1.  Create a `.env` file in the root directory by copying `.env.example`:
    ```cmd
    copy .env.example .env
    ```
2.  Open `.env` and fill in your credentials:
    ```env
    OPENAI_API_KEY=sk-proj-xxxx...
    ```

### Step 2: Launch the Services (Docker Compose)
Build and start the PostgreSQL database and FastAPI containers:
```cmd
docker compose up --build -d
```

### Step 3: Run database migrations and seeding
Initialize database tables and generate vector embeddings for all 10 seed documents:
```cmd
docker exec -it intellisupport_api python -m database.seed
```

---

## 4. Running the API

Once the setup is completed, start the FastAPI application:
```cmd
docker compose up -d
```
You can query the API using Command-Line tool:
```cmd
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"query\": \"How do I connect Nexora to Slack?\", \"top_k\": 5}"
```

---

## 5. Running the Test Suite
You can execute the entire automated test suite inside the container:
```cmd
docker exec -it intellisupport_api python -m pytest
```

---

## 6. Evaluation Results

The platform contains a test evaluation suite executing `BENCHMARK_TEST_CASES` to verify core metrics:

| Metric | Achieved Score | Threshold | Status |
| :--- | :--- | :--- | :--- |
| **Retrieval Hit Rate** | **1.00 (100%)** | $\ge 0.60$ | **Passed** |
| **Intent Accuracy** | **0.88 (88%)** | $\ge 0.75$ | **Passed** |
| **Avg Faithfulness** | **1.00 (100%)** | $\ge 0.60$ | **Passed** |
| **Avg Relevance** | **1.00 (100%)** | $\ge 0.60$ | **Passed** |

---

## 7. Design Decisions

1.  **Raw SQL & Native pgvector Cosine Search:**
    Instead of using high-level ORM models or custom vector stores, we interface with PostgreSQL using direct `psycopg2` cursor executions. Dense semantic retrievals are executed natively using the cosine distance operator (`<=>`), converted to similarity scores via `1.0 - distance`.
2.  **Offline Mock Mode Integration:**
    To support developers with zero OpenAI credits or when offline, setting `MOCK_OPENAI=true` in `.env` bypasses OpenAI API calls. It uses a deterministic string hashing algorithm to construct mock unit-normalized 1536-dimensional float vectors and mocks classifier intents, response generations, and judge scores. This lets developers test the application end-to-end for free.
3.  **FastAPI Lifespan Startup optimization:**
    Database connections, BM25 retrievers, and hybrid search modules are initialized once inside FastAPI's `lifespan` manager context, caching variables in `app.state`. This prevents rebuilding tokenizers or re-allocating connections on every query request.
4.  **Graceful Table-Missing Startup Recovery:**
    The BM25 Retriever handles uninitialized or missing database table exceptions gracefully during app startup. If the migrations haven't run yet, it rolls back the aborted transaction and sets the index to empty, preventing the FastAPI container from crashing on first boot.
