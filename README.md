# Enterprise Technical Knowledge Assistant

## Avathon AI/ML Challenge

This project is built for the **Avathon Senior AI Engineer hiring challenge** using:

- **Scenario S2:** Gen AI for Enterprise Documents
- **Track D:** RAG / LLM Knowledge Systems
- **Dataset:** NVIDIA `TechQA-RAG-Eval`
- **Modality:** Text only
- **UI:** Streamlit conversational chatbot
- **Orchestration:** LangChain + LangGraph
- **Vector DB:** Qdrant
- **Retrieval:** BGE ONNX dense search with fixed v1 chunks at 384/64 and reranking disabled
- **LLM gateway:** LiteLLM Proxy
- **Generation:** Gemini 3.5 Flash-Lite primary, Groq-hosted Qwen 3.8 27B fallback for retryable interactive failures
- **Semantic cache:** Valkey, with authorization and version scoping
- **Conversation storage:** PostgreSQL
- **Deployment:** Docker / Docker Compose

The goal is to build a simple, robust, measurable, and production-minded RAG system for enterprise technical support documentation.

### Current implementation status

Documentation synchronized on **2026-12-14**. Full-corpus indexing, development retrieval, the two reranker comparisons, and all 100 held-out answerable retrieval queries are complete. See the [final retrieval decision](#final-retrieval-decision-2026-12-14) and [held-out results](#held-out-dense-retrieval-results).

The Streamlit demo answers standalone questions using the frozen dense Qdrant collection and the LiteLLM gateway. Each displayed claim includes a source number, and the Sources panel shows its document filename and the verified excerpt. The app abstains when the evidence is insufficient or citations fail validation. Gateway failures are reported separately. Caching, persistent conversations, and Langfuse instrumentation remain planned.

#### Run the local answer demo

Install Docker Engine with Compose and make the pinned BGE ONNX weights, tokenizer, index metadata, and 98,241-point Qdrant collection available as described below. Copy `.env.example` to `.env` for a fresh setup. Set a URL-safe PostgreSQL password, a locally generated `LITELLM_MASTER_KEY` beginning with `sk-`, a stable random `LITELLM_SALT_KEY`, and a Google AI Studio `GEMINI_API_KEY` with access to Gemini 3.5 Flash-Lite. Use a free-tier project if you want to avoid provider charges.

Start the gateway and its database.

```bash
docker compose up -d --wait --wait-timeout 1200 qdrant llm-gateway
```

Open [the local LiteLLM admin UI](http://localhost:4000/ui), sign in with the master key, and create a virtual key restricted to `support-primary` and `support-fallback`. Store that virtual key as `LITELLM_API_KEY` in `.env`. For an existing installation, edit the existing application key to grant those two model aliases. Streamlit uses this virtual key for both providers.

On first startup, LiteLLM applies its database migrations before serving requests. The readiness check gives that process time to finish. Streamlit waits for the gateway to become healthy.

For an existing database with completed migrations on the same pinned LiteLLM image, setting `LITELLM_DISABLE_SCHEMA_UPDATE=true` in `.env` avoids repeating migrations at each startup. Keep migrations enabled for a new database or image upgrade until the required migrations complete.

```bash
docker compose up -d --build rag-app
```

Open [Streamlit](http://localhost:8501). Questions and retrieved passage text are sent to the configured generation provider. Citation checks confirm that quoted excerpts are present in the supplied documents. Semantic faithfulness and abstention accuracy require separate evaluation.

#### Historical local generator experiments

The demo uses Gemini for generation. The local Qwen generators were retired after the tests below. BGE ONNX and Qdrant still handle retrieval locally.

The CPU run used four llama.cpp threads and one request slot. Qdrant, LiteLLM, and llama.cpp were active, and the Streamlit test ran with a warmed BGE encoder. Times cover the Streamlit submission through retrieval, generation, and rendering. Docker memory is the sampled container usage. Streamlit memory is the test process RSS, including its BGE encoder.

| Question | Qwen outcome | Response time | Peak llama.cpp memory | Peak Streamlit RSS |
|---|---|---:|---:|---:|
| TechQA question about `nco_confpack -export` | Abstained despite available evidence | 41.8 s | 603.4 MiB | 556.1 MiB |
| Out-of-scope banana bread question | Correctly abstained with zero citations | 39.9 s | 607.7 MiB | 544.8 MiB |

Both requests returned HTTP 200 through the experimental route. The cited-answer case failed again after simplifying the prompt, even though the top retrieved passage from `swg21672071.txt` contained the cause. The report is saved in `results/local-generation/qwen35-08b-smoke.json`.

#### Qwen3.5-2B comparison

The 2B Q4_K_M [weights](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf) loaded with the 0.8B server stopped. Windows reported 1,159 MiB available after model load. The same retrieval settings, generator prompt, and two evaluation questions were used.

| Model | Cited-answer question | Abstention question | Sampled peak llama.cpp RAM, cited / abstention |
|---|---|---|---:|
| 0.8B Q4_K_M | Incorrect abstention, 41.8 s | Correct abstention, 39.9 s | 603.4 / 607.7 MiB |
| 2B Q4_K_M | Correct answer with a verified citation to `swg21672071.txt`, 198.0 s | Gateway request timed out, 382.1 s through Streamlit | 1,248.3 / 1,233.9 MiB |

The 2B run used a 360-second generation deadline after the original 120-second attempt timed out. Times include retrieval and rendering, so the end-to-end time can exceed that deadline. The 2B abstention case produced a service error and has no scored abstention outcome. The lowest observed available Windows RAM was 213.3 MiB with 2B versus 848.2 MiB with 0.8B. Streamlit plus the BGE encoder peaked at 540.4 MiB RSS in the 2B run and 556.1 MiB in the 0.8B run.

The two reports are saved under `results/local-generation/` as `qwen35-08b-smoke.json` and `qwen35-2b-smoke-timeout-360s.json`.

The pinned Python version is 3.11. `requirements.txt` now pins Streamlit and the RAGAS 0.4.3 evaluation stack, including the compatible pre-1.0 LangChain and Pydantic versions required by that RAGAS release. Later phases will pin their added retrieval and application packages. For a local run without Docker, install that manifest and run `python -m streamlit run app/streamlit_app.py`.

Prepare the dataset from the pinned NVIDIA revision with either the local Python environment or the application image:

```bash
python -m scripts.data_preparation.prepare_dataset
# or: docker compose run --rm rag-app python -m scripts.data_preparation.prepare_dataset
python -m unittest discover -s tests
```

The first command downloads `corpus.zip` and `train.json` into ignored `data/raw/techqa/`, safely extracts the archive into `data/raw/techqa/extracted/<corpus-version>/`, writes canonical UTF-8 documents into `data/processed/techqa/documents/<corpus-version>/`, and prints actual audit counts. It needs network access to Hugging Face on the first run. To inspect already downloaded files offline, pass `--skip-download`.

Phase 2 creates:

- `corpus_manifest.jsonl`: source paths, checksums, encoding, title/section metadata, size, version, duplicate status, and canonical paths
- `qa_manifest.jsonl`: evaluation questions and labels with resolved source IDs, provenance hashes, blocking issues, and non-blocking audit flags
- `splits.json`: frozen development and held-out IDs
- `evaluation/*.jsonl`: materialized answerable and unanswerable development/test records
- `inspection_report.json`: source hashes/sizes, schema profile, data-quality counts, corpus coverage, collisions, and leakage checks

The split targets are 100 answerable development questions, 100 held-out answerable questions, and 20 unanswerable questions in each group; shared source documents and near-duplicate questions stay together, so actual counts may differ. The script rejects a held-out answerable target below the challenge minimum of 20 and fails if development/test IDs, evidence documents, or question fingerprints overlap. Inspect `inspection_report.json` and resolve missing or disputed sources before treating the benchmark as frozen. Only the versioned canonical source documents are intended for indexing. QA answers and gold context text stay outside that directory.

Run `python -m scripts.data_preparation.show_qa_examples` after preparation to preview records `TRAIN_Q000`, `TRAIN_Q001`, and `TRAIN_Q002` with their answerability labels and a short gold-context excerpt. These previews are for human inspection only. If raw files already exist, the preparation script reuses them and records their SHA-256 hashes; verify their provenance before claiming a pinned dataset run.

Dense batch entry points are `scripts.indexing.build_embeddings` and `scripts.indexing.index_qdrant` (see Phase 4 below). The combined `scripts.indexing.ingest` entry point and BM25 remain planned. Phase-3 chunk generation is available below. Initial TechQA preparation remains a separate batch command without a task broker.

---

## Why This Dataset?

The project uses the NVIDIA TechQA-RAG-Eval dataset because it provides the core ingredients needed for rigorous RAG evaluation:

- a separate `corpus.zip` archive containing raw technical-note files
- technical support questions
- ground-truth answers
- supporting text contexts
- `is_impossible` labels for unanswerable questions

This allows us to evaluate both retrieval quality and answer grounding / faithfulness.

The pinned raw dataset download totals approximately 49.8 MB: about 45.8 MB for `corpus.zip` and 4.02 MB for `train.json`. This excludes extracted documents, generated chunk artifacts, and the local Python environment. The pinned audit found 910 QA records, of which 908 pass blocking checks, and 28,477 unique ready documents plus four content duplicates. The upstream split is named `train`; our frozen development and held-out splits are separate project artifacts.

### Dataset links

- NVIDIA TechQA-RAG-Eval:  
  https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval
- Original IBM TechQA repository:  
  https://github.com/IBM/techqa
- IBM TechQA publication:  
  https://research.ibm.com/publications/the-techqa-dataset

---

## Why RAG?

TechQA is well suited for RAG because answers depend on retrieving specific technical documentation at query time.

RAG keeps enterprise knowledge outside the model weights and provides:

- grounded answers
- source citations
- easier knowledge updates
- better hallucination control
- measurable retrieval quality

### Why not prompting alone?

Prompting can control model behavior, but it does not provide missing product-specific technical knowledge.

### Why not fine-tuning?

Fine-tuning is useful for adapting model behavior or task capability, but it is not ideal for frequently changing factual documentation because:

- knowledge updates require retraining
- source attribution is weak
- hallucinations can still occur
- it adds training and deployment complexity

### Why not long-context prompting?

Passing many documents directly to an LLM:

- increases cost
- increases latency
- does not scale well
- may reduce attention to the most relevant evidence

### Why hybrid RAG?

Technical support queries often include exact error codes, commands, product names, and version numbers.

Dense retrieval is strong for semantic similarity, while BM25 is strong for exact lexical matching.

Therefore, this project uses:

```text
Dense Retrieval
      +
BM25 Sparse Retrieval
      |
     RRF
      |
   Reranker
      |
  Top-k Context
      |
      LLM
```

---

## Dataset Usage and Ingestion

The dataset source and the ingestion pipeline are separate concerns. The project uses NVIDIA's raw corpus archive as the knowledge source and implements the required loading, chunking, embedding, and indexing stages itself.

| Artifact or field | Role |
|---|---|
| `corpus.zip` | Raw `.txt` technical documents loaded by the ingestion pipeline |
| `contexts[].filename` | Gold source-document relevance and corpus-coverage validation |
| `contexts[].text` | Evidence audit and provenance check; not the primary ingestion source |
| `question` | User and evaluation query |
| `answer` | Ground-truth answer used only for evaluation |
| `is_impossible` | Ground-truth unanswerable flag used only for evaluation |
| `id` | Stable evaluation record identifier |

The ingestion path is:

```text
Pinned NVIDIA dataset revision
          |
     corpus.zip
          |
extract raw technical-note files
          |
load -> validate -> normalize -> deduplicate
          |
canonical versioned document manifest
          |
chunk -> embed -> index in Qdrant and BM25
```

Deduplication uses normalized content hashes while preserving every source filename mapping. The loader rejects path traversal, records UTF-8 or Windows-1252 decoding, extracts title and section-heading metadata, and writes immutable version-scoped artifacts so an older run cannot leave stale documents in a newer corpus. Gold context filenames are checked against the extracted corpus; missing, ambiguous, and content-different evidence is reported without placing gold context text in the indexable corpus.

The following are **not** indexed:

- questions
- answers
- `is_impossible`
- QA pairs
- QA-specific `contexts[].text`

The same frozen corpus is available to development and held-out queries. Questions and answers remain isolated from indexing and held-out records are not used for chunking, retrieval, prompt, or threshold tuning.

The original IBM collection of roughly 802,000 Technotes is not required for the initial 48-hour implementation. It is considered only if inspection finds a material gap in NVIDIA's reduced corpus or as a separately reported scale extension.

---

## Architecture

```text
                     NVIDIA corpus.zip
                             |
                  Load / Validate / Deduplicate
                             |
                 Canonical Document Corpus
                             |
             Controlled Chunking Experiment
                             |
                +------------+------------+
                |                         |
         Dense Embeddings               BM25
                |                         |
             Qdrant                       |
                |                         |
                +------------+------------+
                             |
                            RRF
                             |
                         Reranker
                             |
                       Top-k Context
                             |
                         LangGraph
                             |
                      Evidence Gate
                       /       \
                  enough   insufficient
                     |          |
             Semantic Cache   Abstain
                /      \
              hit      miss
               |        |
               |   LiteLLM Proxy
               |      /      \
               |  Gemini    Groq fallback
               |        |
               +-- Validated Grounded Answer
                             |
                         Citations
                             |
          PostgreSQL-backed Streamlit Chat UI
```

---

## Why Qdrant?

Qdrant is preferred because it provides:

- simple Docker deployment
- persistence
- metadata filtering
- strong dense-vector retrieval
- easy Python integration
- production-oriented service architecture

### Alternatives considered

**Weaviate** is a strong alternative with native hybrid search. Qdrant is preferred because this project wants dense retrieval, BM25, fusion, and reranking to remain explicit for easier experimentation and evaluation.

**FAISS** is excellent for local ANN search, but it is a library rather than a full vector database. Qdrant better demonstrates service deployment, persistence, and production-oriented architecture.

---

## Why LangGraph?

LangGraph is used because the chatbot needs explicit state and conditional flow:

```text
Conversation
    |
Query Contextualization
    |
Retrieval
    |
Fusion
    |
Reranking
    |
Evidence Gate
   /       \
Answer   Abstain
```

LangChain is used for common RAG components, while LangGraph manages state, branching, and conversational control flow.

---

## Phase-3 chunk generation

Install `requirements.txt` (or use the rebuilt application image), then run from the repository root:

```bash
python -m scripts.chunking.prepare_tokenizer
python -m scripts.chunking.build_chunks --tokenizer data/tokenizers/bge-base-en-v1.5/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/tokenizer.json --tokenizer-revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
python -m scripts.chunking.compare_chunking_strategies
python -m scripts.chunking.inspect_fragmentation
python -m unittest discover -s tests
```

The tokenizer downloader fetches only the pinned tokenizer JSON, verifies its SHA-256, and needs network access once. Chunk generation then runs offline against all `ready` sources in `corpus_manifest.jsonl`; it never loads QA records. A QA manifest is rejected. Duplicate/excluded source counts are reported. The model limit includes special tokens; titles and sections are retained as metadata rather than prepended to embedding text.

Each configuration writes `data/processed/techqa/chunks/<configuration-id>/{chunks.jsonl,config.json,report.json}`. Chunks retain exact source-text slices, character/token offsets, source filename/ID, title, section label, index, content hash, and strategy/corpus/configuration versions. Tokenizer model/revision/file checksum and package version are recorded in the configuration. Offsets are zero-based, half-open ranges in the decoded processed source with Python newline normalization. Token offsets refer to the whole-source tokenization; `token_count` is measured again on the actual standalone chunk, and `embedding_input_token_count` also includes special tokens. Section detection is heuristic for the plain-text corpus; `section_path` contains the recognized section at the chunk start, not an invented hierarchy; structure v2 also records `section_labels` for every section covered by a packed chunk. Structure v2 packs adjacent complete small sections and paragraphs toward the token target. It suppresses heading-only paragraph boundaries so headings stay with their first body text where possible. Overlap applies to oversized block splits; ordinary packed blocks advance without overlap. Heading detection rejects code-like uppercase values and requires stronger context for unfamiliar labels.

Runs publish only after every ready source passes hash and input-limit validation. Interrupted runs leave a `.partial` directory and restart that configuration; they do not append duplicate chunks. Existing completed manifests are checksum-verified and reused. Concurrent writers to the same configuration are unsupported; distinct configurations use separate directories. New diagnostic reports record chunk count, average/median/p95/max tokens, counts below 16/64 tokens, duplicated-source-token ratio, elapsed build time, output size, and truncation count. This size is the JSONL artifact size, not a Qdrant index-size measurement.

Use `--strategy fixed|recursive|structure|all`, `--target-tokens`, `--overlap-tokens`, and `--max-input-tokens` to build a configuration. For example, the bounded BGE size check can build `--target-tokens 256 --overlap-tokens 64`; a 480-token target fits BGE including its two special tokens. Longer configurations require a compatible tokenizer/model and explicit input limit, and are gated on development selection rather than built speculatively.

`config/chunking_experiments.json` records the free-only embedding shortlist, 256/384/480 size checks, 32/64/96 overlap checks, conditional 768/1,024-token checks, and Gemini 768/1,536/3,072 dimension comparison. The comparison command exports chunk diagnostics and this unscored schedule to `results/phase3/comparison.json`. It separates superseded strategy versions from active candidates. The fragmentation inspector exports before/after size distributions and actual source snippets to `results/phase3/fragmentation_audit.json`. Neither command computes retrieval scores, reads held-out questions, or chooses a winner. Dense screening requires Phase 4; hybrid/reranker confirmation follows the later retrieval phases. All such runs must search the full corpus with frozen development questions and comparable context budgets.

Baseline generation was validated against all 28,477 ready documents (four content duplicates excluded):

| Strategy | Chunks | Mean content tokens | Truncations |
|---|---:|---:|---:|
| Fixed | 98,241 | 337.74 | 0 |
| Recursive | 108,312 | 312.31 | 0 |
| Structure-aware v2 | 103,462 | 285.23 | 0 |

Structure v1 is superseded: it produced 530,553 chunks averaging 55.28 tokens, with 312,829 chunks under 16 tokens (58.96%). Its broad uppercase rule treated codes such as `IC62341` and `MQRC_OBJECT_NOT_FOUND.` as headings, and mandatory section barriers prevented short sections from being packed together. Version 2 uses conservative heading detection, packs complete adjacent short sections/paragraphs, and keeps headings with following body text. It produces 103,462 chunks, with a median of 327 tokens and only 347 chunks under 16 tokens (0.34%). All 28,477 sources remain included, and truncation is zero. No content was filtered to obtain this reduction.

All 15 unit tests pass. A v2 BGE smoke check covered 100 sampled source documents (359 chunks) with no token-coverage gaps or truncation. The old v1 artifact remains available for audit, while `comparison.json` lists it under `superseded_chunk_runs`; Phase 4 should use `chunk_runs`, which includes structure v2. The fragmentation audit retains size distributions and actual source examples for both versions. These are construction diagnostics; retrieval scores and final model/chunking selection remain pending.


### Chunk storage and configuration IDs

The current workspace stores chunks under `D:/Codex_Projects/Avathon_Enterprise_RAG_project/data/processed/techqa/chunks/`. The repository-relative location is `data/processed/techqa/chunks/` (including `techqa`).

| Configuration ID | Strategy / version | Chunks | Use |
|---|---|---:|---|
| `d116966770a2af165b87` | Fixed v1 | 98,241 | Active baseline candidate |
| `e15fb672b91720078683` | Recursive v1 | 108,312 | Active candidate |
| `210a70b67f13de2fd363` | Structure-aware v2 | 103,462 | Active candidate |
| `a95f195a2d1c5b45538e` | Structure-aware v1 | 530,553 | Superseded; audit only |

Each 20-character hexadecimal directory name is the first 20 characters of the SHA-256 hash of the serialized full configuration and provenance. This includes strategy/version, target/overlap/input limits, corpus and input-manifest identity, tokenizer model/revision/file checksum/package version, and text/offset policies. Identical settings reuse the same artifact; changed settings get a different directory. The directory name is a configuration ID, not a document ID.

Each published directory contains:

- `chunks.jsonl`: actual chunk text in each record's `text` field, plus chunk/source IDs, source filename/path, title, source offsets, token counts, hashes, and strategy/corpus/configuration metadata. Each line is one JSON object. Structure v2 also includes all covered `section_labels`.
- `config.json`: complete generation settings and provenance; this explains the configuration ID.
- `report.json`: generation counts, token statistics, truncation count, elapsed build time, artifact checksum, and pending retrieval status.

These artifacts are versioned on disk and ignored by Git; fresh checkouts regenerate them with the commands above. They are currently text and metadata artifacts; embedding vectors and Qdrant/BM25 indexes have not been built. `results/phase3/comparison.json` has three active `chunk_runs` and one `superseded_chunk_runs` entry. Use the active entries for subsequent indexing.

### Generated baselines versus pending experiments

Only the **384/64 full-corpus configuration** has been generated for the three active strategies. The 384-token size is a target/upper bound, not an exact size for every chunk; document endings and preserved boundaries create shorter chunks. Structure v2 uses the overlap budget for oversized-block splits rather than repeating text between every packed section.

| Experiment | Configuration | Current state |
|---|---|---|
| Boundary baseline | Fixed v1, recursive v1, structure v2; 384-token target / 64-token overlap budget | Full-corpus chunk artifacts generated; retrieval unscored |
| Size comparison | 256, 384, 480 tokens; overlap held at 64 | 384 baseline generated; 256/480 full-corpus artifacts not generated |
| Overlap comparison | 32, 64, 96 tokens at the strongest development-selected size | 64 baseline generated; alternate-overlap full-corpus artifacts not generated |
| Longer context | 768 / 1,024-token targets with 64 overlap, for surviving compatible models | Planned; requires model screening and input-limit validation |
| Gemini dimensions | 768 / 1,536 / 3,072 dimensions on identical chunks and queries | Dimension probes passed; full-corpus quality comparison pending |

The builder's configurable parameters and small smoke tests do not mean that full-corpus sweeps have already run. Each future size/overlap configuration gets its own configuration ID and leaves the current artifacts intact. Select the final combination on development questions against the full corpus, then freeze it before held-out evaluation. Source preservation, zero truncation, and construction diagnostics do not establish retrieval quality; Phase 4 must measure source Recall@5, Precision@5, MRR, and actual chunk evidence coverage.

### Planned free embedding comparison

The free-only embedding shortlist is `BAAI/bge-base-en-v1.5` (baseline), `Qwen/Qwen3-Embedding-0.6B`, `jinaai/jina-embeddings-v2-base-en`, and `gemini-embedding-2` using its standard free tier if available and feasible for the account. BGE is not the final selected model. Gemini screening starts at 768 dimensions, with a bounded 1,536/3,072 comparison before elimination or finalization. Verify hosted availability, quotas, and data-use terms before submitting corpus text. No paid endpoints, credits, rented compute, or automatic paid fallback are authorized. See PLAN.md Phase 4 for candidate properties and selection controls.

## Chunking Experiment

Chunking is selected through a controlled development-set experiment because chunk boundaries determine what can be retrieved and what evidence reaches the generator.

| Strategy | Controlled configuration | Rationale |
|---|---|---|
| Fixed token window | 384 tokens, 64-token overlap | reproducible baseline with predictable size |
| Recursive separator-aware | target 384 tokens, 64-token overlap | preserves paragraph and sentence boundaries where possible |
| Structure-aware section packing | pack titles, sections, and paragraphs toward 384 tokens; split oversized blocks safely | preserves procedural and product/version context in technical notes |

Within each boundary comparison, strategies use the same tokenizer, corpus, embedding model, queries, `k`, and retrieved-token budget. BGE's baseline input limit is 512 tokens including special tokens; longer-context candidates use their own validated limits. Across models, shared text/boundaries isolate the embedding comparison and a fixed evaluation tokenizer controls the context budget.

The three strategies are screened with dense retrieval on development data. The top two advance to hybrid retrieval and reranking. The winner is selected using Precision@k, Recall@k, faithfulness/answer support, MRR, and answer correctness, then frozen before the held-out run. Latency, index size, duplicate-token ratio, and truncation are supporting diagnostics.

---

## Retrieval Experiments

### 1. Dense-only baseline

```text
Query -> Embedding -> Qdrant -> Top-k
```

### 2. Hybrid retrieval

```text
             Query
           /       \
       Dense       BM25
          \         /
             RRF
              |
            Top-k
```

### 3. Hybrid + reranker

```text
Dense + BM25
     |
    RRF
     |
 Candidate Top-N
     |
 Cross-Encoder Reranker
     |
 Final Top-k
```

The final results compare retrieval and grounding quality. Latency is reported as a supporting operational diagnostic.

---

## Evaluation

The primary evaluation uses a frozen held-out set containing at least 20 answerable QA pairs.

### Required challenge metrics

- Precision@k through RAGAS `IDBasedContextPrecision`, using the top-k unique source-document IDs
- Recall@k through RAGAS `IDBasedContextRecall`, using TechQA gold source-document IDs
- Faithfulness through RAGAS `Faithfulness`, measuring whether generated claims are supported by retrieved context

### Additional quality metrics

- MRR through a project-defined RAGAS `SingleTurnMetric` over source-document IDs
- Answer correctness through RAGAS `AnswerCorrectness`

RAGAS is pinned to 0.4.3. Scored generation evaluation uses the fixed `evaluation-judge` LiteLLM alias with fallback disabled and temperature zero. The initial answer-correctness configuration uses RAGAS factual correctness only (`weights=[1.0, 0.0]`); semantic-similarity weighting remains disabled until the project freezes one evaluation embedding model. Judge prompts, model, RAGAS version, and correctness weights must be recorded with each scored run, and a sample must be manually audited. Latency, token use, index size, and semantic-cache behavior are reported separately from the headline quality metrics.

### Unanswerable-question evaluation

The dataset's `is_impossible` field is used only as evaluation ground truth.

The running system must decide whether enough evidence exists without reading this label.

Reported separately from the held-out answerable metrics:

- correct abstention count/rate
- false-answer count/rate
- false-abstention count/rate

---

## Conversational Chatbot

The final application is exposed through Streamlit.

Planned features:

- multi-turn chat
- conversational query rewriting
- PostgreSQL-backed conversation list, reopen, and delete operations scoped to the current principal
- source citations
- retrieved-context inspection
- abstention when evidence is insufficient
- optional debug view for retrieval scores
- clear chat history

---

## LLM Gateway and Provider Fallback

All generative-model calls pass through LiteLLM Proxy. The interactive application uses a pinned stable Gemini Flash model as primary and a pinned compatible Groq-hosted model only for retryable failures such as rate limiting, timeouts, connection failures, or provider `5xx` responses.

The selected primary alias `support-primary` routes to `gemini/gemini-3.5-flash-lite`. The selected secondary alias `support-fallback` routes to Groq's [Qwen 3.8 27B](https://console.groq.com/docs/model/qwen/qwen3.8-27b) (`groq/qwen/qwen3.8-27b`). Obtain a key from the [Groq API Keys page](https://console.groq.com/keys), use an account with free-tier access, and set `GROQ_API_KEY` in the project's private `.env` file. Recreate the gateway after setting or rotating the key.

```bash
docker compose up -d --wait --wait-timeout 1200 llm-gateway
```

The application makes the fallback decision based on the exception returned by LiteLLM, then calls the second alias through the same gateway. Both attempts have a 30-second provider timeout, with automatic retries disabled. The allowlist covers timeouts, connection errors, HTTP 408, HTTP 429 and HTTP 5xx. Invalid requests, authentication failures, guardrail blocks, and evidence-based abstention end the request on the primary route. The fallback also stops after one attempt. Scored evaluation uses the isolated `evaluation-judge` alias without fallback. Generation logs include the requested alias, response model, fallback reason, latency, and token usage when returned by the provider.

The fallback test suite uses the real OpenAI client against simulated LiteLLM responses. It covers a rate limit, a timeout, a provider error, an abstention, rejected requests, failed fallback, and fixed-provider mode.

The selected live configuration was verified with the existing Streamlit virtual key. The primary request used Gemini through the live gateway. In the other three cases the test client injected the primary failure locally and forwarded the single fallback request to the live LiteLLM/Qwen route, using the same question and evidence. The gateway's model registry confirmed that `support-fallback` maps to Qwen 3.8 27B.

| Verification case | Model route used | Observed result | Fallback reason | Result |
| --- | --- | --- | --- | --- |
| Normal primary request, `TRAIN_Q297` | Gemini | Cited answer (`swg21695676.txt`) | None | Pass |
| Primary HTTP 429, `TRAIN_Q297` | Qwen 3.8 27B | Cited answer (`swg21695676.txt`) | `rate_limit` | Pass |
| Primary timeout, `TRAIN_Q297` | Qwen 3.8 27B | Cited answer (`swg21695676.txt`) | `timeout` | Pass |
| Primary HTTP 503, `DEV_Q219` with insufficient evidence | Qwen 3.8 27B | Abstention | `http_503` | Pass |

The live smoke test results are in `results/generation-screen/final-fallback-smoke.json`. All four offline fallback regression tests also passed. The application key remains scoped to `support-primary` and `support-fallback`; the evaluation key is scoped to the four fixed evaluation routes.

### Generator fallback development screen

The comparison candidates were Gemini 3.5 Flash-Lite (primary), GPT-OSS 20B (former fallback), GPT-OSS 120B and Qwen 3.8 27B (selected fallback). The development screen uses the same previously audited 20 answerable questions and all 20 development unanswerable questions, with the frozen full-corpus BGE ONNX dense retrieval and 2,048-token context budget. Each candidate receives the identical packed passages and answer prompt. Reranking and generation fallback are disabled during scoring. The held-out questions are excluded.

Use `GROQ_API_KEY` for the three hosted Groq routes and a scoped `GENERATION_EVAL_API_KEY` for the four evaluation routes (`support-primary`, `evaluation-groq-20b`, `evaluation-groq-120b`, `evaluation-groq-qwen-27b`). GPT-OSS 20B has a dedicated evaluation alias so historical comparisons can be replayed after the production fallback moved to Qwen. The preparation command is `python -m scripts.evaluation.compare_generators --prepare`. Run each model separately with `python -m scripts.evaluation.compare_generators --model <model>` using `gemini`, `gpt-oss-20b`, `gpt-oss-120b` or `qwen-27b`; refresh the aggregate with the same module without arguments. Artifacts are saved in `results/generation-screen/`.

The completed screen processed 160 model-question pairs and manually reviewed all 69 delivered answers. **Final generation configuration: Gemini 3.5 Flash-Lite as primary and Qwen 3.8 27B (`groq/qwen/qwen3.8-27b`) as the Groq fallback.** The selected retrieval configuration is BGE ONNX, dense retrieval, fixed v1 at 384 tokens with 64-token overlap, with reranking disabled.

The evidence audit retains the original TechQA answerable/unanswerable labels and separately judges whether the frozen passages can support a substantive answer. The existing answerable audit found 12/20 with sufficient evidence. Manual review of the 20 dataset-unanswerable contexts found 6/20 with sufficient evidence despite the dataset label. Thus 18/40 contexts have sufficient evidence and 22/40 do not. Per-question judgments for the latter review are recorded in `results/generation-screen/unanswerable-evidence-audit.json`. Delivered answers were manually judged against the question, reference where available, and cited passages in `answer-quality-audit.json`. An evidence-appropriate outcome is a correct and grounded answer or a justified abstention; the latter requires insufficient retrieved evidence. Validation-triggered abstentions are a subset of abstentions.

| Model | Answered / 40 | Abstained / 40 | Correct / answered | Faithful / answered | Correct and grounded | Justified abstentions | Evidence-appropriate / 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini 3.5 Flash-Lite | 18 | 22 | 13/18 | 16/18 | 13 | 19 | 32 (80.0%) |
| GPT-OSS 20B | 20 | 20 | 11/20 | 11/20 | 8 | 15 | 23 (57.5%) |
| GPT-OSS 120B | 15 | 25 | 7/15 | 7/15 | 6 | 15 | 21 (52.5%) |
| Qwen 3.8 27B | 16 | 24 | 9/16 | 10/16 | 8 | 16 | 24 (60.0%) |

| Model | Dataset group | Processed | Answered | Abstained | Justified abstentions | Missed evidence | Validation-triggered abstentions | Final errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini 3.5 Flash-Lite | Answerable | 20 | 12 | 8 | 7 | 1 | 1 | 0 |
| Gemini 3.5 Flash-Lite | Unanswerable | 20 | 6 | 14 | 12 | 2 | 1 | 0 |
| GPT-OSS 20B | Answerable | 20 | 12 | 8 | 6 | 2 | 4 | 0 |
| GPT-OSS 20B | Unanswerable | 20 | 8 | 12 | 9 | 3 | 7 | 0 |
| GPT-OSS 120B | Answerable | 20 | 8 | 12 | 7 | 5 | 8 | 0 |
| GPT-OSS 120B | Unanswerable | 20 | 7 | 13 | 8 | 5 | 8 | 0 |
| Qwen 3.8 27B | Answerable | 20 | 10 | 10 | 5 | 5 | 4 | 0 |
| Qwen 3.8 27B | Unanswerable | 20 | 6 | 14 | 11 | 3 | 4 | 0 |

| Model | First-attempt errors | First-attempt success | Retry requests | Recovered questions | Final errors | Mean / P95 first attempt (s) | Mean / P95 final outcome (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini 3.5 Flash-Lite | 12 | 70.0% | 16 | 12 | 0 | 7.44 / 15.03 | 7.39 / 17.04 |
| GPT-OSS 20B | 6 | 85.0% | 13 | 6 | 0 | 5.07 / 8.79 | 5.10 / 9.72 |
| GPT-OSS 120B | 4 | 90.0% | 5 | 4 | 0 | 5.81 / 9.17 | 5.94 / 10.49 |
| Qwen 3.8 27B | 0 | 100.0% | 0 | 0 | 0 | 4.58 / 8.54 | 4.58 / 8.54 |

Latency measures each gateway generation attempt excluding retrieval, pacing and retry backoff. First-attempt latency uses the common protocol; final-outcome latency uses the last successful response for each question. Gemini's initial errors were provider HTTP 503 responses; GPT-OSS errors included invalid JSON and incomplete responses. GPT-OSS 20B's final unresolved question (`TRAIN_Q468`) recovered as an abstention only on retry five with strict JSON schema, low reasoning effort and a larger completion budget. This separately logged diagnostic recovery was a missed-evidence abstention. All final outcomes are service-error-free; first-attempt errors and retry effort remain visible.

Qwen had the best Groq evidence-appropriate outcome rate, the lowest mean and P95 generation latency, and zero first-attempt errors. Its lead over GPT-OSS 20B is one question on this development screen, so the reliability advantage supports the choice. Gemini retains the highest audited outcome rate; the fallback does not reach primary model quality on these cases. The screen is a compact development result with no held-out generation evaluation.

On the low-memory Windows host, `scripts/evaluation/resume_generator_screen.ps1` resumes context preparation and generator evaluation, verifies the database migration history, creates the scoped evaluation key if necessary, and temporarily stops Qdrant once the passages have been saved. It restores Qdrant on exit. The context and model JSONL checkpoints allow interrupted work to resume.

Retryable generation failures (provider 5xx, timeouts, connection or rate-limit failures, invalid JSON and incomplete responses) receive up to two additional attempts with backoff. The original prompt, question, passages, model alias and decoding settings are reused. The per-model `*-retries.jsonl` ledger preserves each failed attempt and its replacement, and the model's main JSONL retains a single current outcome per question. The summary includes first-attempt errors, recovered cases, retry requests, and remaining errors. Use `-WaitForPreviousRun` when queuing a resume while a comparison is active.

To recover remaining transient or formatting failures, `-MaxRetries 4` permits two further attempts per question while preserving earlier results. On the third or fourth retry, incomplete or invalid JSON responses may use a 4,096-token completion allowance instead of 1,800, with the same prompt and retrieval context. The recovery setting is recorded in each response and the retry ledger; retain first-attempt metrics for strict comparisons. The runner also requests Windows system-required execution for its lifetime to prevent automatic idle sleep. It releases that request on exit.

An optional final diagnostic retry, `-MaxRetries 5`, uses Groq strict JSON schema and low reasoning effort for a persistent GPT-OSS formatting failure, keeping the question and passages identical. The table reports first-attempt metrics and the final recovery outcome separately. See [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs) and [Groq API reference](https://console.groq.com/docs/api-reference).

```bash
python -m unittest discover -s tests -p test_answer_fallback.py -v
```

Provider API keys remain in the gateway environment; the application receives a restricted gateway credential and has no direct provider path.

---

## Semantic Cache

Valkey stores disposable semantic-cache entries. It is separate from Qdrant knowledge vectors and PostgreSQL conversation records.

A cache entry is eligible only after authorization and retrieval/evidence checks. It is scoped by tenant/access scope, corpus version, prompt version, model configuration, guardrail-policy version, and retrieval configuration. Cached answers retain citation IDs, expire through TTL, and are returned only if their sources still exist and remain authorized.

Only validated grounded answers are cached. Provider errors, malformed output, policy blocks, and unchecked answers are excluded. Semantic caching is disabled during chunking, retrieval, faithfulness, and answer-correctness evaluation. A separate cache experiment reports hit rate, false-hit rate/cache precision, latency saved, and estimated calls or tokens saved.

---

## Docker

The project will be reproducible with Docker Compose.

Minimum services:

```text
qdrant
rag-app
postgres
llm-gateway
valkey
```

Target startup:

```bash
docker compose up --build
```

---

## Scope

### In scope

- text-only RAG
- LangChain
- LangGraph
- Qdrant
- NVIDIA `corpus.zip` document ingestion and versioned corpus manifests
- BM25
- RRF
- reranking
- evaluation
- hallucination / abstention handling
- Streamlit
- Docker
- observability
- LiteLLM-based Gemini-to-Groq runtime fallback
- PostgreSQL conversation persistence and lifecycle controls
- Valkey semantic caching with TTL and version/authorization scoping
- layered input, retrieval-access, citation, and grounded-output guardrails
- production design discussion

### Out of scope

- multimodal RAG
- OCR
- image embeddings
- vision-language models
- fine-tuning
- multi-agent systems
- Kubernetes

The intent is to keep the project focused on **retrieval quality, evaluation rigor, failure analysis, and production-minded design**.

---

## Guiding Principle

Every major design choice should answer:

1. What did we choose?
2. What alternatives did we consider?
3. Why did we choose it?
4. What trade-off did we accept?

The project optimizes for:

> **Simple architecture + measurable experiments + explicit trade-offs + honest error analysis + reproducibility**


## Phase 4: free embedding and dense retrieval commands

Install `requirements.txt` for the quantized BGE ONNX runtime, Qdrant and evaluation. Install `requirements-local-models.txt` only for the optional PyTorch BGE/Qwen/Jina adapters. The Docker build defaults to ONNX; enable optional adapters with `--build-arg INSTALL_TORCH_EMBEDDINGS=true`. Quantized ONNX BGE has its own pinned artifact/revision/checksum and vector space; it is not assumed quality-equivalent to float32 BGE.

```powershell
# Real local inference; successful batches resume automatically with the same settings.
python -m scripts.indexing.download_models --models bge qwen jina
python -m scripts.indexing.probe_embeddings --model bge --runtime onnx --sample-size 8
python -m scripts.indexing.build_embeddings --model bge --runtime onnx --threads 4 --batch-size 8

# Compact, frozen model screen: 50 development questions, 50 gold sources, 5,002 chunks.
# Screening results select feasible finalists; they are not full-corpus final metrics.
python -m scripts.indexing.build_model_screen_subset --controls config/model_screen_subset_50q.json
python -m scripts.indexing.build_embeddings --chunks-dir data/processed/techqa/model_screen_subsets/5b5bd090d9c486904896 --model bge --runtime onnx --threads 4 --batch-size 8

# Standard free synchronous API only; user confirmed billing disabled and allowed public corpus/dev export.
# Key is loaded locally from GEMINI_API_KEY or ignored .env; never printed.
python -m scripts.indexing.build_embeddings --model gemini --dimensions 768 --free-tier-confirmed --batch-size 100 --request-budget 10

# Restart Docker/Qdrant after embedding generation. Substitute the actual completed run ID.
docker compose up -d qdrant
python -m scripts.indexing.index_qdrant --embedding-dir data/indexes/embeddings/RUN_ID
python -m scripts.indexing.dense_retrieval --embedding-dir data/indexes/embeddings/RUN_ID --model bge --runtime onnx --threads 4 --question "How do I resolve a connection error?"
python -m scripts.evaluation.run_evaluation --embedding-dir data/indexes/embeddings/RUN_ID --model bge --runtime onnx --threads 4
python -m scripts.evaluation.compare_dense
python -m unittest discover -s tests -v
```

For container jobs use the `ingestion` profile and `embedding-job` service, with `--url http://qdrant:6333` for index/search/evaluation. The provider key is passed only to the batch service. Choose the same model/runtime/dimensions/thread settings when generating and querying a vector space. Local adapters use pinned revisions and model tokenizers; overflowing inputs fail rather than silently truncate. Gemini uses a conservative 8,000-byte formatted-input bound. Synchronous `batchEmbedContents` returns separate vectors; it is distinct from the excluded paid asynchronous Batch API. HTTP 429 stops immediately; committed vectors remain reusable. Account token/day limits still apply regardless of output dimensions or client RPM.

Embedding outputs live in `data/indexes/embeddings/<20-character-run-id>/`: `config.json`, atomic `report.json`, and `vectors.sqlite3` (float32 vectors keyed by original chunk ID and input hash). Qdrant receives deterministic UUID point IDs plus original chunk IDs, source metadata and text. Partial caches cannot be indexed or scored. Run IDs include corpus/chunk hashes, pinned model/runtime, formatting, dimensions and relevant package versions. Changing a vector space creates a separate cache and collection; it never appends incompatible vectors.

`config/dense_experiment.json` freezes exact-search candidate limits (100, expanding to 1,000 for five unique sources), common 480-token query prefixes, a 2,048-token context budget, and a deterministic 20-query evidence sample. Source Precision/Recall@1/3/5 use the existing RAGAS ID metrics. MRR is bounded by the returned unique-source ranking. The evaluator defaults to development. The explicit `--held-out` mode validates the frozen full-corpus dense configuration and writes its results to a separate directory.

`config/model_screen_subset_50q.json` defines the compact first-stage benchmark. It deterministically selects one question for each of 50 unique gold sources from the frozen 100-question development manifest, includes all 247 resulting gold chunks, and adds source-document-level distractors by filename family and document-size bucket. Its generated artifact `5b5bd090d9c486904896` contains 5,002 chunks and preserves every selected gold source. The active comparison candidates are BGE, Qwen, and Jina; Gemini is excluded after free-tier HTTP 429 made screening throughput impractical. The 50 selected IDs, source IDs, parent-manifest checksum, seed, and selection policy are stored alongside the artifact. A screening cache or score must never be reported as a full-corpus result; the selected finalist still advances to full-corpus confirmation before final chunking/model selection.

Verified checkpoint, 2026-11-16: 24 tests passed before the compact-screen additions. The earlier 98,241-chunk fixed-v1 BGE cache was paused at 7,120 vectors and retained for later full-corpus confirmation. The active BGE ONNX job targets the 5,002-chunk compact screen. Qdrant is running with a persistent named volume. Gemini probes passed at 768/1,536/3,072 dimensions; its first real 100-chunk batch was persisted, then HTTP 429 stopped the next request. Reports and operational probes are under `results/phase4/`; partial/probe outputs are never quality scores. No final model or chunking choice exists yet.

### Frozen 50-question development screen

All three complete 5,002-vector caches were indexed in separate persistent Qdrant collections and scored against the same frozen 50 questions and source relevance judgments. Evaluation used exact dense search, 100 initial candidate chunks with expansion up to 1,000 for five unique sources, and a 2,048-token context budget. Each model used its pinned query encoder. No queries were truncated.

| Model | Collection | Recall@5 | Precision@5 | MRR | Mean latency | P95 latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BGE ONNX | `techqa_5b455ca88438c77e1104` | 0.98 | 0.196 | 0.9033 | 0.240 s | 0.509 s |
| Jina | `techqa_0a0af9c0954d27cf7945` | 0.92 | 0.184 | 0.7957 | 0.367 s | 0.630 s |
| Qwen | `techqa_a53350dc78b4e04271f6` | 0.92 | 0.184 | 0.8535 | 1.554 s | 2.792 s |

MRR uses the ranked unique sources within the bounded dense candidates. These are screening results on the compact corpus, not full-corpus or held-out results. The model-screen audit files contain preliminary diagnostics; the later 50-question chunking audits have completed judgments. Full summaries and per-query records are in `results/phase4/<run-id>/summary.json` and `per_query.jsonl`, using the run IDs in the collection names. Gemini remains excluded.

### Screening comparison and finalist

The same development manifest hash, 50 question IDs, gold source IDs, corpus subset, and retrieval controls were verified across all three runs. Each query returned 100 candidate chunks and was scored over unique source IDs. The reported MRR cutoff is the ranked unique sources within those 100 chunks; it is not MRR@5. Latency measures warm per-query embedding plus exact Qdrant retrieval on the same local CPU and four-thread model settings. Model loading is excluded.

| Model | Recall@5 | Precision@5 | MRR | Mean / P95 latency | Warm encoder RSS increase | Qdrant collection disk size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE ONNX | 0.98 | 0.196 | 0.9033 | 0.240 / 0.509 s | 419.2 MiB | 328.4 MiB |
| Jina | 0.92 | 0.184 | 0.7957 | 0.367 / 0.630 s | 519.3 MiB | 328.4 MiB |
| Qwen | 0.92 | 0.184 | 0.8535 | 1.554 / 2.792 s | 2365.8 MiB | 360.4 MiB |

Memory is the process RSS increase from a fresh Python interpreter to one warmed query, measured separately for each pinned CPU encoder at four threads with the same sample query. It excludes Qdrant's shared server memory and is a warm snapshot, not peak memory during loading or corpus embedding. Disk size is the recursive size of each collection directory inside the persistent Qdrant volume, measured after all indexes were built. It includes payload, metadata, and storage overhead.

BGE ONNX is the sole embedding screening finalist. Its Recall@5 leads by 0.06, exceeding the configured 0.01 absolute tie tolerance, and it also leads Precision@5 and MRR with lower query latency, encoder memory, and collection size. This choice applies to the compact screen only. The strategy and size comparisons below selected fixed v1 at 384/64. See the full-corpus results and final decision below.

### Compact chunking strategy screen

With BGE ONNX fixed at a 384-token target and 64-token overlap, the three strategies were evaluated on the same 1,025 selected sources and 50 frozen development questions. The development manifest and retrieval controls match across all runs. Each evidence audit contains 50 completed judgments with review notes.

| Strategy | Chunks | Recall@5 | Precision@5 | MRR | Audited evidence coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed v1 | 5,002 | 0.98 | 0.196 | 0.903 | 42/50 |
| Recursive v1 | 5,668 | 0.96 | 0.192 | 0.914 | 42/50 |
| Structure-aware v2 | 5,232 | 0.94 | 0.188 | 0.892 | 39/50 |

The source-level MRR cutoff is the ranked unique sources within 100 candidate chunks. Fixed v1 leads Recall@5 and Precision@5, while recursive v1 has a small MRR lead and equal audited evidence coverage. Fixed v1 was selected for the compact size and overlap screens given its retrieval quality and the available local compute. The selection is recorded in `config/chunk_screen_selection.json`. Per-query results and audit judgments are in `results/phase4/<run-id>/`, with fixed `5b455ca88438c77e1104`, recursive `563ec5aa69e973590672`, and structure-aware `f02270eaaafda3f977d8`. This table reports compact development results. Full-corpus results appear below.

### Fixed v1 compact size screen

BGE ONNX indexed and evaluated the 256/64 and 480/64 variants against the same 1,025 selected sources and 50 frozen development questions as the existing 384/64 baseline. All three runs have matching development manifest hashes, question IDs, gold source IDs, and retrieval controls. Exact dense search used the same 2,048-token context budget; each run completed 50/50 queries without truncation.

| Target tokens / overlap | Qdrant points | Recall@5 | Precision@5 | MRR | Audited evidence support | Mean / P95 query latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 / 64 | 7,996 | 0.98 | 0.196 | 0.9082 | 34/50 (68%) | 0.244 / 0.516 s |
| 384 / 64 | 5,002 | 0.98 | 0.196 | 0.9033 | 42/50 (84%) | 0.240 / 0.509 s |
| 480 / 64 | 3,959 | 0.96 | 0.192 | 0.9213 | 43/50 (86%) | 0.292 / 0.699 s |

MRR is over the ranked unique sources returned within the bounded candidate set, not MRR@5. The evidence audit judged all 50 references against each run's packed passages under the same 2,048-token budget; partial support was marked unsupported. The 256-token passages often cut off CVSS vectors or procedure endings. The 480-token run supports one more reference than 384/64, with lower source Recall@5 and higher latency. **BGE ONNX + fixed v1, 384-token target, 64-token overlap** is selected as the compact development-screen baseline, recorded in `config/chunk_screen_selection.json`. No alternate-overlap iterations are planned. The full-corpus baseline chunk artifact already contains 98,241 chunks from 28,477 ready documents with zero truncation. Its BGE ONNX SQLite cache and persistent Qdrant collection now contain all 98,241 vectors; see the full-corpus development result and final decision below. The 256 and 480 run IDs are `13f677016b80cc2632a3` and `624ba8e5d4b610a79dbc`; each run's `evidence_audit_50.jsonl` and `summary.json` are in `results/phase4/<run-id>/`. These are compact development-screen scores, not full-corpus or held-out results.

### Full-corpus BGE development confirmation (2026-12-09)

The complete fixed-v1 384/64 BGE ONNX cache was indexed in the persistent Qdrant volume as `techqa_5048e25fc593545dcbf1`. Qdrant reported green status and an exact count of **98,241 points** (768-dimensional cosine vectors). The collection directory occupies **485.6 MiB**. The frozen full-corpus development run scored all **100 answerable questions**; no held-out questions were used.

| Scope | Questions | Recall@5 | Precision@5 | MRR | Mean / P95 query latency | Evidence support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full corpus | 100 | 0.66 | 0.132 | 0.5442 | 2.459 / 2.843 s | 12/20 audited (60%) |
| Same 50 compact-screen questions, searched over full corpus | 50 | 0.72 | 0.144 | 0.5735 | 2.401 s mean | — |
| Compact 5,002-chunk screen | 50 | 0.98 | 0.196 | 0.9033 | 0.240 / 0.509 s | 42/50 |

MRR uses ranked unique sources within the bounded exact-dense candidate set, not MRR@5. The retrieval protocol uses 100 candidate chunks, expands to at most 1,000 when needed for five unique sources, and packs a 2,048-token context. Full-corpus latency is warm per-question query encoding plus Qdrant search on the local CPU with four encoder threads; it excludes model loading. One of the 100 query prefixes was truncated. A separate fresh-process, four-thread warm query measured **419.6 MiB** of encoder RSS increase; a post-run Qdrant container snapshot was **1.112 GiB**. These are snapshots, not peak memory during indexing or query evaluation. Collection disk size was measured recursively inside the persistent Docker volume after indexing.

The 20-question evidence audit is a deterministic SHA-256 sample of the 100 frozen development IDs, using seed `phase4-development-v1`. Reviewers judged whether the saved packed passages support all material claims in the reference answer; partial support is insufficient. The 100 saved contexts are in `evidence_audit.jsonl`, and the completed sample judgments are in `evidence_audit_sample_20.jsonl` under `results/phase4/5048e25fc593545dcbf1/`; `summary.json` and `per_query.jsonl` contain metrics and individual outcomes. Exact answer containment is only a diagnostic.

The same 50 questions fell from 0.98 Recall@5 on the compact screen to 0.72 against the full corpus. This is a material retrieval-quality drop. It limits the strength of the quality claim and is retained in the interview-project results.

### Frozen interview-project configuration and improvement opportunities

**Project decision (2026-12-09):** BGE ONNX, fixed v1 chunking, 384-token target and 64-token overlap are frozen as the project's embedding and chunking configuration. The selection rests on the controlled compact model, strategy, and size comparisons plus the completed full-corpus development measurement. The full-corpus result is weaker than the compact result, so this is a pragmatic project choice rather than a claim that 384/64 is the global optimum. The exact selection and full-corpus run IDs are recorded in `config/chunk_screen_selection.json`. No further embedding, chunk-size, or overlap iterations are planned for this interview project. The held-out set was reserved for evaluation after this choice was frozen.

Potential improvements, **not implemented or credited as measured gains**:

1. Inspect the development queries that lost their gold source when moving from 5,002 to 98,241 chunks. Separate source-ranking misses from cases where the correct source is retrieved but the relevant passage falls outside the 2,048-token packed context.
2. Add a lexical/BM25 channel and fuse it with dense retrieval. Exact error codes, APAR/CVE IDs, commands, and version strings in technical support questions may benefit from lexical matching. Measure source Recall@5, evidence support, and latency on development data before claiming a gain.
3. Test whether limiting the number of chunks per source makes room for more relevant documents. The completed top-20 reranker comparison below provides a reference for quality and latency.
4. Review long-reference and truncated-query failures. Improve passage selection or context packing only if a later project iteration allows it; retain the current 384/64 chunk boundaries for this interview submission.
5. Audit ambiguous or incomplete relevance labels and reference answers. Report label limitations separately from retrieval failures; never edit judgments based on held-out outcomes.

Any later system variant should be versioned and evaluated separately. Held-out evaluation, if run, is a one-time assessment of this frozen project configuration rather than a tuning round.

<!-- reranker-results:start -->
### Full-corpus top-20 reranker comparison

Both reranker variants use the same 100 frozen development questions and the existing 98,241-point BGE ONNX collection with fixed v1 at 384/64. Each reranker scores the first 20 dense chunks. The remaining chunks keep dense order, then source IDs are deduplicated for scoring and context is packed with the original 2,048-token budget.

| Variant | Recall@5 | Precision@5 | MRR | Mean / P95 query time | Mean / P95 rerank time | Warm reranker RSS increase | Exact answer containment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense baseline | 0.66 | 0.132 | 0.5442 | 2.459 / 2.843 s | — | — | 9/20 |
| GTE ModernBERT Base (quantized ONNX) | 0.67 | 0.134 | 0.5724 | 37.844 / 115.493 s | 34.749 / 112.878 s | 176.0 MiB | 11/20 |
| BGE Reranker Base (FP32 ONNX) | 0.66 | 0.132 | 0.5481 | 26.765 / 70.438 s | 24.205 / 67.078 s | 1258.2 MiB | 8/20 |

- **GTE ModernBERT Base (quantized ONNX).** The top 20 dense chunks contained 80% of labeled sources on average. Recall@5 improved on 7 questions and declined on 6. The live dense ranking matched the saved ranking on 100/100 questions. During this run, dense retrieval alone averaged 3.095 s with P95 7.853 s.
  The latency aggregate includes 8 queries saved before the process resumed.
- The two live runs had identical ordered top-20 dense chunks on 100/100 questions.
- **BGE Reranker Base (FP32 ONNX).** The top 20 dense chunks contained 80% of labeled sources on average. Recall@5 improved on 5 questions and declined on 5. The live dense ranking matched the saved ranking on 100/100 questions. During this run, dense retrieval alone averaged 2.560 s with P95 3.567 s.

MRR uses unique sources from the full bounded dense candidate list. Query latency includes encoding, Qdrant retrieval and reranking, and excludes model loading, context packing and generation. Reranker timings use CPU ONNX Runtime with four threads per encoder, batches of four pairs and a 512-token pair limit. Warm RSS increase is a process snapshot after loading and warming the reranker. Both variants reuse the same Qdrant index.

The exact answer containment column uses the same 20 development questions as the dense evidence audit. It measures literal overlap in packed passages. The dense manual evidence audit remains 12/20. Reranker evidence support requires separate judgment of the saved contexts. The comparison covers development questions.

Reproduce with `python -m scripts.evaluation.evaluate_reranker --reranker gte` or `--reranker bge` after making the pinned model files available under `data/models/rerank/`. Per-query scores, model provenance and sampled contexts are in `results/phase4/5048e25fc593545dcbf1/rerank/`.

Model artifacts: [GTE ModernBERT Base quantized ONNX (Apache 2.0)](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base/blob/204bdd4d405882a9e8ca9452c223fc49f02e8451/onnx/model_quantized.onnx) and [BGE Reranker Base ONNX (MIT)](https://huggingface.co/BAAI/bge-reranker-base/blob/5804651/onnx/model.onnx).
<!-- reranker-results:end -->

**Development findings.** Quantized GTE improved Recall@5 by 1 percentage point and MRR by 0.0282. It improved Recall@5 on seven questions and reduced it on six. BGE Reranker Base tied dense retrieval on Recall@5 and Precision@5 and gained 0.0039 MRR. At the tested depth of 20 chunks, the reranking step alone added 34.7 seconds per query on average for GTE and 24.2 seconds for BGE on the local CPU. GTE used less additional warm process memory. These results show the cost of the small ranking gains on this machine.

### Final retrieval decision (2026-12-14)

The interview demo uses **dense retrieval with BGE ONNX and fixed v1 chunking at 384 tokens with 64-token overlap**. Reranking is disabled. This choice was frozen before held-out scoring. On the development set, GTE added one percentage point of Recall@5, while BGE Reranker Base tied the dense baseline. The measured CPU latency favored dense retrieval for the interactive demo.

### Held-out dense retrieval results

The frozen configuration scored all **100 held-out answerable questions** against the same 98,241-point Qdrant collection. The evaluator used exact cosine search, the original candidate limits and 2,048-token context budget, and four CPU threads for query encoding. Query latency includes encoding and search. No held-out query needed truncation.

| Split | Questions | Recall@1 / @3 / @5 | Precision@1 / @3 / @5 | MRR | Mean / P95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development, full corpus | 100 | 0.44 / 0.60 / 0.66 | 0.440 / 0.200 / 0.132 | 0.5442 | 2.459 / 2.843 s |
| Held-out answerable, full corpus | 100 | 0.45 / 0.62 / 0.64 | 0.450 / 0.207 / 0.128 | 0.5508 | 2.531 / 3.226 s |

MRR uses ranked unique sources within the bounded dense candidate list. The run saved context for a deterministic 20-question evidence sample. Manual evidence support, generation faithfulness, and abstention on the 20 held-out unanswerable questions remain unmeasured.

Run configuration, per-query scores, and the summary are in `results/phase4/5048e25fc593545dcbf1/held_out/`. The command used for this run was:

```powershell
python -m scripts.evaluation.run_evaluation --embedding-dir data/indexes/embeddings/5048e25fc593545dcbf1 --model bge --runtime onnx --threads 4 --held-out
```
