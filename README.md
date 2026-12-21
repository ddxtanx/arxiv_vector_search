# arxiv_vector_search

Embeds arXiv (and other) PDFs into PostgreSQL + pgvector and answers
semantic queries with cosine top-k search.

## Embedding backends

Two backends share the same storage/query pipeline. Which one runs per
model is recorded in the `models` table.

### 1. Remote server (default on this machine — recommended)

Embeds via any OpenAI-compatible `/v1/embeddings` endpoint. On
`ddxarchlinux` this is the llama-swap router at `http://127.0.0.1:8194`
serving GGUF embedding models (e.g. `QwenEmbedding` / `QwenEmbeddingSmall`
— Qwen3-Embedding), the same server Hindsight and LCM already use.
No torch install is needed at all.

```bash
export DATABASE_URL=postgresql://...
export EMBEDDING_BASE_URL=http://127.0.0.1:8194/v1   # or --embedding_url
python -m arxiv_vector_search --embed
# model name must EXACTLY match the llama-swap config section name
```

| env / flag | meaning |
|---|---|
| `EMBEDDING_BASE_URL` / `--embedding_url` | server base URL (activates remote mode) |
| `EMBEDDING_API_KEY` / `--embedding_api_key` | optional bearer token |
| `EMBED_CONCURRENCY` / `--concurrency` | parallel requests (default 4) — keep low if the server also answers interactive traffic, or that traffic gets starved |
| `EMBED_TOKENIZER` | optional HF tokenizer name for exact token-based chunking without torch |

Note on llama-swap: the served model id is the config section name; a wrong
id is a confusing 404 loop (the client retries with backoff then gives a
pointed error). The first request after idle pays the model reload; keep
`sleep-idle-seconds` high during bulk embedding runs.

Embedding dimensions are probed from the server at startup, so the
per-model `halfvec` table adapts automatically.

### 2. Local sentence-transformers (legacy path)

```bash
uv sync --extra local   # torch ROCm, flash-attn, bitsandbytes...
python -m arxiv_vector_search --embed
```

## Typical flow

```bash
python -m arxiv_vector_search --update_arxiv_metadata   # seed document list from Kaggle snapshot
python -m arxiv_vector_search --embed                   # download -> extract -> split -> embed
python -m arxiv_vector_search --query "your question"
python tools/add_hnsw_index.py                          # one-time HNSW index per model
```

`tools/add_hnsw_index.py` builds `hnsw (embedding vector_cosine_ops)`
indexes with `CREATE INDEX CONCURRENTLY`; without it every query is an
exact scan. Queries set `hnsw.ef_search` to at least `2 * top_k` when the
index exists.

## PDF extraction

PyMuPDF, with `get_text(sort=True)`. Measured on this repo's corpus mix
(2017-2023 papers + pre-2007 legacy math with custom-encoded Computer
Modern Type1 fonts):

- On legacy files the default block order can come out word-per-line with
  dropped characters; `sort=True` restores correct text at ~17 ms/paper
  cost — noise next to embedding time.
- Candidates benchmarked: pypdf is 20-40x slower at equal fidelity;
  pdfium (pypdfium2) is speed-parity but emits control characters on
  legacy files; pdf_oxide (Rust, MIT/Apache) is 2.4-3.7x slower than
  MuPDF with parity fidelity and a nice header/footer-artifact API —
  worth watching, and it is the extractor a Rust port would use.

## Rust pipeline (`rust/`) — full rewrite

`rust/pipeline/` is a complete Rust rewrite of the pipeline (ingest, embed,
query, rerank) in a single binary. `rust/fastsplit/` is its extract+chunk
library (also usable standalone).

Build:
```bash
cd rust && cargo build --release        # binary: rust/target/release/pipeline
```

Usage mirrors the Python CLI:
```bash
DATABASE_URL=... EMBEDDING_BASE_URL=http://127.0.0.1:8194 \
./rust/target/release/pipeline --update_arxiv_metadata   # seed doc list (needs Kaggle creds)
./rust/target/release/pipeline --embed --model QwenEmbedding --batch_size 200
RERANK_MODEL=QwenReranking ./rust/target/release/pipeline --query "motives in Shimura varieties"
```
Env vars: `DATABASE_URL`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`,
`EMBED_CONCURRENCY`, `RERANK_MODEL`, `RERANK_BASE_URL`, `CHAT_MODEL`/
`CHAT_BASE_URL` (query expansion / HyDE / context one-liners),
`KAGGLE_USERNAME`/`KAGGLE_KEY` (or `~/.kaggle/access_token`). See
`.env.example`.

Quickstart with Docker (pgvector + the CLI):
```bash
docker compose up -d postgres
docker compose run --rm pipeline --update_arxiv_metadata --embed --limit 20
```
CI (GitHub Actions) runs `cargo fmt --check`, `cargo clippy --all-targets
-D warnings`, and `cargo test --workspace` on every PR/push. MIT licensed
(see `LICENSE`).

### New schema (the old DB was wiped; no migration)
- `documents(id bigserial, identifier text unique, pdf_type text, title text)`
- `models(id, name, embedding_dim, batch_size, chunk_size, chunk_overlap,
  document_prefix, query_prefix, chunker_config, base_url)` —
  `chunker_config` records the source mode / section-awareness / context-
  header settings that produced this model's rows; rerank-refetch follows
  the STORED value (mismatches warn loudly), so changing chunking can
  never silently misalign `chunk_index -> text`.
- `doc_states(document_id, model_id, state, error_message, source,
  updated_at)` with **PRIMARY KEY (document_id, model_id)** — the Python
  layer allowed duplicate state rows; failures now keep their
  `error_message`, and `source` records whether each doc was embedded
  from `pdf` or `tex` so refetch reproduces identical chunk boundaries.
- `embeddings_<model>(document_id, page_index, chunk_index,
  embedding halfvec)` — **no chunk text column**: text is roughly the
  same size as the vectors and does not belong in the DB. Reranking
  **refetches** it (see below). The table is created **with its HNSW
  cosine index** (`halfvec_cosine_ops`; no separate indexing tool); FKs
  use `ON DELETE CASCADE`.
- state values are lowercase (`missing`, `download_error`, `split_error`,
  `embedded`) instead of SQLAlchemy enum names.

### Optimizations vs the Python pipeline (each defensible, each testable)
- **Server-side embedding batches**: probes whether llama.cpp accepts
  `input` as an array; sends whole batches in one request when supported
  (Python: one request per chunk).
- **Prefetched downloads**: while batch N is being split/embedded, batch
  N+1's PDFs download on a background thread (skip-existing makes the
  sync pass instant). Downloads hit the public bucket over anonymous
  HTTPS — no google-cloud SDK, no credentials.
- **SET LOCAL hnsw.ef_search runs inside a transaction** — in the Python
  layer it was a silent no-op outside autocommit (real recall bug).
- **Refetch instead of store for reranking**: rerank candidates get their
  text by re-downloading (or reading the local `--dl_path` cache) the
  candidate PDFs and re-running the deterministic splitter with the
  model row's stored chunk params; `chunk_index` maps hit -> text. Cold
  (10 fresh PDFs) ~1.8s; warm cache ~0.9s.
- **Pluggable document scoring** (`--doc_score`, `--score_topk`): chunk
  scores aggregate to a document score via `topk` (default, mean of the
  best k=5 chunks), `mean`, `max` (old min-distance), or `noisy_or`
  (probabilistic union; sensible only on reranker-calibrated scores).
  Why topk: `mean` dilutes long docs (measured: the true match fell to
  4th on an 88-chunk corpus), `max` is gamed by any long doc with one
  lucky chunk; topk rewards multiple relevant passages and is
  length-neutral once len>=k.
- Multi-row transactional inserts (500/txn), rayon extract+split
  (byte-parity with langchunking proven by `tools/validate_fastsplit.py`),
  retry/backoff on GCS and embedding transport, stored error messages for
  failed docs (`--flush_errors` re-queues them).

### Retrieval fidelity features (the point of this branch)

PDF text is a lossy rendering of what arXiv actually hosts. These features
attack that loss, biggest lever first:

1. **LaTeX source ingestion** (`--source_mode auto|tex|pdf`, default
   `auto`): most arXiv papers ship their TeX source as an e-print
   tarball (`https://arxiv.org/e-print/<id>`). The pipeline gunzips +
   safely unpacks it, deterministically picks the main `.tex`
   (`\documentclass` + `\begin{document}`, then shortest path), inlines
   `\input`/`\include` (cycle-guarded), strips comments/preamble/cites,
   and **transliterates ~150 math macros to words** (`\forall` -> "for
   every", `\frac{a}{b}` -> "a over b", `x_1` -> "x sub 1",
   `\begin{theorem}` -> "Theorem.") because embedding models read words,
   not TeX syntax. PDFs stay the fallback (PSDS submissions, withdrawn
   sources). For pre-2007 custom-font papers — where *every* PDF engine
   mangles glyphs, per the benchmark above — this is the only lossless
   path. Per-doc `tex`/`pdf` provenance is stored in `doc_states.source`.
2. **Structure-aware chunking** (tex path): chunks never straddle
   `\section` boundaries (`page_index` = section ordinal); theorem/proof
   environments get spoken labels. The rerank-refetch path re-derives
   chunks with the *stored* chunker config, so alignment can't silently
   break — changing chunking requires a fresh model.
3. **Contextual chunk headers** (`--context_headers`, optional
   `--context_llm_model <name>`): the embedded text is prefixed with
   "paper title — section: X" (+ an LLM one-liner about the passage when
   a chat model is configured); the stored/refetched text is untouched,
   so the no-text-in-DB invariant and chunk alignment survive.
4. **Query-side expansion** (`--expand N`, `--hyde`): chat-model
   paraphrase variants and/or a hypothetical answer passage are embedded
   as extra queries; candidate lists merge by reciprocal rank fusion
   before reranking. Needs `CHAT_MODEL` (llama-swap chat endpoint).
5. **Retrieval knobs**: `--rerank_candidates` now defaults to **150**
   (was 50); sweep `--doc_score`/`--score_topk` against the eval set.
6. **Eval harness** (`--eval file.jsonl`, `--eval_out results.json`,
   `--eval_k`): JSONL of `{"query": "...", "relevant": ["arxiv-id", ...]}`;
   reports **recall@k, MRR, nDCG@k** per query + means, with the config
   that produced them. `--sample_eval N` seeds a starter file from random
   embedded docs (query = title, self-relevance only — hand-verify and
   add real relevance judgments; 30-50 hand-picked queries are what make
   the numbers mean something).
7. **`--limit N`**: embed only N docs — cheap smoke runs before burning
   hours of embedding on a config change.

### Verification status
- Unit/integration: **40 Rust tests** (`cargo test --workspace`, CI-enforced
  with `clippy -D warnings`) — chunker parity re-verified (**129 docs /
  5,581 chunks / 0 mismatches**, incl. legacy pre-2007 CM-font files),
  TeX stripper semantics (symbol transliteration, cite/preamble dropping,
  `\input` cycles, section splitting), embedder/reranker/chat/metadata
  against mock HTTP servers, downloader against **live** GCS PDFs and the
  **live** arXiv e-print endpoint (Perelman `math/0211159v1` TeX source),
  eval metrics hand-computed.
- **Live end-to-end in the dev sandbox** against real Postgres 18.6 +
  pgvector 0.8.7 and a deterministic stand-in for llama-swap: 10 arXiv
  papers (legacy + modern) ingested (download -> split -> embed ->
  halfvec + HNSW), reranked query (vector top-50 -> refetch 369 chunk
  texts -> cross-encoder scores -> topk aggregation), scoring-method
  comparison, state transitions + idempotent re-runs. The one component
  not exercised for real is llama.cpp model inference — run
  `--embed --limit 10 / --query / --eval` against your llama-swap for
  that (the `--limit` flag exists exactly for this).

## Notes

- Chunk sizing: `chunk_size` tokens for the model's tokenizer (or
  `3.5 * chunk_size` characters when no tokenizer is available, e.g.
  remote mode without `EMBED_TOKENIZER`). Stored per model and reused
  automatically on re-embed runs.
- Chunks shorter than 128 chars are dropped (`DEFAULT_MIN_CHUNK_CHARS`).
- Embedding inserts are `ON CONFLICT DO NOTHING`, so re-processing a
  document after a crash mid-batch is safe.
- A 6th cleanup pass scrubs control characters (legacy CM-font arXiv
  files emit them from every extractor).

## Rust split engine (`--split_engine`, default `rust`)

`rust/fastsplit/` is a rayon-parallel extract+split binary (pdf_oxide + a
byte-for-byte port of this repo's exact langchain chunking semantics,
verified by `tools/validate_fastsplit.py`). The Python CLI now defaults to
`--split_engine rust` (pass `--split_engine python` for the legacy MuPDF
path). Build with
`cargo build --release --manifest-path rust/fastsplit/Cargo.toml`, then:

```bash
python -m arxiv_vector_search --embed --split_engine rust
```

Measured on 66 mixed papers (this machine's sandbox, 24 threads vs the
Python forkserver pool): extract+split 2.4 s vs 5.3 s (w=10) / 3.1 s
(w=24) / 22 s sequential — ~2-3x faster end-to-end for the stage, with
scaling 14.6 s single-thread -> 1.4 s at 24 threads. Caveats: the
extractor differs from MuPDF (chunk text differs slightly at the same
chunk boundaries for identical input text — never mix engines within one
model's rows), and chunking is character-based only (no tokenizer path).

The full-pipeline context: extraction+splitting was measured at <1% of
stage cost for the *split* part itself and the whole stage remains dwarfed
by embedding throughput, so this is an optional accelerator, not a reason
to port the rest.
