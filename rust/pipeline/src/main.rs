//! arxiv_vector_search — full Rust pipeline CLI (embed/ingest/query/rerank/eval).
//! Mirrors the Python CLI surface; see repo README for usage.

mod chat;
mod common;
mod db;
mod downloader;
mod embedder;
mod metadata;
mod reranker;
mod scoring;

use chat::ChatClient;
use clap::Parser;
use common::{Document, SourceKind, SourceMode, State};
use db::Db;
use downloader::Downloader;
use embedder::RemoteEmbedder;
use reranker::RemoteReranker;
use scoring::DocScoreMethod;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;

const CHUNK_CHAR_FACTOR: f64 = 3.5;
const MIN_CHUNK_CHARS: usize = 128;

/// (identifier, page_index, chunk_index) — the stable chunk identity that
/// links an embedding row to deterministically re-derived chunk text.
type ChunkKey = (String, i32, i32);

/// Ranking result: doc list of (identifier, score, contributing chunks),
/// plus the number of candidate chunks scored.
type Ranked = (Vec<(String, f64, usize)>, usize);

#[derive(Parser, Debug)]
#[command(about = "arXiv vector search pipeline (Rust)")]
struct Cli {
    #[arg(long)]
    query: Option<String>,
    #[arg(long)]
    embed: bool,
    #[arg(long)]
    model: Option<String>,
    #[arg(long = "batch_size", default_value_t = 100)]
    batch_size: usize,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    #[arg(long)]
    flush: bool,
    #[arg(long = "flush_errors")]
    flush_errors: bool,
    #[arg(long = "update_arxiv_metadata")]
    update_arxiv_metadata: bool,
    #[arg(long)]
    embedding_url: Option<String>,
    #[arg(long)]
    embedding_api_key: Option<String>,
    #[arg(long)]
    concurrency: Option<usize>,
    #[arg(long)]
    rerank_model: Option<String>,
    #[arg(long = "rerank_candidates", default_value_t = 150)]
    rerank_candidates: usize,
    #[arg(long = "doc_score", default_value = "topk")]
    doc_score: String,
    #[arg(long = "score_topk", default_value_t = 5)]
    score_topk: usize,
    #[arg(long = "chunk_size", default_value_t = 512)]
    chunk_size: i32,
    #[arg(long = "chunk_overlap")]
    chunk_overlap: Option<i32>,
    #[arg(long = "document_prefix", default_value = "")]
    document_prefix: String,
    #[arg(long = "query_prefix", default_value = "")]
    query_prefix: String,
    #[arg(long = "dl_path", default_value = "pdfs/arxiv")]
    dl_path: String,
    #[arg(long = "keep_pdfs")]
    keep_pdfs: bool,
    /// Artifact preference: auto = prefer LaTeX e-print source, fall back to
    /// PDF; tex = source only; pdf = never fetch source. Stored on the model
    /// row; rerank-refetch always follows the per-document recorded source.
    #[arg(long = "source_mode", default_value = "auto")]
    source_mode: String,
    /// Stop after embedding N documents this run (smoke tests / partial runs).
    #[arg(long, default_value_t = 0)]
    limit: usize,
    /// Prepend "{title} — section: {X}" to the *embedded* text only
    /// (contextual retrieval). Stored/refetched chunk text is unchanged.
    #[arg(long = "context_headers")]
    context_headers: bool,
    /// Chat model name for one-line per-chunk context summaries
    /// (implies --context_headers). Env: CHAT_MODEL / CHAT_BASE_URL.
    #[arg(long = "context_llm_model")]
    context_llm_model: Option<String>,
    #[arg(long = "chat_url")]
    chat_url: Option<String>,
    /// Expand each query into N chat-model paraphrases; candidates from all
    /// variants are merged by reciprocal rank fusion before reranking.
    #[arg(long, default_value_t = 0)]
    expand: usize,
    /// Add a hypothetical answer passage (chat-generated) as an extra query.
    #[arg(long)]
    hyde: bool,
    /// Evaluate a JSONL file of {"query": "...", "relevant": ["id", ...]}.
    #[arg(long)]
    eval: Option<String>,
    /// Write eval results JSON to this path.
    #[arg(long = "eval_out")]
    eval_out: Option<String>,
    /// Cutoff for recall@k / nDCG@k (MRR is uncapped).
    #[arg(long = "eval_k", default_value_t = 10)]
    eval_k: usize,
    /// Write an eval seed JSONL from N random embedded docs (query = title).
    #[arg(long = "sample_eval", default_value_t = 0)]
    sample_eval: usize,
}

fn prompt(msg: &str) -> String {
    print!("{msg}");
    let _ = std::io::stdout().flush();
    let mut s = String::new();
    std::io::stdin().read_line(&mut s).unwrap_or(0);
    s.trim().to_string()
}

// ---------------- chunker config stamp ----------------

#[derive(Debug, Clone, PartialEq)]
struct ChunkerCfg {
    mode: SourceMode,
    context_headers: bool,
    context_llm: String,
}

fn chunker_config_str(c: &ChunkerCfg) -> String {
    let mode = match c.mode {
        SourceMode::Auto => "auto",
        SourceMode::Tex => "tex",
        SourceMode::Pdf => "pdf",
    };
    format!(
        "mode={mode};sections=1;min_chars={MIN_CHUNK_CHARS};factor={CHUNK_CHAR_FACTOR};ctx={};ctxllm={}",
        if c.context_headers { 1 } else { 0 },
        c.context_llm
    )
}

fn parse_chunker_config(s: &str, fallback: &ChunkerCfg) -> ChunkerCfg {
    if s.is_empty() {
        return fallback.clone();
    }
    let mut cfg = fallback.clone();
    for part in s.split(';') {
        let (k, v) = match part.split_once('=') {
            Some(kv) => kv,
            None => continue,
        };
        match k {
            "mode" => {
                if let Some(m) = SourceMode::parse(v) {
                    cfg.mode = m
                }
            }
            "ctx" => cfg.context_headers = v == "1",
            "ctxllm" => cfg.context_llm = v.to_string(),
            _ => {}
        }
    }
    cfg
}

// ---------------- tex extraction helpers ----------------

fn read_lossy(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// Strip + structure-aware chunk of an extracted tex source dir.
/// Returns (chunks, tex title).
fn split_tex_source(
    dir: &Path,
    main: &str,
    params: &fastsplit::Params,
) -> Result<(Vec<fastsplit::Chunk>, Option<String>), String> {
    let main_src = read_lossy(&dir.join(main)).ok_or_else(|| format!("missing main tex {main}"))?;
    let resolver = |name: &str| -> Option<String> {
        for cand in [name.to_string(), format!("{name}.tex")] {
            if let Some(s) = read_lossy(&dir.join(&cand)) {
                return Some(s);
            }
        }
        None
    };
    let doc = fastsplit::strip_tex(&main_src, &resolver);
    let title = doc.title.clone().filter(|t| !t.trim().is_empty());
    Ok((fastsplit::chunk_tex_document(&doc, params), title))
}

fn split_pdf(path: &Path, params: &fastsplit::Params) -> Result<Vec<fastsplit::Chunk>, String> {
    let one = fastsplit::extract_documents_parallel(
        &[("doc".to_string(), path.to_string_lossy().to_string())],
        params,
        1,
    );
    match one.into_iter().next() {
        Some((_, Ok(cs))) => Ok(cs),
        Some((_, Err(e))) => Err(e),
        None => Err("extract produced nothing".to_string()),
    }
}

/// One doc's split: chunks + which artifact produced them + tex title.
struct SplitDoc {
    identifier: String,
    chunks: Vec<fastsplit::Chunk>,
    source: SourceKind,
    tex_title: Option<String>,
}

/// Header composed at embed time ONLY (contextual retrieval): the DB/tex
/// title plus section (+ optional LLM one-liner). The stored refetched text
/// never contains it — chunk_index mapping is unaffected.
fn context_header(section: Option<&str>, title: &str, llm_line: Option<&str>) -> String {
    let mut h = String::new();
    h.push_str(title);
    if let Some(s) = section {
        h.push_str(" — section: ");
        h.push_str(s);
    }
    if let Some(l) = llm_line {
        h.push('\n');
        h.push_str(l.trim());
    }
    h
}

fn llm_context_line(
    chat: &ChatClient,
    title: &str,
    section: Option<&str>,
    chunk_text: &str,
) -> Option<String> {
    let section_note = section.unwrap_or("(no section)");
    let excerpt: String = chunk_text.chars().take(700).collect();
    let prompt = format!(
        "Given a paper titled \"{title}\" and section \"{section_note}\", \
         describe in ONE short phrase what this specific passage discusses \
         (<= 20 words, no preamble):\n\n{excerpt}"
    );
    match chat.complete(&prompt, 80) {
        Ok(line) => {
            let line: String = line.trim().chars().take(200).collect();
            if line.is_empty() {
                None
            } else {
                Some(line)
            }
        }
        Err(e) => {
            eprintln!("context llm failed (continuing without it): {e}");
            None
        }
    }
}

fn main() {
    let cli = Cli::parse();
    let db_url = match std::env::var("DATABASE_URL") {
        Ok(u) => u,
        Err(_) => {
            eprintln!("DATABASE_URL environment variable not set. Exiting.");
            std::process::exit(1);
        }
    };
    let base_url = cli
        .embedding_url
        .clone()
        .or_else(|| std::env::var("EMBEDDING_BASE_URL").ok());
    let base_url = match base_url {
        Some(u) => u,
        None => {
            eprintln!("No embedding server: pass --embedding_url or set EMBEDDING_BASE_URL.");
            std::process::exit(1);
        }
    };

    let source_mode = match SourceMode::parse(&cli.source_mode) {
        Some(m) => m,
        None => {
            eprintln!("unknown --source_mode '{}' (auto|tex|pdf)", cli.source_mode);
            std::process::exit(1);
        }
    };

    // Model selection mirrors the Python CLI (list + prompt when unspecified).
    let mut db = Db::connect(&db_url).expect("db");
    let model_name = match &cli.model {
        Some(m) => m.clone(),
        None => {
            let models = db.existing_model_names();
            if models.len() == 1 {
                models[0].clone()
            } else {
                for (i, name) in models.iter().enumerate() {
                    println!("{i}: {name}");
                }
                let answer = prompt("Enter the number corresponding to the model, or its name: ");
                if answer.parse::<usize>().is_ok()
                    && answer.parse::<usize>().unwrap() < models.len()
                {
                    models[answer.parse::<usize>().unwrap()].clone()
                } else {
                    answer
                }
            }
        }
    };

    let embedder = match RemoteEmbedder::new(
        &model_name,
        &base_url,
        cli.embedding_api_key
            .clone()
            .or_else(|| std::env::var("EMBEDDING_API_KEY").ok()),
        cli.concurrency
            .or_else(|| {
                std::env::var("EMBED_CONCURRENCY")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(4),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("embedding server unavailable: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "Model '{model_name}': dim={} ctx={} batch_input={}",
        embedder.embedding_dim, embedder.max_input_length, embedder.supports_batch_input
    );

    let chunk_overlap = cli
        .chunk_overlap
        .unwrap_or((cli.chunk_size as f64 * 0.15) as i32);
    let cli_cfg = ChunkerCfg {
        mode: source_mode,
        context_headers: cli.context_headers || cli.context_llm_model.is_some(),
        context_llm: cli.context_llm_model.clone().unwrap_or_default(),
    };
    db.get_or_create_model(
        &model_name,
        embedder.embedding_dim as i32,
        cli.batch_size as i32,
        cli.chunk_size,
        chunk_overlap,
        &cli.document_prefix,
        &cli.query_prefix,
        &chunker_config_str(&cli_cfg),
        Some(&base_url),
    )
    .expect("model row");
    db.create_embedding_table().expect("embedding table");
    // The STORED config defines the vector space; mismatches already warned.
    let cfg = parse_chunker_config(&db.model().chunker_config, &cli_cfg);

    if cli.flush {
        let confirm = prompt(
            "Are you sure you want to flush this model's data and start from scratch? Type 'yes' to confirm: ",
        );
        if confirm.eq_ignore_ascii_case("yes") {
            db.flush_model().expect("flush");
            println!("Flushed model '{model_name}'.");
        } else {
            println!("Flush cancelled. Exiting.");
            std::process::exit(0);
        }
    }
    if cli.flush_errors {
        let confirm = prompt(
            "Reset errored documents to missing so they are reprocessed? Type 'yes' to confirm: ",
        );
        if confirm.eq_ignore_ascii_case("yes") {
            db.flush_errors().expect("flush_errors");
        } else {
            println!("Flush errors cancelled. Exiting.");
            std::process::exit(0);
        }
    }

    if cli.update_arxiv_metadata {
        println!("Seeding arXiv math document list (Kaggle snapshot)...");
        let cache_dir = std::path::Path::new(&cli.dl_path).join("metadata_cache");
        match metadata::seed_math_documents(&cache_dir) {
            Ok(docs) => {
                println!("Adding {} documents...", docs.len());
                db.add_documents(&docs).expect("add_documents");
            }
            Err(e) => {
                eprintln!("metadata seeding failed: {e}");
                std::process::exit(1);
            }
        }
    }

    if cli.embed {
        run_embed(&mut db, &embedder, &cli, &cfg);
    }

    if cli.sample_eval > 0 {
        run_sample_eval(&mut db, &cli);
    }

    let chat = ChatClient::from_opts(
        cli.chat_url.as_deref(),
        cli.context_llm_model
            .clone()
            .or_else(|| {
                if cli.expand > 0 || cli.hyde {
                    std::env::var("CHAT_MODEL").ok()
                } else {
                    None
                }
            })
            .as_deref(),
        cli.embedding_api_key.clone(),
        &base_url,
    );

    if let Some(q) = &cli.query {
        run_query(&mut db, &embedder, &cli, &chat, q);
    }

    if let Some(path) = &cli.eval {
        run_eval(&mut db, &embedder, &cli, &chat, path);
    }
}

fn run_embed(db: &mut Db, embedder: &RemoteEmbedder, cli: &Cli, cfg: &ChunkerCfg) {
    let dl = Downloader::new(&cli.dl_path);
    db.add_missing_states().expect("add_missing_states");
    for (state, n) in db.state_counts().unwrap_or_default() {
        println!("state {state}: {n}");
    }
    let batch_size = db.model().batch_size.max(1) as usize;
    let chunk_size = db.model().chunk_size;
    let chunk_overlap_tokens = db.model().chunk_overlap;
    let params = fastsplit::Params {
        chunk_size: (chunk_size as f64 * CHUNK_CHAR_FACTOR) as usize,
        chunk_overlap: (chunk_overlap_tokens as f64 * CHUNK_CHAR_FACTOR) as usize,
        min_chunk_chars: MIN_CHUNK_CHARS,
    };
    let ctx_chat = if cfg.context_llm.is_empty() {
        None
    } else {
        ChatClient::from_opts(
            cli.chat_url.as_deref(),
            Some(&cfg.context_llm),
            cli.embedding_api_key.clone(),
            &embedder.base_url,
        )
    };
    let mut processed = 0usize;
    loop {
        let want = if cli.limit > 0 {
            batch_size.min(cli.limit - processed)
        } else {
            batch_size
        };
        if want == 0 {
            println!("Reached --limit {limit}.", limit = cli.limit);
            break;
        }
        let batch = db.get_missing(want as i64).expect("get_missing");
        if batch.is_empty() {
            break;
        }
        println!("Processing batch of {} documents.", batch.len());
        let idents: Vec<String> = batch.iter().map(|d| d.identifier.clone()).collect();
        let db_titles: HashMap<String, String> = batch
            .iter()
            .filter_map(|d| d.title.clone().map(|t| (d.identifier.clone(), t)))
            .collect();

        // Phase 1: download (parallel; skips files/dirs already on disk).
        let t = std::time::Instant::now();
        let dl_results = dl.download_all(&batch, cli.threads * 4, true, cfg.mode);
        let mut outcomes: Vec<(String, downloader::DownloadOutcome)> = Vec::new();
        let mut dl_errs: Vec<(String, String)> = Vec::new();
        for (ident, outcome) in dl_results {
            match outcome {
                downloader::DownloadOutcome::Error(e) => dl_errs.push((ident, e)),
                o => outcomes.push((ident, o)),
            }
        }
        println!(
            "Downloaded {} docs in {:?}; {} errors.",
            outcomes.len(),
            t.elapsed(),
            dl_errs.len()
        );
        if !dl_errs.is_empty() {
            let first_msg = dl_errs[0].1.clone();
            db.set_states(
                &dl_errs.iter().map(|(i, _)| i.clone()).collect::<Vec<_>>(),
                State::DownloadError,
                Some(&first_msg),
            )
            .expect("set_states");
        }

        // Optimization: prefetch the NEXT batch's downloads while we split +
        // embed this one (skip_existing makes the sync pass instant after).
        if cli.limit == 0 || processed + batch.len() < cli.limit {
            let next = db.get_missing(batch_size as i64).unwrap_or_default();
            if !next.is_empty() {
                let dl2 = Downloader::new(&cli.dl_path);
                let mode = cfg.mode;
                thread::spawn(move || {
                    let _ = dl2.download_all(&next, 4, true, mode);
                });
            }
        }

        // Phase 2: extract + split (rayon; tex path when available).
        let t = std::time::Instant::now();
        use rayon::prelude::*;
        let params2 = params.clone();
        let split_results: Vec<SplitDoc> = outcomes
            .par_iter()
            .map(|(ident, o)| match o {
                downloader::DownloadOutcome::Pdf(p) => SplitDoc {
                    identifier: ident.clone(),
                    chunks: split_pdf(p, &params2).unwrap_or_default(),
                    source: SourceKind::Pdf,
                    tex_title: None,
                },
                downloader::DownloadOutcome::Tex { dir, main } => {
                    let (chunks, tex_title) =
                        split_tex_source(dir, main, &params2).unwrap_or_default();
                    SplitDoc {
                        identifier: ident.clone(),
                        chunks,
                        source: SourceKind::Tex,
                        tex_title,
                    }
                }
                downloader::DownloadOutcome::Error(_) => unreachable!(),
            })
            .collect();
        let mut chunks: Vec<(String, i32, i32, Option<String>, String)> = Vec::new();
        let mut split_errs: Vec<String> = Vec::new();
        let mut tex_titles: HashMap<String, String> = HashMap::new();
        let mut doc_sources: HashMap<String, SourceKind> = HashMap::new();
        for sd in &split_results {
            if sd.chunks.is_empty() {
                split_errs.push(sd.identifier.clone());
                continue;
            }
            if let Some(tt) = &sd.tex_title {
                tex_titles.insert(sd.identifier.clone(), tt.clone());
            }
            doc_sources.insert(sd.identifier.clone(), sd.source);
            for c in &sd.chunks {
                chunks.push((
                    sd.identifier.clone(),
                    c.page_index,
                    c.chunk_index as i32,
                    c.section.clone(),
                    c.text.clone(),
                ));
            }
        }
        println!(
            "Split into {} chunks in {:?}; {} split errors (tex: {}).",
            chunks.len(),
            t.elapsed(),
            split_errs.len(),
            doc_sources
                .values()
                .filter(|s| **s == SourceKind::Tex)
                .count()
        );
        if !split_errs.is_empty() {
            db.set_states(&split_errs, State::SplitError, Some("no chunks produced"))
                .expect("set_states");
        }

        // Phase 3: embed via llama-swap (with optional contextual headers on
        // the embedded text ONLY — refetched chunk text stays unchanged).
        let embed_texts: Vec<String> = {
            let mut cache: HashMap<(String, String), String> = HashMap::new();
            chunks
                .iter()
                .map(|(ident, _p, _c, section, text)| {
                    if cfg.context_headers {
                        let title = db_titles
                            .get(ident)
                            .or_else(|| tex_titles.get(ident))
                            .cloned()
                            .unwrap_or_else(|| ident.clone());
                        let llm_line = ctx_chat.as_ref().and_then(|chat| {
                            let key = (ident.clone(), section.clone().unwrap_or_default());
                            if let Some(line) = cache.get(&key) {
                                return Some(line.clone());
                            }
                            let line = llm_context_line(chat, &title, section.as_deref(), text)?;
                            cache.insert(key, line.clone());
                            Some(line)
                        });
                        format!(
                            "{}\n\n{}",
                            context_header(section.as_deref(), &title, llm_line.as_deref()),
                            text
                        )
                    } else {
                        text.clone()
                    }
                })
                .collect()
        };
        let t = std::time::Instant::now();
        let vectors = match embedder.embed(&embed_texts, &db.model().document_prefix) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("embedding failed for batch: {e}");
                std::process::exit(1);
            }
        };
        println!("Embedded {} chunks in {:?}.", vectors.len(), t.elapsed());

        // Phase 4: store + state transitions.
        let ident_map = db.warm_ids(&idents).expect("warm_ids");
        let rows: Vec<(String, i32, i32, Vec<f32>)> = chunks
            .into_iter()
            .zip(vectors)
            .map(|((ident, page, chunk_i, _section, _text), vec)| (ident, page, chunk_i, vec))
            .collect();
        db.add_embeddings(&ident_map, &rows)
            .expect("add_embeddings");
        let good_docs: Vec<String> = {
            let mut seen = HashSet::new();
            rows.iter()
                .filter(|r| seen.insert(r.0.clone()))
                .map(|r| r.0.clone())
                .collect()
        };
        db.set_states(&good_docs, State::Embedded, None)
            .expect("set_states");
        db.set_sources(
            &doc_sources
                .iter()
                .filter(|entry| good_docs.contains(entry.0))
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
        )
        .expect("set_sources");
        processed += good_docs.len();

        if !cli.keep_pdfs {
            for (_, o) in &outcomes {
                match o {
                    downloader::DownloadOutcome::Pdf(p) => {
                        let _ = std::fs::remove_file(p);
                    }
                    downloader::DownloadOutcome::Tex { dir, .. } => {
                        let _ = std::fs::remove_dir_all(dir);
                    }
                    _ => {}
                }
            }
        }
        println!("Batch complete ({processed} docs embedded this run).");
        if cli.limit > 0 && processed >= cli.limit {
            println!("Reached --limit {}.", cli.limit);
            break;
        }
    }
    println!("No missing documents remain for this model.");
    for (state, n) in db.state_counts().unwrap_or_default() {
        println!("  {state}: {n}");
    }
}

fn doc_url(id: &str) -> String {
    Document::arxiv(id).url()
}

fn chunk_params(model: &db::ModelRow) -> fastsplit::Params {
    fastsplit::Params {
        chunk_size: (model.chunk_size as f64 * CHUNK_CHAR_FACTOR) as usize,
        chunk_overlap: (model.chunk_overlap as f64 * CHUNK_CHAR_FACTOR) as usize,
        min_chunk_chars: MIN_CHUNK_CHARS,
    }
}

/// Re-derive chunk texts for hits by (re)fetching the SAME artifact kind
/// that was embedded (doc_states.source) and re-running the deterministic
/// splitter. Chunk text is deliberately NOT stored in the DB; chunk indices
/// stay aligned because the model row's stored chunker config pins
/// extractor + params + section-awareness.
fn refetch_chunk_texts(
    cli: &Cli,
    model: &db::ModelRow,
    sources: &HashMap<String, SourceKind>,
    hits: &[ChunkKey],
    threads: usize,
) -> HashMap<ChunkKey, String> {
    let mut uniq: Vec<String> = hits.iter().map(|h| h.0.clone()).collect();
    uniq.sort();
    uniq.dedup();
    let params = chunk_params(model);
    let (tex_docs, pdf_docs): (Vec<Document>, Vec<Document>) = uniq
        .iter()
        .map(|id| Document::arxiv(id.clone()))
        .partition(|d| {
            sources
                .get(&d.identifier)
                .copied()
                .unwrap_or(SourceKind::Pdf)
                == SourceKind::Tex
        });
    let dl = Downloader::new(&cli.dl_path);
    let mut map = HashMap::new();
    if !pdf_docs.is_empty() {
        for (id, o) in dl.download_all(&pdf_docs, threads * 4, true, SourceMode::Pdf) {
            if let downloader::DownloadOutcome::Pdf(p) = o {
                if let Ok(cs) = split_pdf(&p, &params) {
                    for c in cs {
                        map.insert((id.clone(), c.page_index, c.chunk_index as i32), c.text);
                    }
                }
            }
        }
    }
    if !tex_docs.is_empty() {
        for (id, o) in dl.download_all(&tex_docs, threads * 4, true, SourceMode::Tex) {
            if let downloader::DownloadOutcome::Tex { dir, main } = o {
                if let Ok((cs, _title)) = split_tex_source(&dir, &main, &params) {
                    for c in cs {
                        map.insert((id.clone(), c.page_index, c.chunk_index as i32), c.text);
                    }
                }
            }
        }
    }
    map
}

/// Query -> ranked documents (with optional chat expansion + rerank).
/// Returns (ranked doc list, candidate chunk count).
fn rank_documents(
    db: &mut Db,
    embedder: &RemoteEmbedder,
    cli: &Cli,
    chat: &Option<ChatClient>,
    q: &str,
) -> Result<Ranked, String> {
    let method = DocScoreMethod::parse(&cli.doc_score).ok_or_else(|| {
        format!(
            "unknown --doc_score '{}' (use max|mean|topk|noisy_or)",
            cli.doc_score
        )
    })?;
    let rerank_model = cli
        .rerank_model
        .clone()
        .or_else(|| std::env::var("RERANK_MODEL").ok());
    let fetch_k = if rerank_model.is_some() {
        (cli.rerank_candidates as i64).max(50)
    } else {
        1000
    };

    // Query side: base query + optional chat paraphrases + optional HyDE.
    let mut queries = vec![q.to_string()];
    if let Some(chatc) = chat {
        if cli.expand > 0 {
            let prompt = format!(
                "Rewrite this mathematics research question into exactly {} distinct \
                 paraphrases that ask the same thing with different vocabulary or angle. \
                 Output one per line, numbered, nothing else.\n\nQuestion: {}",
                cli.expand, q
            );
            match chatc.complete(&prompt, 800) {
                Ok(text) => {
                    for line in text.lines() {
                        let line = line
                            .trim()
                            .trim_start_matches(|c: char| {
                                c.is_ascii_digit() || c == '.' || c == '-'
                            })
                            .trim()
                            .to_string();
                        if !line.is_empty() {
                            queries.push(line);
                        }
                    }
                }
                Err(e) => eprintln!("query expansion failed (using base query only): {e}"),
            }
        }
        if cli.hyde {
            let prompt = format!(
                "Write a short passage (100-150 words) from a mathematics research \
                 paper that would answer this question. Output only the passage.\n\n\
                 Question: {}",
                q
            );
            match chatc.complete(&prompt, 500) {
                Ok(passage) => {
                    let passage = passage.trim().to_string();
                    if !passage.is_empty() {
                        queries.push(passage);
                    }
                }
                Err(e) => eprintln!("HyDE generation failed (skipped): {e}"),
            }
        }
    }
    if queries.len() > 1 {
        println!("Multi-query: {} query variants (RRF merge).", queries.len());
    }

    let qvecs = embedder.embed(&queries, &db.model().query_prefix)?;
    // Merge per-variant hits by reciprocal rank fusion; keep best vector sim.
    let mut agg: HashMap<ChunkKey, (f64, f64)> = HashMap::new();
    for vec in &qvecs {
        let hits = db.query_embeddings(vec, fetch_k)?;
        for (rank, h) in hits.iter().enumerate() {
            let key = (h.identifier.clone(), h.page_index, h.chunk_index);
            let e = agg.entry(key).or_insert((0.0, 0.0));
            e.1 += 1.0 / (60.0 + rank as f64 + 1.0);
            e.0 = e.0.max((1.0 - h.distance).clamp(0.0, 1.0));
        }
    }
    let mut merged: Vec<(ChunkKey, (f64, f64))> = agg.into_iter().collect();
    merged.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    merged.truncate(fetch_k as usize);

    // (identifier, page, chunk, score, vec_distance)
    let mut scored: Vec<(String, i32, i32, f64, f64)> = merged
        .iter()
        .map(|((id, p, c), (sim, _rrf))| (id.clone(), *p, *c, *sim, 1.0 - *sim))
        .collect();

    if let Some(rmodel) = &rerank_model {
        let reranker = RemoteReranker::new(
            rmodel,
            cli.embedding_url.as_deref(),
            cli.embedding_api_key
                .clone()
                .or_else(|| std::env::var("EMBEDDING_API_KEY").ok()),
        );
        let t0 = std::time::Instant::now();
        let hits: Vec<(String, i32, i32)> =
            scored.iter().map(|s| (s.0.clone(), s.1, s.2)).collect();
        let src_idents: Vec<String> = hits.iter().map(|h| h.0.clone()).collect();
        let sources = db.get_sources(&src_idents)?;
        let texts = refetch_chunk_texts(cli, db.model(), &sources, &hits, cli.threads);
        eprintln!(
            "refetched {} chunk texts in {:?} (re-extracted from source; text is not stored in the DB)",
            texts.len(),
            t0.elapsed()
        );
        let cand: Vec<usize> = (0..scored.len())
            .filter(|i| texts.contains_key(&(scored[*i].0.clone(), scored[*i].1, scored[*i].2)))
            .collect();
        let cand_texts: Vec<String> = cand
            .iter()
            .map(|i| texts[&(scored[*i].0.clone(), scored[*i].1, scored[*i].2)].clone())
            .collect();
        match reranker.rerank(q, &cand_texts) {
            Ok(order) => {
                for (ci, score) in order {
                    if let Some(&i) = cand.get(ci) {
                        scored[i].3 = score as f64;
                    }
                }
            }
            Err(e) => eprintln!("reranking failed: {e} (falling back to vector scores)"),
        }
    }

    let mut by_doc: HashMap<String, Vec<f64>> = HashMap::new();
    for (id, _p, _c, s, _d) in &scored {
        by_doc.entry(id.clone()).or_default().push(*s);
    }
    let mut ranked: Vec<(String, f64, usize)> = by_doc
        .iter()
        .map(|(id, v)| {
            (
                id.clone(),
                scoring::doc_score(v, method, cli.score_topk),
                v.len(),
            )
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok((ranked, scored.len()))
}

fn run_query(
    db: &mut Db,
    embedder: &RemoteEmbedder,
    cli: &Cli,
    chat: &Option<ChatClient>,
    q: &str,
) {
    let (ranked, ncand) = match rank_documents(db, embedder, cli, chat, q) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("query failed: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "\nDocuments ranked by {}(k={}) of {} candidate chunk scores:",
        cli.doc_score, cli.score_topk, ncand
    );
    for (i, (id, s, n)) in ranked.iter().take(10).enumerate() {
        println!("{:>2}. score={:.4} chunks={} {}", i + 1, s, n, doc_url(id));
    }
}

fn run_eval(
    db: &mut Db,
    embedder: &RemoteEmbedder,
    cli: &Cli,
    chat: &Option<ChatClient>,
    path: &str,
) {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cannot read eval file {path}: {e}");
            std::process::exit(1);
        }
    };
    let k = cli.eval_k;
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let (mut r_sum, mut m_sum, mut n_sum, mut nq) = (0.0, 0.0, 0.0, 0usize);
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping malformed eval line: {e}");
                continue;
            }
        };
        let q = match v.get("query").and_then(|x| x.as_str()) {
            Some(q) => q.to_string(),
            None => continue,
        };
        let relevant: Vec<String> = v
            .get("relevant")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let (ranked, _) = match rank_documents(db, embedder, cli, chat, &q) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("query '{q}' failed: {e}");
                continue;
            }
        };
        let ids: Vec<&str> = ranked.iter().map(|(id, _, _)| id.as_str()).collect();
        let rels: Vec<&str> = relevant.iter().map(|s| s.as_str()).collect();
        let recall = scoring::recall_at_k(&ids, &rels, k);
        let mrr = scoring::reciprocal_rank(&ids, &rels);
        let ndcg = scoring::ndcg_at_k(&ids, &rels, k);
        r_sum += recall;
        m_sum += mrr;
        n_sum += ndcg;
        nq += 1;
        println!("recall@{k}={recall:.3} mrr={mrr:.3} ndcg@{k}={ndcg:.3}  {q}");
        rows.push(serde_json::json!({
            "query": q,
            "relevant": relevant,
            "recall_at_k": recall,
            "mrr": mrr,
            "ndcg_at_k": ndcg,
            "top": ids.iter().take(k).map(|s| s.to_string()).collect::<Vec<_>>(),
        }));
    }
    if nq == 0 {
        println!("no eval queries ran");
        return;
    }
    println!(
        "\n== eval over {nq} queries (model={}, doc_score={} k={}, rerank={}, expand={}, hyde={}, source_mode={}) ==\nmean recall@{k} = {:.4}\nmean MRR       = {:.4}\nmean nDCG@{k}    = {:.4}",
        db.model().name,
        cli.doc_score,
        cli.score_topk,
        cli.rerank_model.as_deref().unwrap_or("none"),
        cli.expand,
        cli.hyde,
        cli.source_mode,
        r_sum / nq as f64,
        m_sum / nq as f64,
        n_sum / nq as f64,
    );
    if let Some(out) = &cli.eval_out {
        let doc = serde_json::json!({
            "config": {
                "model": db.model().name,
                "chunker_config": db.model().chunker_config,
                "doc_score": cli.doc_score,
                "score_topk": cli.score_topk,
                "rerank_model": cli.rerank_model,
                "rerank_candidates": cli.rerank_candidates,
                "expand": cli.expand,
                "hyde": cli.hyde,
                "eval_k": k,
            },
            "means": {
                "recall_at_k": r_sum / nq as f64,
                "mrr": m_sum / nq as f64,
                "ndcg_at_k": n_sum / nq as f64,
            },
            "queries": rows,
        });
        if let Err(e) = std::fs::write(out, serde_json::to_string_pretty(&doc).unwrap()) {
            eprintln!("writing {out}: {e}");
        } else {
            println!("results written to {out}");
        }
    }
}

/// Seed an eval file from random embedded docs: query = paper title,
/// relevant = [that paper]. Auto-labeling is WEAK (self-relevance only);
/// hand-label more via --query browsing and appending to the JSONL.
fn run_sample_eval(db: &mut Db, cli: &Cli) {
    let samples = db
        .sample_embedded(cli.sample_eval as i64)
        .expect("sample_embedded");
    let mut lines = Vec::new();
    for (ident, title, source) in samples {
        let title = match title {
            Some(t) if !t.trim().is_empty() => Some(t),
            _ => {
                // fall back to the tex \title if the source dir is cached
                if source == "tex" {
                    let dir: PathBuf = Path::new(&cli.dl_path)
                        .join("src")
                        .join(ident.replace('/', "-"));
                    if let Ok(main) = std::fs::read_to_string(dir.join(".main")) {
                        split_tex_source(&dir, main.trim(), &chunk_params(db.model()))
                            .ok()
                            .and_then(|(_, t)| t)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        match title {
            Some(t) => lines.push(
                serde_json::to_string(&serde_json::json!({
                    "query": t,
                    "relevant": [ident],
                    "_note": "auto-seeded (self-relevance); hand-verify and add more relevant docs",
                }))
                .unwrap(),
            ),
            None => eprintln!("no title for {ident} (skipped from eval seed)"),
        }
    }
    for l in &lines {
        println!("{l}");
    }
    if let Some(out) = &cli.eval_out {
        if let Err(e) = std::fs::write(out, format!("{}\n", lines.join("\n"))) {
            eprintln!("writing {out}: {e}");
        } else {
            println!("seed eval written to {out} ({} queries)", lines.len());
        }
    }
}
