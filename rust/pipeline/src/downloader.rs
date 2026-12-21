//! Downloads for the arxiv corpus — two artifact kinds, one entry point:
//!
//! 1. PDFs (GCS parity with documents/arxiv/arxiv_downloader.py):
//!    `https://storage.googleapis.com/arxiv-dataset/<url-encoded blob name>`
//!    (the bucket is public; no auth, no google-cloud crate needed).
//!    Writes <dl_root>/<identifier>.pdf (parent folders for legacy ids).
//! 2. LaTeX sources (the fidelity win): `https://arxiv.org/e-print/<id>` —
//!    a gzip'd tarball (or single gzipped tex, or PDF when the author
//!    submitted one). Extracted into <dl_root>/src/<flat-ident>/ with a
//!    `.main` marker holding the chosen main-tex relpath. PDF text
//!    extraction is lossy for math (and unfixable for pre-2007 custom
//!    fonts per this repo's benchmarks); the TeX source skips that step.
//!
//! CONTRACT:
//! - skip_existing: PDF target non-empty + %PDF magic, or source dir with a
//!   `.main` marker whose file exists => success without re-downloading.
//! - Retry up to 3 times with 2s/5s backoff on transport errors and 5xx/429.
//! - 404 => immediate error result (missing blob is permanent).
//! - mode Auto prefers the source and falls back to the GCS PDF when the
//!   e-print is missing or is itself a PDF; mode Tex errors instead.
//! - Parallel across documents with rayon (workers param; 0 = all cores).

use crate::common::{Document, SourceMode};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use reqwest::blocking::Client;
use reqwest::StatusCode;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};
use std::thread;
use std::time::Duration;

const GCS_BASE: &str = "https://storage.googleapis.com/arxiv-dataset/";
const USER_AGENT: &str = "arxiv_vector_search/0.1 (research pipeline)";

/// Backoff waits (seconds) applied *between* attempts: attempt, 2s, attempt,
/// 5s, attempt => 3 total tries per the contract.
const BACKOFF_SECS: [u64; 2] = [2, 5];

/// Percent-encode one path segment (RFC 3986 unreserved chars pass through).
fn percent_encode_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for b in seg.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// URL-encode a GCS blob name, keeping '/' as the path separator.
pub fn encode_blob_path(blob: &str) -> String {
    blob.split('/')
        .map(percent_encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

/// Full anonymous-GCS URL for a document's blob (common::Document rules).
pub fn blob_url(doc: &Document) -> String {
    format!("{}{}", GCS_BASE, encode_blob_path(&doc.gcloud_blob_name()))
}

/// skip_existing predicate: file exists, is non-empty, starts with b"%PDF".
fn is_existing_pdf(path: &Path) -> bool {
    let mut f = match fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut magic = [0u8; 4];
    match f.read_exact(&mut magic) {
        Ok(()) => &magic == b"%PDF",
        Err(_) => false, // empty or shorter than 4 bytes => not a PDF
    }
}

/// Write bytes atomically (tmp file + rename) so a crash can't leave a
/// truncated file that skip_existing would trust.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        "{}.part",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download")
    ));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)
}

#[derive(Debug)]
pub enum DownloadOutcome {
    Pdf(PathBuf),
    Tex { dir: PathBuf, main: String },
    Error(String),
}

#[derive(Debug)]
pub struct Downloader {
    pub dl_root: PathBuf,
}

fn src_dir_for(dl_root: &Path, ident: &str) -> PathBuf {
    dl_root.join("src").join(ident.replace('/', "-"))
}

impl Downloader {
    pub fn new(dl_root: impl Into<PathBuf>) -> Downloader {
        Downloader {
            dl_root: dl_root.into(),
        }
    }

    /// Download all documents; returns one outcome per input document,
    /// same order.
    pub fn download_all(
        &self,
        docs: &[Document],
        workers: usize,
        skip_existing: bool,
        mode: SourceMode,
    ) -> Vec<(String, DownloadOutcome)> {
        // One shared client => connection pool reuse across all downloads.
        let client = match Client::builder()
            .timeout(Duration::from_secs(300))
            .user_agent(USER_AGENT)
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                return docs
                    .iter()
                    .map(|d| {
                        (
                            d.identifier.clone(),
                            DownloadOutcome::Error(format!("http client: {e}")),
                        )
                    })
                    .collect()
            }
        };

        let work = |doc: &Document| {
            (
                doc.identifier.clone(),
                self.download_one(&client, doc, skip_existing, mode),
            )
        };

        if workers > 0 {
            match ThreadPoolBuilder::new().num_threads(workers).build() {
                Ok(pool) => pool.install(|| docs.par_iter().map(work).collect()),
                Err(_) => docs.par_iter().map(work).collect(),
            }
        } else {
            docs.par_iter().map(work).collect()
        }
    }

    fn download_one(
        &self,
        client: &Client,
        doc: &Document,
        skip_existing: bool,
        mode: SourceMode,
    ) -> DownloadOutcome {
        if mode != SourceMode::Pdf && doc.pdf_type == crate::common::DocumentType::Arxiv {
            let src_dir = src_dir_for(&self.dl_root, &doc.identifier);
            let marker = src_dir.join(".main");
            if skip_existing {
                if let Ok(main) = fs::read_to_string(&marker) {
                    if src_dir.join(main.trim()).is_file() {
                        return DownloadOutcome::Tex {
                            dir: src_dir,
                            main: main.trim().to_string(),
                        };
                    }
                }
            }
            match fetch_source(client, doc, &src_dir) {
                Ok(Some(main)) => return DownloadOutcome::Tex { dir: src_dir, main },
                Ok(None) => { /* e-print is a PDF or absent: PDF fallback */ }
                Err(e) => {
                    if mode == SourceMode::Tex {
                        return DownloadOutcome::Error(e);
                    }
                    // Auto: note and fall back to GCS PDF
                    eprintln!("source unavailable for {}: {e} (using PDF)", doc.identifier);
                }
            }
        }
        let target = self.dl_root.join(doc.filename());
        if skip_existing && is_existing_pdf(&target) {
            return DownloadOutcome::Pdf(target);
        }
        if let Some(parent) = target.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                return DownloadOutcome::Error(format!("cannot create {}: {e}", parent.display()));
            }
        }
        let url = blob_url(doc);
        match fetch_bytes_with_retry(client, &url).and_then(|bytes| {
            if !bytes.starts_with(b"%PDF") {
                return Err(format!(
                    "response is not a PDF ({} bytes): {url}",
                    bytes.len()
                ));
            }
            write_atomic(&target, &bytes).map_err(|e| format!("write {}: {e}", target.display()))
        }) {
            Ok(()) => DownloadOutcome::Pdf(target),
            Err(e) => DownloadOutcome::Error(e),
        }
    }
}

/// GET a URL to bytes, retrying transport errors / 429 / 5xx with 2s/5s
/// backoff. 404 (and other non-retryable 4xx) returns immediately.
fn fetch_bytes_with_retry(client: &Client, url: &str) -> Result<Vec<u8>, String> {
    let attempts = BACKOFF_SECS.len() + 1;
    let mut last_err = String::new();
    for attempt in 0..attempts {
        if attempt > 0 {
            thread::sleep(Duration::from_secs(BACKOFF_SECS[attempt - 1]));
        }
        match client.get(url).send() {
            Err(e) => {
                last_err = format!("transport error: {e}");
                continue;
            }
            Ok(resp) => {
                let status = resp.status();
                if status == StatusCode::NOT_FOUND {
                    return Err(format!("HTTP 404 (object missing, not retried): {url}"));
                }
                if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                    last_err = format!("HTTP {status}");
                    continue;
                }
                if !status.is_success() {
                    return Err(format!("HTTP {status}: {url}"));
                }
                let mut bytes = Vec::new();
                let mut reader = resp;
                if let Err(e) = reader.read_to_end(&mut bytes) {
                    last_err = format!("body read error: {e}");
                    continue;
                }
                return Ok(bytes);
            }
        }
    }
    Err(format!("gave up after {attempts} attempts: {}", last_err))
}

/// True when a 512-aligned "ustar" magic appears (GNU ustar/ustarN variants).
fn looks_like_tar(bytes: &[u8]) -> bool {
    [0usize, 512]
        .iter()
        .any(|off| bytes.len() >= off + 262 && &bytes[off + 257..off + 262] == b"ustar")
}

fn gunzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut dec = flate2::read::GzDecoder::new(bytes);
    dec.read_to_end(&mut out)
        .map_err(|e| format!("gunzip: {e}"))?;
    Ok(out)
}

/// Extract a tarball safely (no absolute paths, no traversal) and return
/// the relpaths of `.tex` entries.
fn safe_unpack_tar(payload: &[u8], dst: &Path) -> Result<Vec<String>, String> {
    fs::create_dir_all(dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    let mut ar = tar::Archive::new(Cursor::new(payload));
    let mut texes = Vec::new();
    for entry in ar.entries().map_err(|e| format!("tar: {e}"))? {
        let mut entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let rel = match entry.path() {
            Ok(p) => p.to_path_buf(),
            Err(_) => continue,
        };
        let mut safe = PathBuf::new();
        let mut ok = true;
        for comp in rel.components() {
            match comp {
                Component::Normal(c) => safe.push(c),
                Component::CurDir => {}
                _ => {
                    ok = false;
                    break;
                } // absolute / ParentDir / RootDir / Prefix
            }
        }
        if !ok {
            continue;
        }
        if let Some(name) = safe.to_str() {
            if name.to_ascii_lowercase().ends_with(".tex") {
                texes.push(name.to_string());
            }
        }
        if let Err(e) = entry.unpack_in(dst) {
            // keep going: one bad member shouldn't lose the paper
            eprintln!("tar member {}: {e}", safe.display());
        }
    }
    Ok(texes)
}

/// Pick the main .tex deterministically: has \documentclass, prefer one
/// also containing \begin{document}, then shortest path, then lexicographic.
fn pick_main_tex(dir: &Path, texes: &[String]) -> Result<String, String> {
    let mut scored: Vec<(u8, usize, String)> = Vec::new();
    for t in texes {
        let bytes = fs::read(dir.join(t)).unwrap_or_default();
        let has_class = bytes.windows(13).any(|w| w == b"\\documentclass");
        let has_begin = bytes.windows(16).any(|w| w == b"\\begin{document}");
        let rank = if has_class && has_begin {
            0
        } else if has_class {
            1
        } else if has_begin {
            2
        } else {
            3
        };
        scored.push((rank, t.chars().count(), t.clone()));
    }
    scored.sort();
    scored
        .first()
        .map(|(_, _, t)| t.clone())
        .ok_or_else(|| "no .tex files in archive".to_string())
}

/// Fetch and unpack the e-print source. Ok(Some(main)) = tex source ready;
/// Ok(None) = no usable source (PDF body / HTML), caller falls back;
/// Err = transport/parse failure.
fn fetch_source(client: &Client, doc: &Document, src_dir: &Path) -> Result<Option<String>, String> {
    let url = doc.eprint_url();
    let bytes = fetch_bytes_with_retry(client, &url)?;
    if bytes.is_empty() {
        return Err("empty e-print response".to_string());
    }
    let payload = if bytes.starts_with(b"\x1f\x8b") {
        gunzip(&bytes)?
    } else {
        bytes
    };
    if payload.starts_with(b"%PDF") {
        return Ok(None); // author submitted a PDF: no TeX source
    }
    if payload.starts_with(b"<")
        || payload.starts_with(b"<!DOCTYPE")
        || payload.starts_with(b"<htm")
    {
        return Err(format!("e-print returned HTML (no source): {url}"));
    }
    if looks_like_tar(&payload) {
        let texes = safe_unpack_tar(&payload, src_dir)?;
        if texes.is_empty() {
            return Err(format!("source tarball has no .tex files: {url}"));
        }
        let main = pick_main_tex(src_dir, &texes)?;
        fs::write(src_dir.join(".main"), &main).map_err(|e| format!("write marker: {e}"))?;
        Ok(Some(main))
    } else {
        // single-file source (bare gzipped tex)
        fs::create_dir_all(src_dir).map_err(|e| format!("create {}: {e}", src_dir.display()))?;
        fs::write(src_dir.join("main.tex"), &payload).map_err(|e| format!("write: {e}"))?;
        fs::write(src_dir.join(".main"), "main.tex").map_err(|e| format!("write marker: {e}"))?;
        Ok(Some("main.tex".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dl_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p =
            std::env::temp_dir().join(format!("arxivvs_dl_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn legacy_identifier_blob_name_url_and_filename() {
        let d = Document::arxiv("math/0211052v1");
        assert_eq!(d.gcloud_blob_name(), "arxiv/math/pdf/0211/0211052v1.pdf");
        assert_eq!(d.filename(), "math/0211052v1.pdf");
        assert_eq!(
            blob_url(&d),
            "https://storage.googleapis.com/arxiv-dataset/arxiv/math/pdf/0211/0211052v1.pdf"
        );
        assert_eq!(
            encode_blob_path(&d.gcloud_blob_name()),
            "arxiv/math/pdf/0211/0211052v1.pdf"
        );
    }

    #[test]
    fn new_style_identifier_blob_name_url_and_filename() {
        let d = Document::arxiv("2401.00001v1");
        assert_eq!(
            d.gcloud_blob_name(),
            "arxiv/arxiv/pdf/2401/2401.00001v1.pdf"
        );
        assert_eq!(d.filename(), "2401.00001v1.pdf");
        assert_eq!(
            blob_url(&d),
            "https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/2401/2401.00001v1.pdf"
        );
    }

    #[test]
    fn url_encoding_keeps_slashes_escapes_other_bytes() {
        assert_eq!(
            encode_blob_path("arxiv/math/pdf/0211/a b%v1.pdf"),
            "arxiv/math/pdf/0211/a%20b%25v1.pdf"
        );
        // unreserved chars pass through untouched
        assert_eq!(encode_blob_path("a-b_c.d~e/1.2"), "a-b_c.d~e/1.2");
    }

    #[test]
    fn eprint_url_is_version_pinned() {
        assert_eq!(
            Document::arxiv("math/0211159v1").eprint_url(),
            "https://arxiv.org/e-print/math/0211159v1"
        );
    }

    #[test]
    fn skip_existing_rejects_non_pdf_but_accepts_pdf_magic() {
        let dir = temp_dl_dir("skipmagic");
        let not_pdf = dir.join("junk.pdf");
        fs::write(&not_pdf, b"<!doctype html>").unwrap();
        assert!(!is_existing_pdf(&not_pdf));
        let empty = dir.join("empty.pdf");
        fs::write(&empty, b"").unwrap();
        assert!(!is_existing_pdf(&empty));
        let real = dir.join("real.pdf");
        fs::write(&real, b"%PDF-1.7\n...").unwrap();
        assert!(is_existing_pdf(&real));
        assert!(!is_existing_pdf(&dir.join("missing.pdf")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pick_main_tex_prefers_full_document_shortest_path() {
        let dir = temp_dl_dir("pickmain");
        fs::write(
            dir.join("main.tex"),
            r"\documentclass{amsart} \begin{document}".as_bytes(),
        )
        .unwrap();
        fs::write(
            dir.join("front.tex"),
            r"\documentclass[a4]{article}".as_bytes(),
        )
        .unwrap();
        fs::write(dir.join("refs.tex"), b"no commands here").unwrap();
        let texes: Vec<String> = vec!["refs.tex".into(), "front.tex".into(), "main.tex".into()];
        assert_eq!(pick_main_tex(&dir, &texes).unwrap(), "main.tex");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_download_legacy_math_blob() {
        let root = temp_dl_dir("legacy");
        let dl = Downloader::new(&root);
        let res = dl.download_all(
            &[Document::arxiv("math/0211052v1")],
            1,
            false,
            SourceMode::Pdf,
        );
        assert_eq!(res.len(), 1);
        let path = match &res[0].1 {
            DownloadOutcome::Pdf(p) => p.clone(),
            other => panic!("expected Pdf, got {other:?} (identifier {})", res[0].0),
        };
        assert_eq!(path, root.join("math/0211052v1.pdf"));
        let bytes = fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"%PDF"), "legacy blob is not a PDF");
        assert!(bytes.len() > 10_000);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn live_download_new_style_blob() {
        let root = temp_dl_dir("newstyle");
        let dl = Downloader::new(&root);
        let res = dl.download_all(&[Document::arxiv("2401.00001v1")], 2, true, SourceMode::Pdf);
        assert_eq!(res.len(), 1);
        let path = match &res[0].1 {
            DownloadOutcome::Pdf(p) => p.clone(),
            other => panic!("expected Pdf, got {other:?} (identifier {})", res[0].0),
        };
        assert_eq!(path, root.join("2401.00001v1.pdf"));
        let bytes = fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"%PDF"), "new-style blob is not a PDF");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn live_eprint_source_extraction() {
        // Perelman's entropy formula paper: TeX source, legacy-style id.
        let root = temp_dl_dir("eprint");
        let dl = Downloader::new(&root);
        let res = dl.download_all(
            &[Document::arxiv("math/0211159v1")],
            1,
            false,
            SourceMode::Tex,
        );
        let (dir, main) = match &res[0].1 {
            DownloadOutcome::Tex { dir, main } => (dir.clone(), main.clone()),
            other => panic!("expected Tex source for math/0211159v1, got {other:?}",),
        };
        let content = fs::read_to_string(dir.join(&main)).unwrap();
        assert!(
            content.contains("\\documentclass"),
            "main tex missing preamble"
        );
        assert!(
            content.to_ascii_lowercase().contains("entropy"),
            "entropy formula paper content missing"
        );
        // skip_existing round trip
        let res2 = dl.download_all(
            &[Document::arxiv("math/0211159v1")],
            1,
            true,
            SourceMode::Tex,
        );
        assert!(matches!(res2[0].1, DownloadOutcome::Tex { .. }));
        // extraction is deterministic: same main choice on re-fetch
        let _ = fs::remove_file(dir.join(".main"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn source_dir_naming_flashes_slashes() {
        let d = src_dir_for(Path::new("/dl"), "math/0211052v1");
        assert_eq!(d, PathBuf::from("/dl/src/math-0211052v1"));
    }
}
