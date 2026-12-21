//! Chunk-score -> document-score aggregation.
//!
//! Retrieval returns per-chunk scores; ranking *documents* needs an
//! aggregation. The two classical ones are both flawed:
//!   max  (== old min-distance)  best single chunk; rewards any long doc
//!                                that happens to contain one lucky chunk.
//!   mean                        punishes long docs (irrelevant chunks dilute
//!                                a genuinely relevant one toward the floor).
//! Default here is top-K mean: mean of the best K chunks. Rewards docs with
//! *several* relevant passages, is length-neutral once len>=K, and reduces
//! to mean for short docs. noisy_or is a probabilistic union of chunk
//! relevances: P(doc relevant) = 1 - prod(1 - P(chunk relevant)); saturating
//! but well-calibrated if scores are in [0,1].
//!
//! Scores are always "higher = more relevant" (callers convert cosine
//! distance to similarity = 1 - distance before aggregating).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocScoreMethod {
    Max,
    Mean,
    TopK,
    NoisyOr,
}

impl DocScoreMethod {
    pub fn parse(s: &str) -> Option<DocScoreMethod> {
        match s.to_ascii_lowercase().as_str() {
            "max" => Some(DocScoreMethod::Max),
            "mean" => Some(DocScoreMethod::Mean),
            "topk" | "top_k" | "topk_mean" => Some(DocScoreMethod::TopK),
            "noisy_or" | "noisy-or" => Some(DocScoreMethod::NoisyOr),
            _ => None,
        }
    }
}

/// Fraction of relevant docs appearing in the top-k of a ranked list.
pub fn recall_at_k(ranked: &[&str], relevant: &[&str], k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let top: std::collections::HashSet<&str> = ranked.iter().copied().take(k).collect();
    let found = relevant.iter().copied().filter(|r| top.contains(r)).count();
    found as f64 / relevant.len() as f64
}

/// 1 / rank of the first relevant hit (0 when absent).
pub fn reciprocal_rank(ranked: &[&str], relevant: &[&str]) -> f64 {
    for (i, id) in ranked.iter().enumerate() {
        if relevant.contains(id) {
            return 1.0 / (i + 1) as f64;
        }
    }
    0.0
}

/// nDCG@k with binary relevance: gains 1 for relevant docs, discount log2(rank+1).
pub fn ndcg_at_k(ranked: &[&str], relevant: &[&str], k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let relset: std::collections::HashSet<&str> = relevant.iter().copied().collect();
    let dcg: f64 = ranked
        .iter()
        .enumerate()
        .take(k)
        .filter(|&(_, id)| relset.contains(id))
        .map(|(i, _)| 1.0 / (i as f64 + 2.0).log2())
        .sum();
    let idcg: f64 = (0..relevant.len().min(k))
        .map(|i| 1.0 / (i as f64 + 2.0).log2())
        .sum();
    if idcg == 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

/// Aggregate a document's chunk scores (higher=better) into one score.
pub fn doc_score(scores: &[f64], method: DocScoreMethod, k: usize) -> f64 {
    if scores.is_empty() {
        return 0.0;
    }
    match method {
        DocScoreMethod::Max => scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        DocScoreMethod::Mean => scores.iter().sum::<f64>() / scores.len() as f64,
        DocScoreMethod::TopK => {
            let mut v = scores.to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            let kk = k.max(1).min(v.len());
            v[..kk].iter().sum::<f64>() / kk as f64
        }
        DocScoreMethod::NoisyOr => {
            let one_minus = scores
                .iter()
                .map(|s| 1.0 - s.clamp(0.0, 1.0))
                .fold(1.0, |a, b| a * b);
            1.0 - one_minus
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_picks_best_single_chunk() {
        let s = [0.2, 0.9, 0.3];
        assert_eq!(doc_score(&s, DocScoreMethod::Max, 5), 0.9);
    }

    #[test]
    fn mean_dilutes_a_buried_hit() {
        // one great chunk in a long doc: mean buries it
        let long: Vec<f64> = std::iter::once(0.9)
            .chain(std::iter::repeat_n(0.1, 19))
            .collect();
        assert!(doc_score(&long, DocScoreMethod::Mean, 5) < 0.15);
    }

    #[test]
    fn topk_recognizes_multi_hit_docs_without_length_penalty() {
        // 3 strong chunks buried in 17 weak ones -> topk sees the hits
        let mut multi: Vec<f64> = vec![0.85, 0.8, 0.75];
        multi.extend(std::iter::repeat_n(0.1, 17));
        // single-hit long doc
        let mut single: Vec<f64> = vec![0.86];
        single.extend(std::iter::repeat_n(0.1, 19));
        let m = DocScoreMethod::TopK;
        assert!(doc_score(&multi, m, 5) > doc_score(&single, m, 5));
    }

    #[test]
    fn topk_reduces_to_mean_for_short_docs() {
        let s = [0.4, 0.6, 0.8];
        assert!((doc_score(&s, DocScoreMethod::TopK, 5) - 0.6).abs() < 1e-9);
    }

    #[test]
    fn noisy_or_saturates_and_beats_single_hit() {
        let single = [0.8];
        let two = [0.6, 0.6];
        assert!((doc_score(&single, DocScoreMethod::NoisyOr, 5) - 0.8).abs() < 1e-9);
        // 0.6 + 0.6 independent hits -> 1 - 0.4*0.4 = 0.84
        assert!((doc_score(&two, DocScoreMethod::NoisyOr, 5) - 0.84).abs() < 1e-9);
        assert!(
            doc_score(&two, DocScoreMethod::NoisyOr, 5)
                > doc_score(&single, DocScoreMethod::NoisyOr, 5)
        );
    }

    #[test]
    fn empty_scores_is_zero() {
        for m in [
            DocScoreMethod::Max,
            DocScoreMethod::Mean,
            DocScoreMethod::TopK,
            DocScoreMethod::NoisyOr,
        ] {
            assert_eq!(doc_score(&[], m, 5), 0.0);
        }
    }

    // ---- ranking quality metrics (binary relevance) ----

    #[test]
    fn recall_and_mrr_hand_computed() {
        let ranked = ["a", "b", "c", "d"];
        let rel = ["c", "z"];
        // 'c' is in top 4 but 'z' never appears: recall@4 = 1/2 by definition
        assert!((recall_at_k(&ranked, &rel, 4) - 0.5).abs() < 1e-9);
        // 'c' sits at rank 3, so nothing relevant is in the top 2
        assert_eq!(recall_at_k(&ranked, &rel, 2), 0.0);
        // relevant present in ranking -> recall 1.0
        assert!((recall_at_k(&ranked, &["c"], 4) - 1.0).abs() < 1e-9);
        // first relevant at rank 3 -> mrr = 1/3
        assert!((reciprocal_rank(&ranked, &rel) - 1.0 / 3.0).abs() < 1e-9);
        // nothing relevant -> both zero
        assert_eq!(recall_at_k(&ranked, &["q"], 4), 0.0);
        assert_eq!(reciprocal_rank(&ranked, &["q"]), 0.0);
    }

    #[test]
    fn ndcg_hand_computed_binary() {
        // one relevant doc at rank 3 of k=3: dcg = 1/log2(4) = 0.5; idcg = 1
        let ranked = ["a", "b", "c"];
        let rel = ["c"];
        assert!((ndcg_at_k(&ranked, &rel, 3) - 0.5).abs() < 1e-9);
        // relevant first -> 1.0
        assert!((ndcg_at_k(&["c", "a", "b"], &rel, 3) - 1.0).abs() < 1e-9);
        // two relevant at ranks 2,3 of k=3:
        //   dcg  = 1/log2(3) + 1/log2(4) = 0.6309 + 0.5
        //   idcg = 1/log2(2) + 1/log2(3) = 1 + 0.6309
        let rel2 = ["b", "c"];
        let expected = (1.0 / 3.0f64.log2() + 1.0 / 4.0f64.log2())
            / (1.0 / 2.0f64.log2() + 1.0 / 3.0f64.log2());
        assert!((ndcg_at_k(&ranked, &rel2, 3) - expected).abs() < 1e-6);
        // empty relevance set -> 0 by convention
        assert_eq!(ndcg_at_k(&ranked, &[], 3), 0.0);
    }
}
