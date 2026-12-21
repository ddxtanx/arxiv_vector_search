//! LaTeX -> plain-text stripping for arXiv e-print sources.
//!
//! Why: PDF text extraction of math papers is lossy and, per this repo's
//! own benchmarks, *unfixable* for pre-2007 custom-encoded fonts (every PDF
//! engine mangles the glyphs). arXiv ships the original TeX source for most
//! papers as e-print tarballs, so the lossy step can be skipped entirely.
//!
//! This module converts a LaTeX document (with an \input/\include resolver
//! supplied by the caller) into plain text suitable for embedding:
//! - comments removed, preamble dropped (\title captured),
//! - \input/\include inlined (cycle-guarded),
//! - sectioning commands -> SECTION_MARK-prefixed headings (used for
//!   structure-aware chunking),
//! - ~150 common math macros transliterated to words (\alpha -> "alpha",
//!   \forall -> "for every", \frac{a}{b} -> "a over b", x_1 -> "x sub 1",
//!   2^n -> "2 to the power n") because text embedding models read words,
//!   not TeX syntax,
//! - citations/labels/references dropped (they are corpus-local keys),
//! - \begin{theorem}/\begin{abstract}... become labeled text,
//! - theorem-like environments keep a spoken marker.
//!
//! Deterministic by construction: same input bytes + same resolver =>
//! same output, which the rerank-refetch path depends on.

use std::collections::HashSet;

pub const SECTION_MARK: char = '\u{1}';

#[derive(Debug, Clone)]
pub struct TexSection {
    pub title: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct TexDoc {
    pub title: Option<String>,
    pub sections: Vec<TexSection>,
}

/// Resolve an \input{f}/\include{f} name to file contents (None = unresolvable;
/// the name is then dropped). The resolver must be deterministic.
pub type Resolver<'a> = &'a dyn Fn(&str) -> Option<String>;

fn is_cmd_char(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// Remove unescaped % comments (through and including the end of line).
/// Backslash runs are parity-correct: an odd number of backslashes escapes.
pub fn strip_comments(src: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            // Emit the backslash, and the following char verbatim if present
            // (so \%, \\, \{ survive comment scanning untouched).
            out.push(c);
            i += 1;
            if i < chars.len() {
                out.push(chars[i]);
                i += 1;
            }
            continue;
        }
        if c == '%' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            if i < chars.len() {
                i += 1; // the newline is consumed by the comment too (LaTeX semantics)
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Transliteration table for the most common math macros in arXiv papers.
fn math_word(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "alpha" => "alpha",
        "beta" => "beta",
        "gamma" => "gamma",
        "delta" => "delta",
        "epsilon" => "epsilon",
        "varepsilon" => "epsilon",
        "zeta" => "zeta",
        "eta" => "eta",
        "theta" => "theta",
        "vartheta" => "theta",
        "iota" => "iota",
        "kappa" => "kappa",
        "lambda" => "lambda",
        "mu" => "mu",
        "nu" => "nu",
        "xi" => "xi",
        "pi" => "pi",
        "varrho" => "rho",
        "rho" => "rho",
        "sigma" => "sigma",
        "tau" => "tau",
        "upsilon" => "upsilon",
        "phi" => "phi",
        "varphi" => "phi",
        "chi" => "chi",
        "psi" => "psi",
        "omega" => "omega",
        "Gamma" => "Gamma",
        "Delta" => "Delta",
        "Theta" => "Theta",
        "Lambda" => "Lambda",
        "Xi" => "Xi",
        "Pi" => "Pi",
        "Sigma" => "Sigma",
        "Upsilon" => "Upsilon",
        "Phi" => "Phi",
        "Psi" => "Psi",
        "Omega" => "Omega",
        "hbar" => "h bar",
        "ell" => "ell",
        "Re" => "real part",
        "Im" => "imaginary part",
        "in" => "in",
        "notin" => "not in",
        "ni" => "contains",
        "subset" => "is a subset of",
        "subseteq" => "is a subset of or equal to",
        "supset" => "is a superset of",
        "supseteq" => "is a superset of or equal to",
        "cup" => "union",
        "cap" => "intersection",
        "setminus" => "without",
        "emptyset" => "the empty set",
        "varnothing" => "the empty set",
        "forall" => "for every",
        "exists" => "there exists",
        "nexists" => "there does not exist",
        "land" => "and",
        "lor" => "or",
        "lnot" => "not",
        "neg" => "not",
        "to" => "to",
        "mapsto" => "maps to",
        "rightarrow" => "to",
        "longrightarrow" => "to",
        "leftarrow" => "from",
        "gets" => "from",
        "leftrightarrow" => "if and only if",
        "iff" => "if and only if",
        "implies" => "implies",
        "impliedby" => "is implied by",
        "leq" => "is at most",
        "le" => "is at most",
        "geq" => "is at least",
        "ge" => "is at least",
        "neq" => "is not equal to",
        "ne" => "is not equal to",
        "equiv" => "is equivalent to",
        "approx" => "is approximately",
        "cong" => "is congruent to",
        "sim" => "is similar to",
        "simeq" => "is equivalent to",
        "propto" => "is proportional to",
        "mid" => "such that",
        "nmid" => "does not divide",
        "parallel" => "is parallel to",
        "perp" => "is perpendicular to",
        "partial" => "partial",
        "nabla" => "gradient of",
        "infty" => "infinity",
        "cdot" => "times",
        "times" => "times",
        "div" => "divided by",
        "pm" => "plus or minus",
        "mp" => "minus or plus",
        "ast" => "star",
        "star" => "star",
        "circ" => "composed with",
        "bullet" => "bullet",
        "oplus" => "direct sum",
        "ominus" => "minus",
        "otimes" => "tensor product",
        "wedge" => "wedge",
        "vee" => "join",
        "dagger" => "dagger",
        "triangle" => "triangle",
        "angle" => "angle",
        "prime" => "prime",
        "sum" => "sum over",
        "prod" => "product over",
        "int" => "integral of",
        "iint" => "integral over",
        "oint" => "contour integral of",
        "lim" => "limit of",
        "limsup" => "limit superior of",
        "liminf" => "limit inferior of",
        "sup" => "supremum",
        "inf" => "infimum",
        "max" => "maximum",
        "min" => "minimum",
        "ldots" => "and so on",
        "cdots" => "and so on",
        "vdots" => "and so on",
        "dots" => "and so on",
        "dotsb" => "and so on",
        "dotsc" => "and so on",
        "hat" => "", // handled specially
        "bar" => "", // handled specially
        "vec" => "", // handled specially
        "langle" => "open angle bracket",
        "rangle" => "close angle bracket",
        "lVert" => "norm of",
        "rVert" => "norm",
        "lfloor" => "floor of",
        "rfloor" => "floor",
        "lceil" => "ceiling of",
        "rceil" => "ceiling",
        _ => return None,
    })
}

/// Commands whose whole argument list is dropped (packages, layout, refs).
fn drop_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "usepackage"
            | "RequirePackage"
            | "documentclass"
            | "bibliographystyle"
            | "tableofcontents"
            | "maketitle"
            | "thispagestyle"
            | "pagestyle"
            | "pagenumbering"
            | "addcontentsline"
            | "newpage"
            | "clearpage"
            | "cleardoublepage"
            | "linebreak"
            | "pagebreak"
            | "nopagebreak"
            | "vspace"
            | "hspace"
            | "smallskip"
            | "medskip"
            | "bigskip"
            | "noindent"
            | "centering"
            | "raggedright"
            | "raggedleft"
            | "protect"
            | "label"
            | "index"
            | "glossary"
            | "nocite"
            | "vphantom"
            | "hphantom"
            | "phantom"
            | "smash"
            | "nonumber"
            | "notag"
            | "allowdisplaybreaks"
            | "theoremstyle"
            | "newtheorem"
            | "renewcommand"
            | "providecommand"
            | "DeclareRobustCommand"
            | "DeclareMathOperator"
            | "date"
            | "subjectclass"
            | "subjclass"
    )
}

/// Commands handled like definitions: consume and drop all following groups.
fn def_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "newcommand"
            | "renewcommand"
            | "providecommand"
            | "DeclareRobustCommand"
            | "DeclareMathOperator"
            | "def"
            | "edef"
            | "xdef"
            | "gdef"
            | "let"
            | "newenvironment"
            | "renewenvironment"
            | "newtheorem"
            | "theoremstyle"
    )
}

/// Citation-style commands: consume all args, emit nothing.
fn cite_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "cite"
            | "citep"
            | "citet"
            | "citep*"
            | "citet*"
            | "citealt"
            | "citealp"
            | "citeauthor"
            | "citelist"
            | "citeyear"
            | "citenum"
            | "nocite"
            | "eqref"
            | "ref"
            | "pageref"
            | "autoref"
            | "cref"
            | "Cref"
            | "hyperref"
    )
}

/// Commands whose (concatenated brace-group) content is kept as text.
fn keep_content_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "textbf"
            | "textit"
            | "emph"
            | "texttt"
            | "textsc"
            | "textrm"
            | "textsf"
            | "text"
            | "textnormal"
            | "mbox"
            | "operatorname"
            | "boldsymbol"
            | "mathit"
            | "mathbf"
            | "mathrm"
            | "mathsf"
            | "mathtt"
            | "mathcal"
            | "mathbb"
            | "mathfrak"
            | "mathscr"
            | "underline"
            | "uline"
            | "href"
            | "url"
            | "path"
            | "parbox"
            | "minipage"
            | "footnote"
            | "tag"
    )
}

/// Single-argument wrappers rendered as word-suffixes.
fn suffix_cmd(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "hat" | "widehat" => "-hat",
        "tilde" | "widetilde" => "-tilde",
        "bar" | "overline" => "-bar",
        "vec" | "overrightarrow" => " vector",
        "check" | "widecheck" => "-check",
        "breve" => "-breve",
        "dot" => "-dot",
        "ddot" => "-ddot",
        "acute" => "-acute",
        "grave" => "-grave",
        "mathring" => "-ring",
        _ => return None,
    })
}

/// Environments whose name becomes a spoken label line.
fn env_label(env: &str) -> Option<&'static str> {
    Some(match env {
        "abstract" => "Abstract",
        "theorem" => "Theorem.",
        "thm" => "Theorem.",
        "lemma" => "Lemma.",
        "lem" => "Lemma.",
        "proposition" => "Proposition.",
        "prop" => "Proposition.",
        "corollary" => "Corollary.",
        "cor" => "Corollary.",
        "definition" => "Definition.",
        "defn" => "Definition.",
        "remark" => "Remark.",
        "rmk" => "Remark.",
        "example" => "Example.",
        "ex" => "Example.",
        "proof" => "Proof.",
        "pf" => "Proof.",
        "conjecture" => "Conjecture.",
        "conj" => "Conjecture.",
        "notation" => "Notation.",
        "problem" => "Problem.",
        "question" => "Question.",
        "exercise" => "Exercise.",
        "algorithm" => "Algorithm.",
        "claim" => "Claim.",
        "summary" => "Summary.",
        "acknowledgments" | "acknowledgements" | "ack" => "Acknowledgments.",
        _ => return None,
    })
}

/// Environments dropped entirely (including bodies when they are graphics).
fn drop_env(env: &str) -> bool {
    matches!(
        env,
        "tikzpicture" | "pgfpicture" | "pspicture" | "asy" | "verbatim"
    )
}

struct Ctx<'a> {
    resolve: Resolver<'a>,
    visiting: HashSet<String>,
    doc_title: Option<String>,
    depth: usize,
}

impl<'a> Ctx<'a> {
    /// If src[i] == '{', return the inner content (recursively processed at
    /// current ctx for keep paths that call process() themselves) + end index.
    fn read_group(chars: &[char], i: usize) -> Option<(String, usize)> {
        if i >= chars.len() || chars[i] != '{' {
            return None;
        }
        let mut depth = 0usize;
        let mut j = i;
        let start = i + 1;
        while j < chars.len() {
            let c = chars[j];
            if c == '\\' {
                j += 2; // skip escaped char
                continue;
            }
            if c == '{' {
                depth += 1;
            } else if c == '}' {
                depth -= 1;
                if depth == 0 {
                    return Some((chars[start..j].iter().collect(), j + 1));
                }
            }
            j += 1;
        }
        // unterminated: take the rest
        Some((chars[start..].iter().collect(), chars.len()))
    }

    /// Optional [bracketed] argument: consume, return Some(content).
    fn read_opt(chars: &[char], i: usize) -> Option<(String, usize)> {
        if i >= chars.len() || chars[i] != '[' {
            return None;
        }
        let mut depth = 0usize;
        let mut j = i;
        let start = i + 1;
        while j < chars.len() {
            let c = chars[j];
            if c == '\\' {
                j += 2;
                continue;
            }
            if c == '[' {
                depth += 1;
            } else if c == ']' {
                depth -= 1;
                if depth == 0 {
                    return Some((chars[start..j].iter().collect(), j + 1));
                }
            }
            j += 1;
        }
        Some((chars[start..].iter().collect(), chars.len()))
    }

    fn skip_ws(chars: &[char], mut i: usize) -> usize {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        i
    }

    /// Consume and drop all immediately-following {..} and [..] groups.
    fn drop_args(&mut self, chars: &[char], mut i: usize) -> usize {
        loop {
            let j = Self::skip_ws(chars, i);
            if j >= chars.len() {
                return i;
            }
            if chars[j] == '{' {
                if let Some((_, end)) = Self::read_group(chars, j) {
                    i = end;
                    continue;
                }
                return i;
            }
            if chars[j] == '[' {
                if let Some((_, end)) = Self::read_opt(chars, j) {
                    i = end;
                    continue;
                }
                return i;
            }
            return i;
        }
    }

    /// Collect all immediately-following brace-group contents (brackets dropped).
    fn keep_args(&mut self, chars: &[char], mut i: usize) -> (Vec<String>, usize) {
        let mut args = Vec::new();
        loop {
            let j = Self::skip_ws(chars, i);
            if j >= chars.len() {
                return (args, i);
            }
            if chars[j] == '{' {
                if let Some((g, end)) = Self::read_group(chars, j) {
                    args.push(g);
                    i = end;
                    continue;
                }
                return (args, i);
            }
            if chars[j] == '[' {
                if let Some((_, end)) = Self::read_opt(chars, j) {
                    i = end;
                    continue;
                }
                return (args, i);
            }
            return (args, i);
        }
    }

    /// Find the matching \end{name] for a \begin at position `i` (index of the
    /// 'n' end of "\begin" already consumed, after the {name} was read).
    fn find_env_end(&self, chars: &[char], mut i: usize, env: &str) -> (usize, usize) {
        let mut depth = 1usize;
        while i < chars.len() {
            if chars[i] == '\\' && i + 5 < chars.len() {
                let tail: String = chars[i + 1..(i + 1 + 5).min(chars.len())].iter().collect();
                if tail == "begin" {
                    let j = Self::skip_ws(chars, i + 6);
                    if let Some((name, end)) = Self::read_group(chars, j) {
                        if name.trim() == env {
                            depth += 1;
                        }
                        i = end;
                        continue;
                    }
                }
                if tail == "end" {
                    let j = Self::skip_ws(chars, i + 4);
                    if let Some((name, end)) = Self::read_group(chars, j) {
                        if name.trim() == env {
                            depth -= 1;
                            if depth == 0 {
                                return (i, end);
                            }
                        }
                        i = end;
                        continue;
                    }
                }
            }
            i += 1;
        }
        (chars.len(), chars.len())
    }

    fn expand_input(&mut self, name: &str) -> Option<String> {
        let key = name.trim().to_string();
        if key.is_empty() || !self.visiting.insert(key.clone()) {
            return None; // cycle guard
        }
        let text = (self.resolve)(&key).or_else(|| (self.resolve)(&format!("{key}.tex")))?;
        let src = strip_comments(&text);
        let chars: Vec<char> = src.chars().collect();
        let out = self.process(&chars);
        self.visiting.remove(&key);
        Some(out)
    }

    fn process(&mut self, chars: &[char]) -> String {
        self.depth += 1;
        if self.depth > 24 {
            self.depth -= 1;
            return String::new(); // runaway nesting guard
        }
        let mut out = String::with_capacity(chars.len());
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            if c == '\\' {
                // command
                let mut j = i + 1;
                if j < chars.len() && is_cmd_char(chars[j]) {
                    let start = j;
                    while j < chars.len() && is_cmd_char(chars[j]) {
                        j += 1;
                    }
                    let cmd: String = chars[start..j].iter().collect();
                    i = self.handle_named_cmd(&cmd, chars, j, &mut out);
                    continue;
                } else if j < chars.len() {
                    // single non-letter command
                    let nc = chars[j];
                    match nc {
                        ',' | ';' | ':' | '!' => i = j + 1, // thin spaces: drop
                        '%' | '$' | '&' | '#' | '_' | '{' | '}' => {
                            out.push(nc);
                            i = j + 1;
                        }
                        '\\' => {
                            out.push('\n');
                            i = j + 1;
                        }
                        '~' => {
                            out.push(' ');
                            i = j + 1;
                        }
                        '[' => {
                            out.push('\n');
                            i = j + 1;
                        }
                        ']' => {
                            out.push('\n');
                            i = j + 1;
                        }
                        '(' => {
                            out.push(' ');
                            i = j + 1;
                        }
                        ')' => {
                            out.push(' ');
                            i = j + 1;
                        }
                        _ => {
                            i = j + 1;
                        }
                    }
                    continue;
                } else {
                    i = j;
                    continue;
                }
            }
            match c {
                '$' => {
                    out.push(' ');
                    i += 1;
                }
                '^' | '_' => {
                    // x^2 / x^{2} / x_n -> "x to the power 2" / "x sub n"
                    let word = if c == '^' { " to the power " } else { " sub " };
                    let mut k = i + 1;
                    if k < chars.len() && chars[k] == '{' {
                        if let Some((g, end)) = Self::read_group(chars, k) {
                            out.push_str(word);
                            let gc: Vec<char> = g.chars().collect();
                            out.push_str(&self.process(&gc));
                            out.push(' ');
                            i = end;
                            continue;
                        }
                    }
                    if k < chars.len() && chars[k] == '\\' {
                        // \alpha etc
                        k += 1;
                        let start = k;
                        while k < chars.len() && is_cmd_char(chars[k]) {
                            k += 1;
                        }
                        let cmd: String = chars[start..k].iter().collect();
                        if let Some(w) = math_word(&cmd) {
                            out.push_str(word);
                            out.push_str(w);
                            out.push(' ');
                            i = k;
                            continue;
                        }
                        out.push(' ');
                        i = k;
                        continue;
                    }
                    if k < chars.len() {
                        out.push_str(word);
                        out.push(chars[k]);
                        out.push(' ');
                        i = k + 1;
                        continue;
                    }
                    i += 1;
                }
                '{' | '}' => {
                    out.push(' ');
                    i += 1;
                }
                '&' => {
                    out.push_str(", ");
                    i += 1;
                }
                '~' => {
                    out.push(' ');
                    i += 1;
                }
                _ => {
                    out.push(c);
                    i += 1;
                }
            }
        }
        self.depth -= 1;
        out
    }

    /// Handle `\cmd` (already consumed through index `i`); return new index.
    fn handle_named_cmd(
        &mut self,
        cmd: &str,
        chars: &[char],
        mut i: usize,
        out: &mut String,
    ) -> usize {
        // consume a following star (section*, cite*)
        if i < chars.len() && chars[i] == '*' {
            i += 1;
        }
        match cmd {
            "title" => {
                let (args, ni) = self.keep_args(chars, i);
                if let Some(g) = args.first() {
                    let gc: Vec<char> = g.chars().collect();
                    let t = self.process(&gc);
                    if self.doc_title.is_none() {
                        self.doc_title = Some(t.trim().to_string());
                    }
                }
                return ni;
            }
            "author" | "authors" => {
                let (_, ni) = self.keep_args(chars, i);
                return ni;
            }
            "begin" => {
                let j = Self::skip_ws(chars, i);
                let (env, ni) = match Self::read_group(chars, j) {
                    Some((g, e)) => (g.trim().to_string(), e),
                    None => return j,
                };
                if env == "document" {
                    let (end, after) = self.find_env_end(chars, ni, "document");
                    let body: Vec<char> = chars[ni..end].to_vec();
                    let processed = self.process(&body);
                    out.push_str(&processed);
                    return after;
                }
                if drop_env(&env) {
                    let (_end, after) = self.find_env_end(chars, ni, &env);
                    return after;
                }
                let (end, after) = self.find_env_end(chars, ni, &env);
                let body: Vec<char> = chars[ni..end].to_vec();
                let processed = self.process(&body);
                if let Some(lbl) = env_label(&env) {
                    out.push('\n');
                    out.push_str(lbl);
                    out.push('\n');
                }
                out.push_str(&processed);
                return after;
            }
            "end" => {
                // orphan \end (its \begin was consumed by find_env_end)
                let j = Self::skip_ws(chars, i);
                return match Self::read_group(chars, j) {
                    Some((_, e)) => e,
                    None => j,
                };
            }
            "section" | "subsection" | "subsubsection" | "part" | "chapter" | "paragraph"
            | "subparagraph" | "appendix" | "section*" => {
                let ni = match Self::read_opt(chars, Self::skip_ws(chars, i)) {
                    Some((_, e)) => e,
                    None => i,
                };
                let j = Self::skip_ws(chars, ni);
                if let Some((g, end)) = Self::read_group(chars, j) {
                    let gc: Vec<char> = g.chars().collect();
                    let t = self.process(&gc);
                    out.push('\n');
                    out.push(SECTION_MARK);
                    out.push_str(t.trim());
                    out.push_str("\n\n");
                    return end;
                }
                return j;
            }
            "input" | "include" => {
                let (args, ni) = self.keep_args(chars, i);
                if let Some(name) = args.first() {
                    if let Some(text) = self.expand_input(name) {
                        out.push('\n');
                        out.push_str(&text);
                        out.push('\n');
                    }
                }
                return ni;
            }
            "bibliography" => {
                let (args, ni) = self.keep_args(chars, i);
                // inline the .bbl files if resolvable; they are real text.
                let mut any = false;
                if let Some(names) = args.first() {
                    for n in names.split(',') {
                        if let Some(text) = self.expand_input(n.trim()) {
                            if !any {
                                out.push('\n');
                                out.push(SECTION_MARK);
                                out.push_str("References\n\n");
                                any = true;
                            }
                            out.push_str(&text);
                            out.push('\n');
                        }
                    }
                }
                return ni;
            }
            "bibitem" => {
                let (_, ni) = self.keep_args(chars, i);
                out.push_str("\n- ");
                return ni;
            }
            "caption" => {
                let (args, ni) = self.keep_args(chars, i);
                out.push_str("\nCaption: ");
                for a in &args {
                    let gc: Vec<char> = a.chars().collect();
                    out.push_str(&self.process(&gc));
                }
                out.push('\n');
                return ni;
            }
            "item" => {
                // optional label argument \item[x]
                let j = Self::skip_ws(chars, i);
                let ni = match Self::read_opt(chars, j) {
                    Some((_, e)) => e,
                    None => i,
                };
                out.push_str("\n- ");
                return ni;
            }
            "frac" | "dfrac" | "tfrac" => {
                let (args, ni) = self.keep_args(chars, i);
                let mut parts = Vec::new();
                for a in &args {
                    let gc: Vec<char> = a.chars().collect();
                    parts.push(self.process(&gc));
                }
                if parts.len() == 2 {
                    out.push_str(&format!(
                        "({}) over ({}) ",
                        parts[0].trim(),
                        parts[1].trim()
                    ));
                } else {
                    for p in parts {
                        out.push_str(&p);
                    }
                }
                return ni;
            }
            "binom" | "dbinom" => {
                let (args, ni) = self.keep_args(chars, i);
                let mut parts = Vec::new();
                for a in &args {
                    let gc: Vec<char> = a.chars().collect();
                    parts.push(self.process(&gc));
                }
                if parts.len() == 2 {
                    out.push_str(&format!(
                        "({} choose {}) ",
                        parts[0].trim(),
                        parts[1].trim()
                    ));
                }
                return ni;
            }
            "sqrt" => {
                // optional index \sqrt[3]{x}
                let j = Self::skip_ws(chars, i);
                let (idx, ni) = match Self::read_opt(chars, j) {
                    Some((g, e)) => (Some(g), e),
                    None => (None, i),
                };
                let (args, ni2) = self.keep_args(chars, ni);
                if let Some(a) = args.first() {
                    let gc: Vec<char> = a.chars().collect();
                    let body = self.process(&gc);
                    if let Some(ix) = idx {
                        out.push_str(&format!("the {}th root of ({}) ", ix.trim(), body.trim()));
                    } else {
                        out.push_str(&format!("square root of ({}) ", body.trim()));
                    }
                }
                return ni2;
            }
            "text" => {
                let (args, ni) = self.keep_args(chars, i);
                for a in &args {
                    let gc: Vec<char> = a.chars().collect();
                    out.push_str(&self.process(&gc));
                }
                return ni;
            }
            _ => {}
        }
        if def_cmd(cmd) {
            return self.drop_args(chars, i);
        }
        if drop_cmd(cmd) {
            return self.drop_args(chars, i);
        }
        if cite_cmd(cmd) {
            // consume refs/optional args; drop the keys, keep a bare pointer for eqref
            let keep = matches!(
                cmd,
                "eqref" | "ref" | "pageref" | "autoref" | "cref" | "Cref"
            );
            let (args, ni) = self.keep_args(chars, i);
            if keep && !args.is_empty() {
                out.push_str("(see reference) ");
            }
            return ni;
        }
        if let Some(sfx) = suffix_cmd(cmd) {
            let (args, ni) = self.keep_args(chars, i);
            let mut last = String::new();
            for a in &args {
                let gc: Vec<char> = a.chars().collect();
                last = self.process(&gc);
            }
            if cmd == "vec" {
                out.push_str(&format!("vector {} ", last.trim()));
            } else {
                out.push_str(&format!("{}{} ", last.trim(), sfx));
            }
            return ni;
        }
        if keep_content_cmd(cmd) {
            let (args, ni) = self.keep_args(chars, i);
            for a in &args {
                let gc: Vec<char> = a.chars().collect();
                out.push(' ');
                out.push_str(&self.process(&gc));
                out.push(' ');
            }
            return ni;
        }
        if cmd == "left" || cmd == "right" {
            // drop the delimiter token that follows (may itself be a command)
            let j = Self::skip_ws(chars, i);
            if j < chars.len() && chars[j] == '\\' {
                let mut k = j + 1;
                if k < chars.len() && is_cmd_char(chars[k]) {
                    while k < chars.len() && is_cmd_char(chars[k]) {
                        k += 1;
                    }
                } else if k < chars.len() {
                    k += 1;
                }
                return k;
            }
            if j < chars.len() {
                return j + 1;
            }
            return j;
        }
        if cmd.starts_with("big") || cmd.starts_with("Big") || cmd.starts_with("bigg") {
            return i;
        }
        // known transliteration
        if let Some(w) = math_word(cmd) {
            out.push(' ');
            out.push_str(w);
            out.push(' ');
            return i;
        }
        // unknown command: keep brace-group content, drop the name
        let (args, ni) = self.keep_args(chars, i);
        for a in &args {
            let gc: Vec<char> = a.chars().collect();
            out.push(' ');
            out.push_str(&self.process(&gc));
            out.push(' ');
        }
        ni
    }
}

fn collapse_ws(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank_run = 0usize;
    for line in text.lines() {
        let mut line_out = String::new();
        let mut prev_space = false;
        for c in line.chars() {
            if c == ' ' || c == '\t' {
                if !prev_space {
                    line_out.push(' ');
                }
                prev_space = true;
            } else {
                line_out.push(c);
                prev_space = false;
            }
        }
        let trimmed = line_out.trim_end().to_string();
        if trimmed.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            out.push_str(&trimmed);
            out.push('\n');
        }
    }
    out
}

/// Strip a LaTeX main file into a structured plain-text document.
pub fn strip_tex(main_tex: &str, resolve: Resolver) -> TexDoc {
    let src = strip_comments(main_tex);
    let chars: Vec<char> = src.chars().collect();
    let mut ctx = Ctx {
        resolve,
        visiting: HashSet::new(),
        doc_title: None,
        depth: 0,
    };
    let processed = ctx.process(&chars);
    let cleaned = collapse_ws(&processed);

    // Split into sections at SECTION_MARK.
    let mut sections: Vec<TexSection> = Vec::new();
    let mut cur_title: Option<String> = None;
    let mut cur_text = String::new();
    for seg in cleaned.split(SECTION_MARK) {
        let seg = seg.trim_matches('\n');
        if cur_text.trim().is_empty() && cur_title.is_none() {
            // first segment: pre-section text (front matter, abstract)
            cur_text = seg.to_string();
        } else {
            // a segment starts with its title line
            let (title, body) = match seg.split_once('\n') {
                Some((t, b)) => (Some(t.trim().to_string()), b.trim().to_string()),
                None => (Some(seg.trim().to_string()), String::new()),
            };
            sections.push(TexSection {
                title: cur_title.take(),
                text: std::mem::take(&mut cur_text),
            });
            cur_title = title;
            cur_text = body;
        }
    }
    sections.push(TexSection {
        title: cur_title.take(),
        text: cur_text,
    });
    sections.retain(|s| !s.text.trim().is_empty());

    TexDoc {
        title: ctx.doc_title.clone(),
        sections,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
% This is a comment with a fake \percent \% inside
\documentclass[12pt]{amsart}
\usepackage{amsmath,amssymb}
\newcommand{\abs}[1]{\left\lvert #1\right\rvert}
\title{Moduli Spaces of Vector Bundles}
\author{A. Mathematician}
\begin{document}
\maketitle
\begin{abstract}
We classify stable bundles on a curve $C$ of genus $g \geq 2$.
\end{abstract}
\section{Introduction}
Let $X$ be a variety \cite{key1} with $\pi_1(X)$ finite for every $\alpha \in \Omega$.
The ratio $\frac{a+b}{c}$ satisfies $2^n$ and $x_1 \leq y$. % trailing comment
\footnote{See the appendix for details.}
\begin{theorem}[Main]
For all such $X$, the moduli space is compact.
\end{theorem}
\input{sect2}
\end{document}
"#;

    fn resolve_none(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn comments_and_escapes() {
        let s = strip_comments("a % comment\nb \\%c\\\\d %x\ny");
        assert_eq!(s, "a b \\%c\\\\d y");
    }

    #[test]
    fn strip_core_semantics() {
        let doc = strip_tex(SAMPLE, &resolve_none);
        assert_eq!(
            doc.title.as_deref(),
            Some("Moduli Spaces of Vector Bundles")
        );
        // preamble noise gone
        let all: String = doc
            .sections
            .iter()
            .map(|s| s.text.clone())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!all.contains("amsmath"), "package names leaked: {all}");
        assert!(!all.contains("left| #1|"), "newcommand body leaked");
        assert!(!all.contains("key1"), "cite keys leaked");
        // abstract section captured
        assert!(all.contains("classify stable bundles"));
        // math transliterations
        assert!(all.contains("genus g is at least 2"), "got: {all}");
        assert!(all.contains("for every") && all.contains("alpha") && all.contains("Omega"));
        assert!(all.contains("(a+b) over (c)"), "frac: {all}");
        assert!(all.contains("to the power n"), "superscript: {all}");
        assert!(all.contains("x sub 1"), "subscript: {all}");
        assert!(
            all.contains("See the appendix for details"),
            "footnote dropped"
        );
        assert!(all.contains("Theorem."));
        assert!(all.contains("moduli space is compact"));
        // section splitting: intro section titled
        let titles: Vec<String> = doc
            .sections
            .iter()
            .filter_map(|s| s.title.clone())
            .collect();
        assert!(
            titles.iter().any(|t| t.contains("Introduction")),
            "titles {titles:?}"
        );
    }

    #[test]
    fn input_resolved_recursively_with_cycle_guard() {
        let main = r#"\documentclass{article}\begin{document}\section{A}
main text \input{partb}
\end{document}"#;
        let files = std::collections::HashMap::from([
            (
                "partb".to_string(),
                r"part b text \input{partb} done".to_string(),
            ), // cycle
        ]);
        let doc = strip_tex(main, &|n| files.get(n).cloned());
        let all: String = doc.sections.iter().map(|s| s.text.clone()).collect();
        assert!(all.contains("main text"));
        assert!(all.contains("part b text"));
        assert_eq!(
            all.matches("part b text").count(),
            1,
            "cycle expanded twice"
        );
    }

    #[test]
    fn math_symbol_table_spot_checks() {
        let d = strip_tex(
            r#"\begin{document}$\forall x \exists y\ x \in A \cup B \cap C$\end{document}"#,
            &resolve_none,
        );
        let t = &d.sections[0].text;
        assert!(t.contains("for every") && t.contains("there exists"));
        assert!(t.contains("union") && t.contains("intersection"));
    }

    #[test]
    fn unknown_command_keeps_content() {
        let d = strip_tex(
            r#"\begin{document}\fooBar{kept content} tail\end{document}"#,
            &resolve_none,
        );
        assert!(d.sections[0].text.contains("kept content"));
    }

    #[test]
    fn nested_envs_balanced() {
        let d = strip_tex(
            r#"\begin{document}\begin{theorem}Outer
\begin{proof}Inner proof.\end{proof}
\end{theorem}
After theorem.\end{document}"#,
            &resolve_none,
        );
        let t = &d.sections[0].text;
        assert!(
            t.contains("Theorem.") && t.contains("Inner proof.") && t.contains("After theorem.")
        );
    }

    #[test]
    fn title_before_begin_document() {
        let d = strip_tex(
            r#"\title{Cap}x\begin{document}y\end{document}"#,
            &resolve_none,
        );
        assert_eq!(d.title.as_deref(), Some("Cap"));
    }

    #[test]
    fn section_aware_chunking_numbering() {
        use crate::{chunk_tex_document, Params};
        let mut long1 = String::new();
        for i in 0..60 {
            long1.push_str(&format!(
                "paragraph one line number {i} about moduli spaces and stable bundles. "
            ));
        }
        let tail = "tail ".repeat(40);
        let src = "\\title{T}\\begin{document}\\maketitle\n".to_string()
            + &long1
            + "\n\\section{Second}\nsecond section body, also long enough to pass the minimum chunk size threshold, so it becomes a chunk on its own. "
            + &tail
            + "\n\\end{document}";
        let doc = strip_tex(&src, &resolve_none);
        let p = Params {
            chunk_size: 400,
            chunk_overlap: 50,
            min_chunk_chars: 40,
        };
        let chunks = chunk_tex_document(&doc, &p);
        assert!(
            chunks.len() >= 3,
            "expected >=3 chunks got {}",
            chunks.len()
        );
        // chunk indices strictly increasing across sections (global sequence)
        let mut prev = usize::MAX;
        let mut increasing = true;
        for c in &chunks {
            if prev != usize::MAX && c.chunk_index <= prev {
                increasing = false;
            }
            prev = c.chunk_index;
        }
        assert!(increasing);
        // some chunk belongs to the titled section with page_index > 0
        assert!(chunks
            .iter()
            .any(|c| c.section.as_deref() == Some("Second") && c.page_index >= 1));
    }
}
