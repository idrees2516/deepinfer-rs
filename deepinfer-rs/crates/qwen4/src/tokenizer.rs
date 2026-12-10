//! The Qwen4 tokenizer, read out of the GGUF's embedded
//! `tokenizer.ggml.*` metadata: a tiktoken-style byte-level BPE with
//! `ignore_merges` (whole pre-token pieces looked up directly, per-byte
//! fallback) — the encoding the `qwen4` pre-tokenizer regex defines.
//!
//! The pre-tokenizer is the Qwen/GPT-4 pattern, hand-rolled (the workspace
//! rule of no regex dependency), with `\p{M}` folded into the letter class
//! (a documented approximation for standalone combining marks). Special
//! pieces (the `<|…|>` ChatML family) are matched greedily-longest before
//! any normal tokenization, so control pieces never fragment.

use std::collections::HashMap;

use deepinfer_core::{ensure, Error, Result};
use deepinfer_strata::gguf::{GgufFile, MetaValue};

/// The tokenizer: vocab, specials, the byte-level maps, the BPE merge
/// table (llama.cpp embeds real `tokenizer.ggml.merges`), eos/bos.
#[derive(Debug, Clone)]
pub struct Qwen4Tokenizer {
    piece_to_id: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    specials: Vec<(String, u32)>,
    /// Sorted by descending length for greedy matching.
    specials_by_len: Vec<(String, u32)>,
    byte_to_piece: [char; 256],
    piece_to_byte: HashMap<char, u8>,
    /// `(left, right) -> merge rank` ("Ġ Ġ" style pairs).
    merges: HashMap<(String, String), usize>,
    eos: u32,
    bos: Option<u32>,
    vocab: usize,
}


/// Reads one JSON string at `text[start..]` (must point at `"`),
/// returning the decoded value and the index just past the closing
/// quote.
fn read_json_string(text: &str, start: usize) -> Result<(String, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return Err(Error::invalid("expected a string"));
    }
    let mut i = start + 1;
    let mut out = String::new();
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Ok((out, i + 1)),
            b'\\' => {
                i += 1;
                match bytes.get(i) {
                    Some(b'n') => out.push('\n'),
                    Some(b't') => out.push('\t'),
                    Some(b'r') => out.push('\r'),
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'u') => {
                        let hex = text.get(i + 1..i + 5).unwrap_or("");
                        let cp = u32::from_str_radix(hex, 16).unwrap_or(0xFFFD);
                        out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                        i += 4;
                    }
                    _ => {}
                }
                i += 1;
            }
            _ => {
                // Copy one complete utf-8 char (the lead byte's width).
                let ch_start = i;
                let lead = bytes[i];
                let len = if lead < 0x80 {
                    1
                } else if lead & 0xE0 == 0xC0 {
                    2
                } else if lead & 0xF0 == 0xE0 {
                    3
                } else {
                    4
                };
                let end = (ch_start + len).min(bytes.len());
                out.push_str(&text[ch_start..end]);
                i = end;
            }
        }
    }
    Err(Error::invalid("unterminated string"))
}

/// The GPT-2 `bytes_to_unicode` table (exact).
fn byte_level_table() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1..0xAD {
        bs.push(b);
    }
    for b in 0xAE..=0xFF {
        bs.push(b);
    }
    let mut map = [char::from(0); 256];
    let mut rev = HashMap::new();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if bs.contains(&b) {
            let c = char::from(b as u32 as u8);
            map[b as usize] = c;
            rev.insert(c, b);
        } else {
            let c = char::from_u32(0x100 + n).expect("valid char");
            map[b as usize] = c;
            rev.insert(c, b);
            n += 1;
        }
    }
    (map, rev)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() || ('\u{0300}'..='\u{036F}').contains(&c)
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

impl Qwen4Tokenizer {
    /// Builds the tokenizer from the GGUF metadata (the first shard of a
    /// split model carries every `tokenizer.ggml.*` key).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the vocabulary is missing or the
    /// byte-level alphabet is not fully covered.
    pub fn from_gguf(g: &GgufFile) -> Result<Qwen4Tokenizer> {
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                MetaValue::Arr(items) => {
                    Some(items.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect())
                }
                _ => None,
            })
            .ok_or_else(|| Error::invalid("the GGUF carries no tokenizer.ggml.tokens"))?;
        ensure!(!tokens.is_empty(), InvalidArgument, "the tokenizer vocabulary is empty");
        let token_types: Option<Vec<u64>> = g.get("tokenizer.ggml.token_type").and_then(|v| match v {
            MetaValue::Arr(items) => Some(items.iter().map(|v| v.as_u64().unwrap_or(1)).collect()),
            _ => None,
        });
        let mut piece_to_id = HashMap::with_capacity(tokens.len());
        let id_to_piece = tokens.clone();
        for (i, t) in tokens.iter().enumerate() {
            ensure!(
                piece_to_id.insert(t.clone(), i as u32).is_none(),
                InvalidArgument,
                "duplicate tokenizer piece {t:?}"
            );
        }
        // Specials: non-normal types when the file declares them, else the
        // ChatML-looking pieces (a conservative heuristic).
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let special = match &token_types {
                Some(tys) => tys.get(i).copied().unwrap_or(1) != 1,
                None => t.len() >= 4 && t.starts_with('<') && t.ends_with('>'),
            };
            if special {
                specials.push((t.clone(), i as u32));
            }
        }
        let mut specials_by_len = specials.clone();
        specials_by_len.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        // The BPE merge table (rank = array index).
        let mut merges = HashMap::new();
        if let Some(MetaValue::Arr(items)) = g.get("tokenizer.ggml.merges") {
            for (i, m) in items.iter().enumerate() {
                if let Some(m) = m.as_str() {
                    if let Some((l, r)) = m.split_once(' ') {
                        merges.insert((l.to_string(), r.to_string()), i);
                    }
                }
            }
        }
        let (byte_to_piece, piece_to_byte) = byte_level_table();
        let eos = g
            .get("tokenizer.ggml.eos_token_id")
            .and_then(MetaValue::as_u64)
            .map(|v| v as u32)
            .unwrap_or_else(|| specials.iter().find(|(s, _)| s == "<|im_end|>").map(|(_, id)| *id).unwrap_or(0));
        let bos = g.get("tokenizer.ggml.bos_token_id").and_then(MetaValue::as_u64).map(|v| v as u32);
        Ok(Qwen4Tokenizer {
            piece_to_id,
            id_to_piece,
            specials,
            specials_by_len,
            byte_to_piece,
            piece_to_byte,
            merges,
            eos,
            bos,
            vocab: tokens.len(),
        })
    }


    /// Builds the tokenizer from a Hugging Face `tokenizer.json` (the
    /// LAMQ packs ship one instead of GGUF metadata). The vocab object's
    /// insertion order defines the ids, so this reads the pairs with a
    /// lightweight ordered scanner rather than a hash-keyed JSON parser.
    ///
    /// # Errors
    /// [`Error::Io`] on read failure; [`Error::InvalidArgument`] when
    /// the vocabulary or merges are missing.
    pub fn from_tokenizer_json(path: &std::path::Path, eos: u32) -> Result<Qwen4Tokenizer> {
        let raw = std::fs::read(path)
            .map_err(|e| Error::Io(format!("read tokenizer.json: {e}")))?;
        let text = std::str::from_utf8(&raw).map_err(|_| Error::invalid("tokenizer.json is not utf8"))?;

        // The vocab: scan `"piece":id` pairs inside the model's vocab
        // object, in file order (the file may be pretty-printed, so the
        // brace may sit on a later line).
        let vocab_at = text
            .find("\"vocab\"")
            .ok_or_else(|| Error::invalid("tokenizer.json has no vocab"))?;
        let vocab_start = text[vocab_at..]
            .find('{')
            .map(|o| vocab_at + o + 1)
            .ok_or_else(|| Error::invalid("tokenizer.json vocab has no object"))?;
        let mut piece_to_id = HashMap::new();
        let mut id_to_piece: Vec<String> = Vec::new();
        {
            let mut i = vocab_start;
            // Grow to the full vocab by two passes: collect (id, piece)
            // then place.
            let mut pairs: Vec<(u32, String)> = Vec::new();
            loop {
                // Skip whitespace and separators.
                while i < text.len() && (text.as_bytes()[i] == b',' || text.as_bytes()[i].is_ascii_whitespace()) {
                    i += 1;
                }
                if i >= text.len() || text.as_bytes()[i] == b'}' {
                    break;
                }
                // Read the key string.
                let (key, next) = read_json_string(text, i)?;
                i = next;
                // Skip to the ':' then the number.
                while i < text.len() && text.as_bytes()[i] != b':' {
                    i += 1;
                }
                i += 1;
                while i < text.len() && text.as_bytes()[i].is_ascii_whitespace() {
                    i += 1;
                }
                let num_start = i;
                while i < text.len() && text.as_bytes()[i].is_ascii_digit() {
                    i += 1;
                }
                ensure!(i > num_start, InvalidArgument, "tokenizer.json vocab id missing");
                let id: u32 = text[num_start..i]
                    .parse()
                    .map_err(|_| Error::invalid("tokenizer.json vocab id"))?;
                pairs.push((id, key));
            }
            id_to_piece = vec![String::new(); pairs.len()];
            for (id, key) in pairs {
                if (id as usize) < id_to_piece.len() {
                    id_to_piece[id as usize] = key.clone();
                }
                piece_to_id.insert(key, id);
            }
        }
        ensure!(!id_to_piece.is_empty(), InvalidArgument, "the tokenizer vocabulary is empty");

        // The merges: `["a b", ...]` inside model.merges.
        let mut merges = HashMap::new();
        if let Some(mpos) = text.find("\"merges\"").and_then(|m| text[m..].find('[').map(|o| m + o + 1)) {
            let mut i = mpos;
            let mut rank = 0usize;
            loop {
                if i >= text.len() {
                    break;
                }
                match text.as_bytes()[i] {
                    b',' | b' ' | b'\n' => {
                        i += 1;
                        continue;
                    }
                    b']' => break,
                    b'"' => {
                        let (m, next) = read_json_string(text, i)?;
                        i = next;
                        if let Some((l, r)) = m.split_once(' ') {
                            merges.insert((l.to_string(), r.to_string()), rank);
                            rank += 1;
                        }
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
        }
        ensure!(!merges.is_empty(), InvalidArgument, "tokenizer.json has no merges");

        // The added tokens (specials).
        let mut specials: Vec<(String, u32)> = Vec::new();
        if let Some(apos) = text.find("\"added_tokens\"").and_then(|m| text[m..].find('[').map(|o| m + o + 1)) {
            let mut i = apos - 1;
            // Scan objects of the array for "id" and "content" pairs.
            while let Some(obj) = text[i..].find("{") {
                let obj_start = i + obj;
                let obj_end = match text[obj_start..].find("}") {
                    Some(e) => obj_start + e,
                    None => break,
                };
                let body = &text[obj_start..obj_end];
                let id = body.find("\"id\"").and_then(|p| {
                    let rest = body[p + 4..].trim_start().strip_prefix(':')?.trim_start();
                    let num: String = rest.chars().take_while(char::is_ascii_digit).collect();
                    num.parse::<u32>().ok()
                });
                let content = body.find("\"content\"").and_then(|p| {
                    let rest = body[p + 9..].trim_start();
                    let rest = rest.strip_prefix(':')?.trim_start();
                    let q = rest.find('"')?;
                    read_json_string(rest, q).ok().map(|(v, _)| v)
                });
                if let (Some(id), Some(content)) = (id, content) {
                    specials.push((content, id));
                }
                i = obj_end;
            }
        }
        let mut specials_by_len = specials.clone();
        specials_by_len.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let (byte_to_piece, piece_to_byte) = byte_level_table();
        let vocab = id_to_piece.len();
        Ok(Qwen4Tokenizer {
            piece_to_id,
            id_to_piece,
            specials,
            specials_by_len,
            byte_to_piece,
            piece_to_byte,
            merges,
            eos,
            bos: None,
            vocab,
        })
    }

    /// The first few specials (debugging).
    #[must_use]
    pub fn specials_head(&self) -> Vec<(String, u32)> {
        self.specials.iter().take(6).cloned().collect()
    }

    /// The vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// The end-of-sequence id.
    #[must_use]
    pub fn eos_token_id(&self) -> u32 {
        self.eos
    }

    /// The optional beginning-of-sequence id.
    #[must_use]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos
    }

    /// The special (control) pieces `(piece, id)` in id order.
    #[must_use]
    pub fn special_pieces(&self) -> Vec<(&str, u32)> {
        let mut v: Vec<(&str, u32)> = self.specials.iter().map(|(s, id)| (s.as_str(), *id)).collect();
        v.sort_by_key(|(_, id)| *id);
        v
    }

    /// Whether `id` is a special (control) piece.
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.specials.iter().any(|(_, i)| *i == id)
    }

    /// Encodes text: specials first (greedy longest), then pre-tokenized
    /// pieces (whole-piece lookup, per-byte fallback).
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when a byte has no token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Specials, greedy longest.
            if let Some((n, id)) = self.match_special(rest) {
                out.push(id);
                rest = &rest[n..];
                continue;
            }
            // One pre-token piece.
            let n = pretoken_len(rest);
            let piece = &rest[..n];
            self.encode_piece(piece, &mut out)?;
            rest = &rest[n..];
        }
        Ok(out)
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        // Byte-level map of the piece into symbols.
        let mut symbols: Vec<String> = piece.bytes().map(|b| self.byte_to_piece[b as usize].to_string()).collect();
        if !self.merges.is_empty() {
            // Standard BPE: repeatedly merge the best-ranked pair.
            loop {
                let mut best: Option<(usize, usize)> = None; // (rank, position)
                for i in 0..symbols.len().saturating_sub(1) {
                    if let Some(rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                        if best.is_none_or(|(r, _)| *rank < r) {
                            best = Some((*rank, i));
                        }
                    }
                }
                let Some((_, i)) = best else { break };
                let merged = symbols[i].clone() + &symbols[i + 1];
                symbols[i] = merged;
                symbols.remove(i + 1);
            }
        } else if let Some(id) = self.piece_to_id.get(&symbols.concat()) {
            out.push(*id);
            return Ok(());
        }
        for sym in &symbols {
            match self.piece_to_id.get(sym) {
                Some(id) => out.push(*id),
                None => {
                    // Per-byte fallback for coverage.
                    let mut ok = true;
                    for c in sym.chars() {
                        if !self.piece_to_id.contains_key(c.encode_utf8(&mut [0u8; 4])) {
                            ok = false;
                        }
                    }
                    if !ok {
                        return Err(Error::OutOfRange(format!("the tokenizer has no token for piece {sym:?}")));
                    }
                    for c in sym.chars() {
                        out.push(self.piece_to_id[c.encode_utf8(&mut [0u8; 4])]);
                    }
                }
            }
        }
        Ok(())
    }

    fn match_special(&self, rest: &str) -> Option<(usize, u32)> {
        for (s, id) in &self.specials_by_len {
            if rest.starts_with(s.as_str()) {
                return Some((s.len(), *id));
            }
        }
        None
    }

    /// Decodes ids to text (special pieces become their literal strings).
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on an unknown id.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            let piece =
                self.id_to_piece.get(id as usize).ok_or_else(|| Error::OutOfRange(format!("unknown token id {id}")))?;
            if self.is_special(id) {
                out.push_str(piece);
                continue;
            }
            for c in piece.chars() {
                match self.piece_to_byte.get(&c) {
                    Some(&b) => out.push(char::from(b)),
                    None => out.push(c), // multi-char pieces hold mapped chars
                }
            }
        }
        Ok(out)
    }

    /// The ChatML prompt for one exchange plus the generation prefix
    /// (`…<|im_start|>assistant\n`). Falls back to plain text when the
    /// ChatML specials are absent.
    #[must_use]
    pub fn chat_prompt(&self, user: &str) -> (String, Vec<u32>) {
        let has_chatml = self.specials.iter().any(|(s, _)| s == "<|im_start|>");
        if !has_chatml {
            return (user.to_string(), Vec::new());
        }
        let mut text = String::new();
        text.push_str("<|im_start|>user\n");
        text.push_str(user);
        text.push_str("<|im_end|>\n<|im_start|>assistant\n");
        (user.to_string(), self.encode(&text).unwrap_or_default())
    }
}

/// The length (bytes) of the first pre-token of `rest`, the Qwen/GPT-4
/// pattern with its alternatives in order.
fn pretoken_len(rest: &str) -> usize {
    let chars: Vec<char> = rest.chars().collect();
    let i = 0usize; // char index
    let take = |i: usize| -> usize {
        // byte length of chars[..i]
        chars[..i].iter().map(|c| c.len_utf8()).sum()
    };
    // 1. Contractions (case-insensitive, longest first).
    for c in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        let n = c.chars().count();
        if chars.len() >= i + n {
            let head: String = chars[i..i + n].iter().collect();
            if head.eq_ignore_ascii_case(c) {
                return take(i + n);
            }
        }
    }
    let l = |k: usize| chars.get(k).copied();
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
        let mut j = i;
        if let Some(c0) = l(j) {
            if !(c0 == '\r' || c0 == '\n' || is_letter(c0) || is_number(c0)) {
                j += 1;
            }
        }
        if let Some(c) = l(j) {
            if is_letter(c) {
                while l(j).map(is_letter) == Some(true) {
                    j += 1;
                }
                return take(j);
            }
        }
    }
    // 3. \p{N}
    if l(i).map(is_number) == Some(true) {
        return take(i + 1);
    }
    // 4. " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    {
        let mut j = i;
        if l(j) == Some(' ') {
            j += 1;
        }
        let start = j;
        while let Some(c) = l(j) {
            if c.is_whitespace() || is_letter(c) || is_number(c) {
                break;
            }
            j += 1;
        }
        if j > start {
            while matches!(l(j), Some('\r') | Some('\n')) {
                j += 1;
            }
            return take(j);
        }
    }
    // 5/6/7. Whitespace runs.
    {
        let mut j = i;
        while l(j).map(char::is_whitespace) == Some(true) {
            j += 1;
        }
        if j > i {
            // \s*[\r\n]+: the run must end in newlines (backtracking).
            let mut k = j;
            while k > i && !matches!(l(k - 1), Some('\r') | Some('\n')) {
                k -= 1;
            }
            if k > i {
                // extend over the trailing newline block
                while matches!(l(k), Some('\r') | Some('\n')) {
                    k += 1;
                }
                return take(k);
            }
            // \s+(?!\S): all but the last whitespace char when a
            // non-space follows; the whole run at end of text.
            if j == chars.len() {
                return take(j);
            }
            if j - i > 1 {
                return take(j - 1);
            }
            // \s+
            return take(j);
        }
    }
    // Anything else (should not happen): one char.
    take(i + 1)
}
