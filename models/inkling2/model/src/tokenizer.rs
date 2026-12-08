//! Native Hugging Face `tokenizer.json` ByteLevel-BPE tokenizer with Inkling 2
//! special-token support (zero Python or external FFI dependency).

use crate::Error;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const TOK_PAD: u32 = 199_999;
pub const TOK_USER: u32 = 200_000;
pub const TOK_MODEL: u32 = 200_001;
pub const TOK_SYSTEM: u32 = 200_002;
pub const TOK_TOOL: u32 = 200_003;
pub const TOK_CONTENT_TEXT: u32 = 200_004;
pub const TOK_CONTENT_IMAGE: u32 = 200_005;
pub const TOK_EOS: u32 = 200_006;
pub const TOK_CONTENT_THINKING: u32 = 200_008;
pub const TOK_END_MESSAGE: u32 = 200_010;
pub const TOK_CONTENT_TOOL_ERROR: u32 = 200_022;
pub const TOK_CONTENT_XML: u32 = 200_024;
pub const TOK_BOS: u32 = 200_028;
pub const TOK_INVOKE_TOOL_JSON: u32 = 200_049;
pub const TOK_IMAGE_SLOT: u32 = 200_054;
pub const TOK_INVOKE_TOOL_TEXT: u32 = 200_057;

#[derive(Deserialize)]
struct RawTokenizer {
    model: RawModel,
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
}

#[derive(Deserialize)]
struct RawModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<MergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Text(String),
    Pair([String; 2]),
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: HashMap<u32, String>,
    merges: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn load(folder: &Path) -> Result<Self, Error> {
        let path = folder.join("tokenizer.json");
        let text = fs::read_to_string(&path).map_err(|source| Error::io(&path, source))?;
        let raw: RawTokenizer =
            serde_json::from_str(&text).map_err(|source| Error::json(&path, source))?;
        Ok(Self::from_raw(raw))
    }

    /// Minimal deterministic byte tokenizer for synthetic tests and local demos.
    pub fn synthetic(vocab_size: usize) -> Self {
        let mut vocab = HashMap::new();
        let mut id_to_piece = HashMap::new();
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        for byte in 0u8..=255 {
            let piece = byte_to_char[byte as usize].to_string();
            let id = u32::from(byte);
            vocab.insert(piece.clone(), id);
            id_to_piece.insert(id, piece);
        }
        let specials = [
            ("<|begin_of_text|>", TOK_BOS),
            ("<|message_system|>", TOK_SYSTEM),
            ("<|message_user|>", TOK_USER),
            ("<|message_model|>", TOK_MODEL),
            ("<|message_tool|>", TOK_TOOL),
            ("<|content_text|>", TOK_CONTENT_TEXT),
            ("<|content_image|>", TOK_CONTENT_IMAGE),
            ("<|content_xml|>", TOK_CONTENT_XML),
            ("<|content_thinking|>", TOK_CONTENT_THINKING),
            ("<|end_message|>", TOK_END_MESSAGE),
            ("<|content_model_end_sampling|>", TOK_EOS),
            ("<|content_invoke_tool_json|>", TOK_INVOKE_TOOL_JSON),
        ];
        let mut special_list = Vec::new();
        for (idx, &(text, raw_id)) in specials.iter().enumerate() {
            let id = if (raw_id as usize) < vocab_size {
                raw_id
            } else {
                (vocab_size.saturating_sub(16) + idx) as u32
            };
            vocab.insert(text.to_owned(), id);
            id_to_piece.insert(id, text.to_owned());
            special_list.push((text.to_owned(), id));
        }
        special_list.sort_by_key(|entry| std::cmp::Reverse(entry.0.len()));
        Self {
            vocab,
            id_to_piece,
            merges: HashMap::new(),
            specials: special_list,
            byte_to_char,
            char_to_byte,
        }
    }

    fn from_raw(raw: RawTokenizer) -> Self {
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        let mut vocab = raw.model.vocab;
        let mut id_to_piece = HashMap::with_capacity(vocab.len() + raw.added_tokens.len());
        for (piece, &id) in &vocab {
            id_to_piece.insert(id, piece.clone());
        }
        let mut specials = Vec::new();
        for added in raw.added_tokens {
            vocab.insert(added.content.clone(), added.id);
            id_to_piece.insert(added.id, added.content.clone());
            if added.special || added.content.starts_with("<|") {
                specials.push((added.content, added.id));
            }
        }
        specials.sort_by_key(|entry| std::cmp::Reverse(entry.0.len()));

        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, entry) in raw.model.merges.into_iter().enumerate() {
            match entry {
                MergeEntry::Pair([left, right]) => {
                    merges.insert((left, right), rank);
                }
                MergeEntry::Text(line) => {
                    if let Some((left, right)) = line.split_once(' ') {
                        merges.insert((left.to_owned(), right.to_owned()), rank);
                    }
                }
            }
        }
        Self {
            vocab,
            id_to_piece,
            merges,
            specials,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            if let Some((span_len, id)) = self.match_special(&text[pos..]) {
                out.push(id);
                pos += span_len;
                continue;
            }
            let next_special = self
                .find_next_special(&text[pos..])
                .unwrap_or(text.len() - pos);
            self.encode_plain(&text[pos..pos + next_special], &mut out);
            pos += next_special;
        }
        out
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(piece) = self.id_to_piece.get(&id) else {
            return String::new();
        };
        if self.specials.iter().any(|(_, sp_id)| *sp_id == id) {
            return piece.clone();
        }
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&byte) = self.char_to_byte.get(&ch) {
                bytes.push(byte);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(piece) = self.id_to_piece.get(&id) else {
                continue;
            };
            if self.specials.iter().any(|(_, sp_id)| *sp_id == id) {
                continue;
            }
            for ch in piece.chars() {
                if let Some(&byte) = self.char_to_byte.get(&ch) {
                    bytes.push(byte);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn match_special(&self, rest: &str) -> Option<(usize, u32)> {
        if !rest.starts_with("<|") {
            return None;
        }
        self.specials
            .iter()
            .find(|(text, _)| rest.starts_with(text.as_str()))
            .map(|(text, id)| (text.len(), *id))
    }

    fn find_next_special(&self, rest: &str) -> Option<usize> {
        let mut offset = 0usize;
        while let Some(rel) = rest[offset..].find("<|") {
            let candidate = offset + rel;
            if self.match_special(&rest[candidate..]).is_some() {
                return Some(candidate);
            }
            offset = candidate + 2;
        }
        None
    }

    fn encode_plain(&self, chunk: &str, out: &mut Vec<u32>) {
        for piece in split_pretokens(chunk) {
            let mapped: String = piece
                .as_bytes()
                .iter()
                .map(|&byte| self.byte_to_char[byte as usize])
                .collect();
            let merged = self.bpe(&mapped);
            for sym in merged {
                if let Some(&id) = self.vocab.get(&sym) {
                    out.push(id);
                } else {
                    self.push_fallback_chars(&sym, out);
                }
            }
        }
    }

    fn push_fallback_chars(&self, sym: &str, out: &mut Vec<u32>) {
        for ch in sym.chars() {
            if let Some(&id) = self.vocab.get(&ch.to_string()) {
                out.push(id);
            }
        }
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(|ch| ch.to_string()).collect();
        if parts.len() < 2 || self.merges.is_empty() {
            return parts;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair = None;
            for pair in parts.windows(2) {
                if let Some(&rank) = self.merges.get(&(pair[0].clone(), pair[1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some((pair[0].clone(), pair[1].clone()));
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(parts.len());
            let mut idx = 0usize;
            while idx < parts.len() {
                if idx + 1 < parts.len() && parts[idx] == first && parts[idx + 1] == second {
                    next.push(format!("{first}{second}"));
                    idx += 2;
                } else {
                    next.push(parts[idx].clone());
                    idx += 1;
                }
            }
            parts = next;
            if parts.len() < 2 {
                break;
            }
        }
        parts
    }
}

fn split_pretokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    while start < bytes.len() {
        let mut end = start + 1;
        let first = bytes[start];
        let is_word = first.is_ascii_alphanumeric()
            || (first == b' ' && end < bytes.len() && bytes[end].is_ascii_alphanumeric());
        if is_word {
            while end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
                end += 1;
            }
        } else {
            while end < bytes.len() && !text.is_char_boundary(end) {
                end += 1;
            }
        }
        out.push(&text[start..end]);
        start = end;
    }
    out
}

fn gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut direct = Vec::new();
    for byte in b'!'..=b'~' {
        direct.push(byte);
    }
    for byte in 0xA1u8..=0xACu8 {
        direct.push(byte);
    }
    for byte in 0xAEu8..=0xFFu8 {
        direct.push(byte);
    }
    let mut table = ['\0'; 256];
    let mut reverse = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for byte in 0u8..=255 {
        let mapped = if direct.contains(&byte) {
            char::from(byte)
        } else {
            let code = char::from_u32(256 + extra).expect("valid unicode scalar");
            extra += 1;
            code
        };
        table[byte as usize] = mapped;
        reverse.insert(mapped, byte);
    }
    (table, reverse)
}

#[cfg(test)]
mod tests {
    use super::Tokenizer;

    #[test]
    fn synthetic_tokenizer_roundtrips_specials_and_text() {
        let tok = Tokenizer::synthetic(201_024);
        let prompt =
            "<|begin_of_text|><|message_user|><|content_text|>Hello Hughie!<|end_message|>";
        let ids = tok.encode(prompt);
        assert_eq!(ids[0], super::TOK_BOS);
        assert_eq!(ids[1], super::TOK_USER);
        assert_eq!(ids[2], super::TOK_CONTENT_TEXT);
        assert_eq!(*ids.last().unwrap(), super::TOK_END_MESSAGE);
        assert_eq!(tok.decode(&ids), "Hello Hughie!");
    }
}
