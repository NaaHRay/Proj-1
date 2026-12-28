//! Turns text into token numbers and back, following `tokenizer.json`.
//!
//! Encoding happens in four steps:
//!
//! 1. Cut out added tokens such as `<|im_end|>`, which have fixed numbers.
//! 2. Normalise the rest (NFC), so that "é" is always the same character.
//! 3. Split it into word-sized pieces.
//! 4. Byte-pair encoding: start each piece as single bytes, then keep joining
//!    the neighbouring pair that ranks best in a fixed list of merges.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::config::read_json;

pub struct Tokenizer {
    /// Token number to the bytes it stands for.
    bytes: HashMap<u32, Vec<u8>>,
    /// The token for each single byte, where byte-pair encoding starts.
    byte_tokens: Vec<u32>,
    /// A pair of neighbouring tokens to its rank and the token it becomes.
    merges: HashMap<(u32, u32), (usize, u32)>,
    /// Added tokens such as `<|im_end|>`.
    added: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct TokenizerFile {
    added_tokens: Vec<AddedToken>,
    model: BpeModel,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct BpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<(String, String)>,
}

impl Tokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        Self::from_file(read_json(&path)?).with_context(|| format!("in {}", path.display()))
    }

    fn from_file(file: TokenizerFile) -> Result<Self> {
        let vocab = &file.model.vocab;
        let id = |token: &str| {
            vocab
                .get(token)
                .copied()
                .with_context(|| format!("token {token:?} is not in the vocabulary"))
        };

        let alphabet = byte_alphabet();
        let byte_tokens = alphabet
            .iter()
            .map(|c| id(&c.to_string()))
            .collect::<Result<_>>()?;

        let byte_of: HashMap<char, u8> = alphabet.iter().copied().zip(0..=255).collect();
        let mut bytes = HashMap::new();
        for (token, id) in vocab {
            let decoded: Option<Vec<u8>> =
                token.chars().map(|c| byte_of.get(&c).copied()).collect();
            bytes.insert(
                *id,
                decoded.with_context(|| format!("token {token:?} is not written in bytes"))?,
            );
        }

        let mut merges = HashMap::new();
        for (rank, (left, right)) in file.model.merges.iter().enumerate() {
            let joined = id(&format!("{left}{right}"))?;
            merges.insert((id(left)?, id(right)?), (rank, joined));
        }

        let mut added = HashMap::new();
        for token in file.added_tokens {
            ensure!(
                !token.content.is_empty(),
                "added token {} is empty",
                token.id
            );
            bytes.insert(token.id, token.content.clone().into_bytes());
            added.insert(token.content, token.id);
        }
        Ok(Self {
            bytes,
            byte_tokens,
            merges,
            added,
        })
    }

    /// Encodes text in which `<|im_end|>` and the like mean the real thing.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::new();
        let mut rest = text;
        while let Some((start, name)) = self.find_added(rest) {
            self.encode_plain(&rest[..start], &mut tokens);
            tokens.push(self.added[name]);
            rest = &rest[start + name.len()..];
        }
        self.encode_plain(rest, &mut tokens);
        tokens
    }

    /// Encodes text in which `<|im_end|>` is just ten ordinary characters. Use
    /// it for anything a person typed, so they cannot fake the chat format.
    pub fn encode_plain(&self, text: &str, tokens: &mut Vec<u32>) {
        let text: Vec<char> = text.nfc().collect();
        let mut rest = text.as_slice();
        while !rest.is_empty() {
            let (piece, after) = rest.split_at(piece_len(rest));
            let piece: String = piece.iter().collect();
            tokens.extend(self.merge(piece.as_bytes()));
            rest = after;
        }
    }

    /// The number of an added token such as `<|im_end|>`.
    pub fn added_token(&self, name: &str) -> Result<u32> {
        self.added
            .get(name)
            .copied()
            .with_context(|| format!("the tokenizer has no {name} token"))
    }

    /// The bytes a token stands for. One token can be part of a character, so
    /// these are only sure to be valid text once joined with their neighbours.
    ///
    /// Models have a few spare token numbers that stand for nothing.
    pub fn decode(&self, token: u32) -> &[u8] {
        self.bytes.get(&token).map_or(&[], Vec::as_slice)
    }

    /// The first added token in `text`; the longest, if two start together.
    fn find_added(&self, text: &str) -> Option<(usize, &str)> {
        self.added
            .keys()
            .filter_map(|name| Some((text.find(name.as_str())?, name.as_str())))
            .min_by_key(|(start, name)| (*start, std::cmp::Reverse(name.len())))
    }

    /// Byte-pair encoding of one piece.
    fn merge(&self, piece: &[u8]) -> Vec<u32> {
        let mut tokens: Vec<u32> = piece
            .iter()
            .map(|b| self.byte_tokens[*b as usize])
            .collect();
        loop {
            // Equal ranks mean the same pair twice, and the first one wins.
            let best = tokens
                .windows(2)
                .enumerate()
                .filter_map(|(at, pair)| {
                    let (rank, joined) = self.merges.get(&(pair[0], pair[1]))?;
                    Some((rank, at, *joined))
                })
                .min();
            let Some((_, at, joined)) = best else {
                return tokens;
            };
            tokens[at] = joined;
            tokens.remove(at + 1);
        }
    }
}

/// How many characters the next piece of `text` has.
///
/// This is Qwen's splitting regex written out by hand. Its alternatives are
/// tried in this order, and the first that fits wins:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)      the end of a contraction, as in "don't"
/// [^\r\n\p{L}\p{N}]?\p{L}+          a word, with one space or symbol before it
/// \p{N}                             a single digit
///  ?[^\s\p{L}\p{N}]+[\r\n]*         punctuation, with a space before it
/// \s*[\r\n]+                        blank space up to its last line break
/// \s+(?!\S)                         blank space, less one if a word follows
/// \s+                               the one that was left
/// ```
fn piece_len(text: &[char]) -> usize {
    let first = text[0];
    let run = |from: usize, matches: fn(char) -> bool| {
        let matching = text[from..].iter().take_while(|c| matches(**c));
        matching.count()
    };

    if first == '\''
        && let Some(len) = contraction_len(&text[1..])
    {
        return 1 + len;
    }

    let has_prefix = !is_newline(first) && !is_letter(first) && !is_number(first);
    let letters = run(has_prefix as usize, is_letter);
    if letters > 0 {
        return has_prefix as usize + letters;
    }

    if is_number(first) {
        return 1;
    }

    let space = (first == ' ') as usize;
    let symbols = run(space, is_symbol);
    if symbols > 0 {
        return space + symbols + run(space + symbols, is_newline);
    }

    // Everything else has been ruled out, so this starts with blank space.
    let blank = run(0, char::is_whitespace);
    if let Some(last_newline) = text[..blank].iter().rposition(|c| is_newline(*c)) {
        return last_newline + 1;
    }
    let word_follows = blank < text.len();
    if word_follows && blank > 1 {
        blank - 1
    } else {
        blank
    }
}

/// The length of a contraction's ending, given the text after the apostrophe.
fn contraction_len(text: &[char]) -> Option<usize> {
    ["s", "t", "re", "ve", "m", "ll", "d"]
        .into_iter()
        .find(|ending| {
            text.len() >= ending.len()
                && ending
                    .chars()
                    .zip(text)
                    .all(|(e, t)| e == t.to_ascii_lowercase())
        })
        .map(str::len)
}

fn is_letter(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Letter
}

fn is_number(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Number
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn is_symbol(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

/// The character `tokenizer.json` writes for each of the 256 byte values.
///
/// Bytes that are visible characters stand for themselves. The others, such as
/// the space, borrow characters from 256 upwards: a space is written "Ġ".
fn byte_alphabet() -> Vec<char> {
    let mut borrowed = (256..).filter_map(char::from_u32);
    (0..=255u8)
        .map(|byte| match byte {
            b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => byte as char,
            _ => borrowed.next().expect("there are plenty of characters"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<String> {
        let text: Vec<char> = text.chars().collect();
        let mut rest = text.as_slice();
        let mut pieces = Vec::new();
        while !rest.is_empty() {
            let (piece, after) = rest.split_at(piece_len(rest));
            pieces.push(piece.iter().collect());
            rest = after;
        }
        pieces
    }

    #[test]
    fn splits_like_the_regex() {
        assert_eq!(split("I don't know"), ["I", " don", "'t", " know"]);
        assert_eq!(
            split("in 2027!!\n\nok"),
            ["in", " ", "2", "0", "2", "7", "!!\n\n", "ok"]
        );
        assert_eq!(split("a   b"), ["a", "  ", " b"]);
        assert_eq!(split("a  \n  b"), ["a", "  \n", " ", " b"]);
        assert_eq!(split("end  "), ["end", "  "]);
        assert_eq!(split("(x) 'quoted'"), ["(x", ")", " '", "quoted", "'"]);
    }

    #[test]
    fn byte_alphabet_matches_known_characters() {
        let alphabet = byte_alphabet();
        assert_eq!(alphabet[b' ' as usize], 'Ġ');
        assert_eq!(alphabet[b'\n' as usize], 'Ċ');
        assert_eq!(alphabet[b'a' as usize], 'a');
    }
}
