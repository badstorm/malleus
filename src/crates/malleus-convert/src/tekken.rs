//! A Tekken tokenizer (`tekken.json`, Mistral) as a byte-level BPE `tokenizer.json`, the format the engine reads.
//!
//! Tekken is a rank-ordered byte vocabulary in the tiktoken style: a pre-token is split by the pattern, and its bytes
//! are merged pair by pair, the lowest-ranked pair first. The same behaviour as a BPE model needs the merges, which
//! the vocabulary implies: a token of rank `r` is the merge of the two parts its bytes reduce to when only merges
//! ranked below `r` are allowed. With `ignore_merges` a pre-token that is already one token is taken whole, as
//! tiktoken does. Ids are the rank plus the special-token count; the special tokens come first.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;

/// The byte-level alphabet of a BPE `tokenizer.json`: every byte as one printable character.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap_or('?')
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap_or('?')
        };
    }
    out
}

fn base64(s: &str) -> Result<Vec<u8>> {
    let val = |c: u8| -> Result<u32> {
        Ok(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => bail!("not base64: {s:?}"),
        })
    };
    let body = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    for chunk in body.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            acc |= val(c)? << (18 - 6 * i);
        }
        let bytes = acc.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    Ok(out)
}

/// The two parts `token` reduces to with merges ranked below `max_rank`.
fn split(ranks: &HashMap<Vec<u8>, u32>, token: &[u8], max_rank: u32) -> Vec<Vec<u8>> {
    let mut parts: Vec<Vec<u8>> = token.iter().map(|&b| vec![b]).collect();
    loop {
        let mut best: Option<(usize, u32)> = None;
        for i in 0..parts.len().saturating_sub(1) {
            let pair = [parts[i].as_slice(), parts[i + 1].as_slice()].concat();
            if let Some(&r) = ranks.get(&pair)
                && best.is_none_or(|(_, b)| r < b)
            {
                best = Some((i, r));
            }
        }
        match best {
            Some((i, r)) if r < max_rank => {
                let right = parts.remove(i + 1);
                parts[i].extend_from_slice(&right);
            }
            _ => return parts,
        }
    }
}

/// `tokenizer.json` for a `tekken.json`.
pub fn tokenizer_json(tekken: &str) -> Result<String> {
    let t: Value = serde_json::from_str(tekken).context("tekken.json")?;
    let cfg = &t["config"];
    let pattern = cfg["pattern"].as_str().context("tekken: no pattern")?;
    let n_special = cfg["default_num_special_tokens"]
        .as_u64()
        .context("tekken: no special token count")? as usize;
    let n_vocab = cfg["default_vocab_size"].as_u64().context("tekken: no vocab size")? as usize;
    let specials = t["special_tokens"].as_array().context("tekken: no special_tokens")?;
    let vocab = t["vocab"].as_array().context("tekken: no vocab")?;
    ensure!(
        specials.len() == n_special,
        "tekken: {} special tokens, the config says {n_special}",
        specials.len()
    );
    let n_regular = n_vocab - n_special;
    ensure!(
        vocab.len() >= n_regular,
        "tekken: {} vocab entries for {n_regular} regular tokens",
        vocab.len()
    );

    let mut bytes: Vec<Vec<u8>> = Vec::with_capacity(n_regular);
    for (i, v) in vocab.iter().take(n_regular).enumerate() {
        ensure!(
            v["rank"].as_u64() == Some(i as u64),
            "tekken: vocab entry {i} is out of rank order"
        );
        bytes.push(base64(v["token_bytes"].as_str().context("tekken: token_bytes")?)?);
    }
    let ranks: HashMap<Vec<u8>, u32> = bytes.iter().enumerate().map(|(r, b)| (b.clone(), r as u32)).collect();
    ensure!(ranks.len() == bytes.len(), "tekken: two ranks share the same bytes");
    for b in 0..=255u8 {
        ensure!(ranks.contains_key(&vec![b]), "tekken: byte {b} has no token");
    }

    let chars = byte_chars();
    let text = |b: &[u8]| b.iter().map(|&x| chars[x as usize]).collect::<String>();
    let mut model_vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (i, s) in specials.iter().enumerate() {
        ensure!(
            s["rank"].as_u64() == Some(i as u64),
            "tekken: special token {i} is out of order"
        );
        let content = s["token_str"].as_str().context("tekken: special token_str")?;
        model_vocab.insert(content.to_string(), json!(i));
        added.push(
            json!({"id": i, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                          "normalized": false, "special": true}),
        );
    }
    for (r, b) in bytes.iter().enumerate() {
        model_vocab.insert(text(b), json!(r + n_special));
    }
    let mut merges = Vec::new();
    for (r, b) in bytes.iter().enumerate() {
        if b.len() < 2 {
            continue;
        }
        let parts = split(&ranks, b, r as u32);
        ensure!(
            parts.len() == 2,
            "tekken: token {r} does not reduce to one merge ({} parts)",
            parts.len()
        );
        merges.push(json!([text(&parts[0]), text(&parts[1])]));
    }

    let out = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        ]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
                  "vocab": model_vocab, "merges": merges}
    });
    Ok(serde_json::to_string(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes() {
        assert_eq!(base64("AA==").unwrap(), vec![0]);
        assert_eq!(base64("0LU=").unwrap(), "е".as_bytes());
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs").unwrap(), b"hel");
    }

    #[test]
    fn the_byte_alphabet_is_a_bijection() {
        let c = byte_chars();
        let set: std::collections::HashSet<char> = c.iter().copied().collect();
        assert_eq!(set.len(), 256);
        assert_eq!(c[b'a' as usize], 'a');
        assert_eq!(c[b' ' as usize], 'Ġ');
        assert_eq!(c[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn a_token_splits_into_the_merge_that_made_it() {
        // ranks: the bytes, then "ab" (256), "abc" (257), "bc" (258)
        let mut ranks: HashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
        ranks.insert(b"ab".to_vec(), 256);
        ranks.insert(b"abc".to_vec(), 257);
        ranks.insert(b"bc".to_vec(), 258);
        assert_eq!(split(&ranks, b"abc", 257), vec![b"ab".to_vec(), b"c".to_vec()]);
        assert_eq!(split(&ranks, b"bc", 258), vec![b"b".to_vec(), b"c".to_vec()]);
    }
}

/// Writes the `tokenizer.json` of a real `tekken.json`, for a comparison with the release's own tokenizer:
///
///   TEKKEN=/models/nemochonk-src/tekken.json TOKENIZER_OUT=/tmp/tokenizer.json \
///     cargo test -p malleus-convert tekken::real -- --ignored
#[cfg(test)]
mod real {
    #[test]
    #[ignore = "reads a real tekken.json"]
    fn writes_the_tokenizer_of_a_real_tekken() {
        let src = std::env::var("TEKKEN").expect("TEKKEN");
        let out = std::env::var("TOKENIZER_OUT").expect("TOKENIZER_OUT");
        let t = super::tokenizer_json(&std::fs::read_to_string(src).unwrap()).unwrap();
        std::fs::write(out, t).unwrap();
    }
}
