//! Long verbatim repeats in the past reasoning an agent sends back are cut before the render (#340).
//!
//! An agent sends every earlier turn back with its reasoning, and at depth most of the context becomes the model's
//! own thinking; a reasoning that looped is copied again by the next turn. A verbatim repeat inside a kept reasoning
//! is cut to its first copy. The cut depends only on the text, so the same turn renders the same way on every later
//! request and the prompt cache breaks only once, where it happened.
//!
//! Which turns keep their reasoning is the template's call (`preserve_thinking`), not this module's: dropping it from
//! the earlier turns renders them as an empty think block on Qwen4, and the model copied that and stopped reasoning
//! altogether (#340).

use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Shortest verbatim repeat cut from a past reasoning, in bytes: `MALLEUS_REASONING_REPEAT`, 0 turns the cut off.
/// 2048 bytes is about 500 tokens: on a recorded agent session every repeat that long was a loop or a paragraph
/// written out twice.
fn repeat_min() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("MALLEUS_REASONING_REPEAT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2048)
    })
}

/// The request's `preserve_thinking` (`chat_template_kwargs` or top level), handed to the template as it is.
pub(crate) fn preserve_thinking(body: &Value) -> Option<bool> {
    body["chat_template_kwargs"]["preserve_thinking"]
        .as_bool()
        .or(body["preserve_thinking"].as_bool())
}

/// Applies the repeat cut to template messages (`role`, `content`, `reasoning_content`). Returns None when nothing
/// changes, so the caller renders the messages it has.
pub(crate) fn tidy(messages: &Value) -> Option<Value> {
    tidy_with(messages, repeat_min())
}

fn tidy_with(messages: &Value, min: usize) -> Option<Value> {
    if min == 0 {
        return None;
    }
    let arr = messages.as_array()?;
    let mut out: Option<Vec<Value>> = None;
    for (i, m) in arr.iter().enumerate() {
        let Some(cut) = m["reasoning_content"].as_str().and_then(|r| cut_repeats(r, min)) else {
            continue;
        };
        out.get_or_insert_with(|| arr.clone())[i]["reasoning_content"] = Value::String(cut);
    }
    out.map(Value::Array)
}

/// Bytes a repeat is found by: a window seen before is where a match may start.
const SEED: usize = 64;
/// What replaces a cut repeat, so the text does not read as if it ran on.
const MARK: &str = "\n[…]\n";

/// `text` with every verbatim repeat of at least `min` bytes replaced by `MARK`, keeping the first copy; None when
/// there is none. Greedy, left to right: a loop that repeats a block k times keeps the first block and loses the
/// other k − 1 in one cut, since the match against the first copy runs on through all of them.
fn cut_repeats(text: &str, min: usize) -> Option<String> {
    let b = text.as_bytes();
    if b.len() < min + SEED {
        return None;
    }
    let mut seen: HashMap<&[u8], usize> = HashMap::new();
    let mut cuts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i + SEED <= b.len() {
        let w = &b[i..i + SEED];
        if let Some(&j) = seen.get(w) {
            let len = b[i..].iter().zip(&b[j..]).take_while(|(x, y)| x == y).count();
            if len >= min {
                // Cut on character boundaries: the start moves forward and the end back, never into a character.
                let mut s = i;
                while !text.is_char_boundary(s) {
                    s += 1;
                }
                let mut e = i + len;
                while !text.is_char_boundary(e) {
                    e -= 1;
                }
                cuts.push((s, e));
                i += len;
                continue;
            }
        } else {
            seen.insert(w, i);
        }
        i += 1;
    }
    if cuts.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (s, e) in cuts {
        out.push_str(&text[at..s]);
        out.push_str(MARK);
        at = e;
    }
    out.push_str(&text[at..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn para(seed: usize, n: usize) -> String {
        (0..n)
            .map(|k| {
                format!(
                    "step {k} of {seed}: weigh option {} against {}. ",
                    k * 7 % 13,
                    k * 3 % 11
                )
            })
            .collect()
    }

    #[test]
    fn a_loop_keeps_its_first_copy_and_the_tail() {
        let block = para(0, 60);
        let text = format!("start. {block}{block}{block}{block}then I write the file.");
        let out = cut_repeats(&text, 1024).expect("a loop is cut");
        // The repeat starts at the ". " that ends the first block, which "start. " also ends with.
        let kept = &block[..block.len() - 2];
        assert_eq!(out, format!("start. {kept}{MARK}then I write the file."));
        // Deterministic: the next request renders the same text, so the prompt cache holds after the cut.
        assert_eq!(cut_repeats(&text, 1024), Some(out.clone()));
        assert_eq!(cut_repeats(&out, 1024), None, "the cut text has nothing left to cut");
    }

    #[test]
    fn short_repeats_and_plain_text_are_left_alone() {
        let small = para(9, 3);
        let text = format!("{}{small}{}{small}{}", para(1, 40), para(2, 40), para(3, 40));
        assert!(small.len() < 1024);
        assert_eq!(cut_repeats(&text, 1024), None);
    }

    #[test]
    fn cuts_stay_on_character_boundaries() {
        let block: String = (0..400).map(|k| format!("è{k}ü—")).collect();
        let text = format!("à{block}{block}fine");
        let out = cut_repeats(&text, 512).expect("cut");
        assert!(out.ends_with("fine"));
        assert!(out.len() < text.len());
    }

    #[test]
    fn a_loop_in_a_past_turn_is_cut() {
        let block = para(0, 60);
        let m = json!([
            { "role": "user", "content": "a" },
            { "role": "assistant", "content": "x", "reasoning_content": format!("{block}{block}{block}") },
        ]);
        let t = tidy_with(&m, 1024).expect("cut");
        assert_eq!(t[1]["reasoning_content"], format!("{block}{MARK}"));
        assert_eq!(tidy_with(&m, 0), None, "0 turns the cut off");
    }

    #[test]
    fn preserve_thinking_comes_from_the_request() {
        assert_eq!(preserve_thinking(&json!({})), None);
        let ask = |p: bool| json!({ "chat_template_kwargs": { "preserve_thinking": p } });
        assert_eq!(preserve_thinking(&ask(true)), Some(true));
        assert_eq!(preserve_thinking(&ask(false)), Some(false));
    }
}
