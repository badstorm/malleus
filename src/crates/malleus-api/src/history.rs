//! What of the past reasoning goes back into the prompt (#340).
//!
//! An agent sends every earlier turn back with its reasoning, and at depth most of the context becomes the model's
//! own thinking; a reasoning that looped is copied again by the next turn. Two rules, applied to the template
//! messages before the render:
//!
//! - **Which turns keep their reasoning**: all of them, or only the ones after the last user message (`Keep::Turn`).
//!   The second changes the prompt only when a new user message arrives, so the prompt cache breaks once per user
//!   message, not once per tool call.
//! - **Long verbatim repeats inside a kept reasoning are cut** to their first copy. The cut depends only on the text,
//!   so the same turn renders the same way on every later request and the cache breaks only once, where it happened.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Which assistant turns keep their reasoning in the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Keep {
    /// Every turn: what the client sent, as the template renders it.
    All,
    /// Only the turns after the last user message, the tool loop the model is in.
    Turn,
}

/// The operator's rule, `MALLEUS_REASONING_HISTORY=all|turn`; unset, the request decides.
fn operator_keep() -> Option<Keep> {
    static K: OnceLock<Option<Keep>> = OnceLock::new();
    *K.get_or_init(|| match std::env::var("MALLEUS_REASONING_HISTORY").ok()?.trim() {
        "all" => Some(Keep::All),
        "turn" => Some(Keep::Turn),
        v => {
            eprintln!("MALLEUS_REASONING_HISTORY={v:?} is not all|turn: ignored");
            None
        }
    })
}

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

/// The rule for one request and the `preserve_thinking` to hand the template: the operator's rule wins, then the
/// request's `chat_template_kwargs.preserve_thinking`; with neither the template keeps its own default.
pub(crate) fn policy(body: &Value) -> (Keep, Option<bool>) {
    let asked = body["chat_template_kwargs"]["preserve_thinking"]
        .as_bool()
        .or(body["preserve_thinking"].as_bool());
    match (operator_keep(), asked) {
        (Some(Keep::Turn), _) | (None, Some(false)) => (Keep::Turn, Some(false)),
        (Some(Keep::All), _) => (Keep::All, Some(true)),
        (None, Some(true)) => (Keep::All, Some(true)),
        (None, None) => (Keep::All, None),
    }
}

/// Applies `keep` and the repeat cut to template messages (`role`, `content`, `reasoning_content`). Returns None
/// when nothing changes, so the caller renders the messages it has.
pub(crate) fn tidy(messages: &Value, keep: Keep) -> Option<Value> {
    tidy_with(messages, keep, repeat_min())
}

fn tidy_with(messages: &Value, keep: Keep, min: usize) -> Option<Value> {
    let arr = messages.as_array()?;
    let last_user = arr.iter().rposition(|m| m["role"] == "user");
    let mut out: Option<Vec<Value>> = None;
    for (i, m) in arr.iter().enumerate() {
        let Some(r) = m["reasoning_content"].as_str() else {
            continue;
        };
        let drop = keep == Keep::Turn && last_user.is_some_and(|u| i < u);
        let cut = if drop || min == 0 { None } else { cut_repeats(r, min) };
        if !drop && cut.is_none() {
            continue;
        }
        let o = &mut out.get_or_insert_with(|| arr.clone())[i];
        match cut {
            Some(c) => o["reasoning_content"] = Value::String(c),
            None => {
                o.as_object_mut().map(|x| x.remove("reasoning_content"));
            }
        }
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
    fn turn_drops_reasoning_before_the_last_user_message() {
        let m = json!([
            { "role": "user", "content": "a" },
            { "role": "assistant", "content": "x", "reasoning_content": "old" },
            { "role": "tool", "content": "r" },
            { "role": "user", "content": "b" },
            { "role": "assistant", "content": "y", "reasoning_content": "new" },
            { "role": "tool", "content": "r" },
        ]);
        let t = tidy_with(&m, Keep::Turn, 2048).expect("changed");
        assert!(t[1].get("reasoning_content").is_none());
        assert_eq!(t[4]["reasoning_content"], "new");
        assert_eq!(tidy_with(&m, Keep::All, 2048), None, "nothing to change");
    }

    #[test]
    fn all_still_cuts_a_loop() {
        let block = para(0, 60);
        let m = json!([
            { "role": "user", "content": "a" },
            { "role": "assistant", "content": "x", "reasoning_content": format!("{block}{block}{block}") },
        ]);
        let t = tidy_with(&m, Keep::All, 1024).expect("cut");
        assert_eq!(t[1]["reasoning_content"], format!("{block}{MARK}"));
        assert_eq!(tidy_with(&m, Keep::All, 0), None, "0 turns the cut off");
    }

    #[test]
    fn the_request_and_the_operator_pick_the_rule() {
        // The operator's variable is unset under test.
        assert_eq!(policy(&json!({})), (Keep::All, None));
        let ask = |p: bool| json!({ "chat_template_kwargs": { "preserve_thinking": p } });
        assert_eq!(policy(&ask(true)), (Keep::All, Some(true)));
        assert_eq!(policy(&ask(false)), (Keep::Turn, Some(false)));
    }
}
