//! Qwen's chat format.
//!
//! The model only ever continues text, so a conversation is written out as a
//! script that stops where the assistant's next line should start:
//!
//! ```text
//! <|im_start|>system
//! Be brief.<|im_end|>
//! <|im_start|>user
//! Hi<|im_end|>
//! <|im_start|>assistant
//! ```

use anyhow::Result;

use crate::tokenizer::Tokenizer;

pub enum Message {
    System(String),
    User(String),
    Assistant(String),
}

/// Writes the conversation out as tokens, ready for the assistant's reply.
///
/// With `think`, the model may write out its reasoning before it answers.
pub fn prompt(tokenizer: &Tokenizer, messages: &[Message], think: bool) -> Result<Vec<u32>> {
    let start = tokenizer.added_token("<|im_start|>")?;
    let end = tokenizer.added_token("<|im_end|>")?;

    let mut tokens = Vec::new();
    for message in messages {
        tokens.push(start);
        match message {
            Message::System(text) => {
                tokenizer.encode_plain(&format!("system\n{text}"), &mut tokens);
            }
            Message::User(text) => tokenizer.encode_plain(&format!("user\n{text}"), &mut tokens),
            Message::Assistant(text) => {
                let text = format!("assistant\n{}", without_thinking(text));
                tokens.extend(tokenizer.encode(&text));
            }
        }
        tokens.push(end);
        tokenizer.encode_plain("\n", &mut tokens);
    }

    tokens.push(start);
    tokenizer.encode_plain("assistant\n", &mut tokens);
    if !think {
        // Qwen's way to skip the reasoning: pretend it already happened.
        tokens.extend(tokenizer.encode("<think>\n\n</think>\n\n"));
    }
    Ok(tokens)
}

/// Old reasoning is left out of the script, as Qwen was trained to expect.
fn without_thinking(reply: &str) -> &str {
    match reply.rsplit_once("</think>") {
        Some((_, answer)) => answer.trim_start_matches('\n'),
        None => reply,
    }
}
