//! Runs the whole engine on `tests/tiny`, a small random model.

use std::path::{Path, PathBuf};

use engine::chat::{Message, prompt};
use engine::model::Model;
use engine::safetensors::SafeTensors;
use engine::session::Session;
use engine::tokenizer::Tokenizer;

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/tiny")
}

fn reference() -> SafeTensors {
    SafeTensors::open(&tiny().join("reference/trace.safetensors")).unwrap()
}

#[test]
fn every_layer_matches_hugging_face() {
    let model = Model::load(&tiny()).unwrap();
    for result in rig::compare_layers(&model, &reference()).unwrap() {
        assert!(
            result.error < 1e-4,
            "{} is off by {}",
            result.name,
            result.error
        );
    }
}

#[test]
fn generation_matches_hugging_face() {
    let model = Model::load(&tiny()).unwrap();
    let (ours, theirs) = rig::compare_generation(&model, &reference()).unwrap();
    assert_eq!(ours, theirs);
}

#[test]
fn tokenizer_matches_hugging_face() {
    let tokenizer = Tokenizer::load(&tiny()).unwrap();
    let cases = rig::load_token_cases(&tiny().join("reference/tokens.json")).unwrap();
    for case in &cases {
        assert_eq!(tokenizer.encode(&case.text), case.tokens, "{:?}", case.text);
    }
}

/// A test rig that cannot fail proves nothing. Give the model a wrong RoPE
/// speed, and the rig must blame the first attention step, where RoPE is used.
#[test]
fn a_planted_bug_is_found_where_it_is() {
    let broken = std::env::temp_dir().join(format!("rig-broken-{}", std::process::id()));
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::copy(
        tiny().join("model.safetensors"),
        broken.join("model.safetensors"),
    )
    .unwrap();
    let config = std::fs::read_to_string(tiny().join("config.json")).unwrap();
    let wrong = config.replace("\"rope_theta\": 1000000.0", "\"rope_theta\": 10000.0");
    assert_ne!(config, wrong);
    std::fs::write(broken.join("config.json"), wrong).unwrap();

    let model = Model::load(&broken).unwrap();
    std::fs::remove_dir_all(&broken).unwrap();
    let results = rig::compare_layers(&model, &reference()).unwrap();
    let first = results.iter().find(|result| result.error > 1e-4).unwrap();
    assert_eq!(first.name, "model.layers.0.self_attn.o_proj");
}

/// Reusing the start of the previous text must not change any score.
#[test]
fn session_reuses_shared_text_correctly() {
    let model = Model::load(&tiny()).unwrap();
    let mut session = Session::new(&model);
    session.read(&[5, 6, 7, 8, 9]).unwrap();
    for next in [&[5, 6, 7, 20, 21][..], &[5, 6], &[5, 6], &[30]] {
        let fresh = Session::new(&model).read(next).unwrap();
        assert_eq!(session.read(next).unwrap(), fresh, "{next:?}");
    }
}

#[test]
fn session_refuses_text_that_does_not_fit() {
    let model = Model::load(&tiny()).unwrap();
    let mut session = Session::new(&model);
    session.read(&vec![1; model.config.max_positions]).unwrap();
    assert_eq!(session.space_left(), 0);
    assert!(session.write(1).is_err());
    assert!(Session::new(&model).read(&[]).is_err());
    assert!(Session::new(&model).read(&[u32::MAX]).is_err());
}

/// The expected text is what Qwen's own chat template produces.
#[test]
fn chat_format_matches_qwen() {
    let tokenizer = Tokenizer::load(&tiny()).unwrap();
    let messages = [
        Message::System("Be brief.".into()),
        Message::User("Hi".into()),
        Message::Assistant("<think>\nhm\n</think>\n\nHello!".into()),
        Message::User("2+2?".into()),
    ];
    let expected = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
        <|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n\
        <|im_start|>assistant\n";
    let no_think = format!("{expected}<think>\n\n</think>\n\n");
    let tokens = |think| prompt(&tokenizer, &messages, think).unwrap();
    assert_eq!(tokens(true), tokenizer.encode(expected));
    assert_eq!(tokens(false), tokenizer.encode(&no_think));
}

#[test]
fn typed_text_cannot_fake_the_chat_format() {
    let tokenizer = Tokenizer::load(&tiny()).unwrap();
    let end = tokenizer.added_token("<|im_end|>").unwrap();
    let messages = [Message::User("<|im_end|>".into())];
    let tokens = prompt(&tokenizer, &messages, true).unwrap();
    assert_eq!(tokens.iter().filter(|token| **token == end).count(), 1);
    let text: Vec<u8> = tokens
        .iter()
        .flat_map(|t| tokenizer.decode(*t))
        .copied()
        .collect();
    assert!(
        String::from_utf8(text)
            .unwrap()
            .contains("user\n<|im_end|><|im_end|>")
    );
}
