# An LLM stack in Rust

The goal is to run a language model on an RTX 4070 with my own compiler and my
own GPU runtime. So far it has the first part: a reference engine that runs
Qwen3 on the CPU, checked against Hugging Face's implementation.

| Part | Status |
|---|---|
| Reference engine (CPU) | Works |
| Test rig | Compares layers, tokenizer and generated text with Hugging Face |
| Compiler | Not started |
| GPU runtime | Not started |

## Run it

You need Rust and about 3 GB of free memory. Download the model (1.5 GB) with
Hugging Face's `hf` command:

```sh
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b
cargo run --release -p chat -- --model models/qwen3-0.6b
```

Add `--think` to let it reason before it answers, `--prompt "..."` to ask one
question and exit, or `--help` to see the rest.

## Check it

`cargo test` runs the whole engine on a tiny random model stored in `tests/tiny`
and needs no download.

To check the real model, record what Hugging Face does with it, then compare:

```sh
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/reference.py models/qwen3-0.6b reference
cargo run --release -p rig -- --model models/qwen3-0.6b --reference reference --verbose
```

This compares 227 intermediate results, 32 generated tokens and the tokens of
20,015 texts. If something is wrong, it names the first result that drifts.

## Read it

Start with `crates/engine/src/lib.rs`, which lists the files in reading order.

- `crates/engine`: the model, the tokenizer and everything they need
- `crates/chat`: the terminal chat
- `crates/rig`: the comparison with Hugging Face
- `scripts`: the Hugging Face side, and the maker of the tiny test model

## Limits

- Only Qwen3 models stored in a single `model.safetensors` file.
- Weights are widened to 32 bits, so a model takes about twice its file size in memory.
- Prompts are read one token at a time, which is simple but slow.
- Linux and macOS only, because of how the weights file is read.
