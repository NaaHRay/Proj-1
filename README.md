# An LLM stack in Rust

The goal is to run a language model on an RTX 4070 with my own compiler and my
own GPU runtime.

| Part | Status |
|---|---|
| Reference engine (CPU) | Works, and matches Hugging Face |
| Compiler | Works in simulation; not yet run on a real card |
| GPU runtime | Not started; for now the compiled model uses NVIDIA's CUDA |
| Test rig | Checks all of the above |

## Run it

You need Rust and about 3 GB of free memory. Download the model (1.5 GB) with
Hugging Face's `hf` command:

```sh
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b
cargo run --release -p chat -- --model models/qwen3-0.6b
```

Add `--think` to let it reason before it answers, `--prompt "..."` to ask one
question and exit, or `--help` to see the rest.

The reference engine runs by default. Add `--device cuda` to run the compiled
model on an NVIDIA card instead. That needs only NVIDIA's driver, not the CUDA
toolkit.

## Check it

`cargo test` checks everything on a tiny random model stored in `tests/tiny`. It
needs no download and no graphics card.

### The compiler, on a graphics card

Do these in order. Each one relies on what the one before it checks.

```sh
# 10,000 random programs: the card and the CPU must agree on every bit
cargo run --release -p rig -- fuzz --device cuda
# the tiny model, compared with Hugging Face
cargo run --release -p rig -- compiled --device cuda --model tests/tiny --reference tests/tiny/reference
```

With `--device simulator` they need no card. The simulator runs the same GPU
instructions on the CPU.

### The real model

Record what Hugging Face does with it, then compare:

```sh
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/reference.py models/qwen3-0.6b reference
cargo run --release -p rig -- engine --model models/qwen3-0.6b --reference reference
cargo run --release -p rig -- compiled --device cuda --model models/qwen3-0.6b --reference reference
```

If something is wrong, these name the first result that drifts. The real
model is slow on the simulator, so add `--tokens 4` there to check only the
first four tokens. That takes about a minute.

## See what the compiler does

```sh
cargo run --release -p rig -- show --model models/qwen3-0.6b
```

This prints every GPU program as a formula. Add `--ptx` for the code itself.

## Read it

Start with `crates/engine/src/lib.rs`, then `crates/compiler/src/lib.rs`. Both
list their files in reading order.

- `crates/engine`: the reference engine, the tokenizer and the chat format
- `crates/compiler`: turns the model into GPU programs
- `crates/device`: runs those programs, on a card or in the simulator
- `crates/chat`: the terminal chat
- `crates/rig`: all the checks
- `scripts`: the Hugging Face side, and the maker of the tiny test model

## Limits

- Only Qwen3 models stored in a single `model.safetensors` file.
- Weights are widened to 32 bits, so a model takes about twice its file size in
  memory.
- Prompts are read one token at a time, which is simple but slow.
- The compiler aims for correct code first. It does not split long sums between
  threads yet, which a fast version will need.
- Linux and macOS only, because of how the weights file is read.
