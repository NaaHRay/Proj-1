# An LLM stack in Rust

The goal is to run a language model on an RTX 4070 with my own compiler and my
own GPU runtime.

| Part | Status |
|---|---|
| Reference engine (CPU) | Works, and matches Hugging Face |
| Compiler | Works in simulation; not yet run on a real card |
| GPU runtime | Written, and works against a stand-in for the card; not yet run on a real one |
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
toolkit. `--device runtime` does the same through this project's own runtime. Do
the steps in [The runtime](#the-runtime) before you try that.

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

### The runtime

The runtime talks to NVIDIA's kernel driver by itself, without CUDA. A mistake
in it can freeze the card, and with it the screen. So save your work, and connect
from a second computer with `ssh` if you can.

It needs:

- a card of the RTX 40 generation
- Linux running directly on the computer. Windows does not work, not even with
  WSL, because the driver is a different one there
- a driver from version 550.54 up to the 621 series. `cat
  /sys/module/nvidia/version` shows yours
- `ptxas`, NVIDIA's tool that turns the compiler's output into machine code. It
  is part of the CUDA toolkit, from version 11.8 on, and `pip install
  nvidia-cuda-nvcc` gets it without the rest (it is then in Python's folder
  `site-packages/nvidia/cu13/bin`). If it is not on the `PATH`, set `PTXAS` to
  where it is

Do these in order, and stop at the first one that fails:

```sh
# one small step at a time; the last line shows which one failed or froze
cargo run --release -p rig -- steps
# the same, and then a kernel that crashes on purpose, to see the report
cargo run --release -p rig -- steps --crash
# random programs through CUDA and through the runtime: every bit must match
cargo run --release -p rig -- proof
# the same with the tiny model as well, and then with the real one
cargo run --release -p rig -- proof --model tests/tiny
cargo run --release -p rig -- proof --count 0 --model models/qwen3-0.6b
```

The proof gives both sides the same machine code. It runs each side as a program
of its own, and checks that CUDA was not loaded on our side.

Two more checks need no card, but are not part of `cargo test`, because they need
files from NVIDIA:

- `crates/runtime/tests/headers.rs` compares every number and struct with
  NVIDIA's own files.
- `crates/rig/tests/stand_in_card.rs` runs the runtime against a pretend driver
  and card.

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

Start with `crates/engine/src/lib.rs`, then `crates/compiler/src/lib.rs`, then
`crates/runtime/src/lib.rs`. Each lists its files in reading order.

- `crates/engine`: the reference engine, the tokenizer and the chat format
- `crates/compiler`: turns the model into GPU programs
- `crates/device`: runs those programs, on a card or in the simulator
- `crates/runtime`: gets memory from the card and starts programs on it, without
  CUDA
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
- The runtime uses one card and one queue, and waits for each kernel before it
  starts the next.
- Linux only, because the runtime uses system calls that only Linux has. All but
  the runtime should also work under Windows with WSL.

## Thanks

NVIDIA publishes the source of its kernel driver, and descriptions of some of
the card's commands, but not how to use them together. I learned that from two
projects that did it before: [tinygrad](https://github.com/tinygrad/tinygrad) and
[Sounio](https://github.com/Sounio-lang/sounio).
