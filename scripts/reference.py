"""Records what Hugging Face's implementation does with a model.

    python scripts/reference.py MODEL_DIR OUTPUT_DIR

It writes two files, which `rig` compares with our engine:

    trace.safetensors   every intermediate result for one prompt, and the text
                        that follows when always taking the likeliest token
    tokens.json         texts, and the tokens each one turns into
"""

import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = (
    "<|im_start|>user\nExplain in one sentence why the sky is blue.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

# The parts of each layer whose output is recorded. "" is the whole layer.
LAYER_PARTS = [
    "input_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "post_attention_layernorm",
    "mlp.down_proj",
    "",
]

TEXTS = [
    "",
    " ",
    "Hello, world!",
    "I don't think THEY'LL say it's what we'd've wanted.",
    "fn main() {\n    println!(\"{}\", 1 + 2);\n}\n",
    "Tabs\tand  double  spaces   and trailing   ",
    "line one\r\nline two\n\n\n  indented\n",
    "3.14159 and 1,000,000 and x86_64 and ½ and Ⅷ and ٣",
    "naïve café, precomposed; nai\u0308ve cafe\u0301, combining",
    "日本語のテキスト。中文文本，标点！한국어",
    "Привет, мир! مرحبا بالعالم नमस्ते",
    "👩‍👩‍👧‍👦 🏳️‍🌈 👍🏽",
    "non\u00a0breaking\u2003em\u3000ideographic\u0085next line",
    PROMPT,
    "<|im_start|><|im_start|>x<|im_end|> <|im_ <|im_end|",
]

# Pieces that make trouble when they land next to each other.
FUZZ_PIECES = (
    list(" \t\n\r'.,!?-_(){}<|>/\\0179aZsStTdDmMéßñ中文あ한Ж٣½Ⅷ²€😀\u0301\u0308\u200d\u00a0\u3000\u0085\u017f\ufeff\0")
    + ["  ", "\r\n", "'s", "'LL", "'re", " the", "ing", "Hello", "<|im_end|>", "<think>"]
)


def trace(model, tokenizer, new_tokens):
    """Runs PROMPT and records the output of every part in LAYER_PARTS."""
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    results = {}

    def record(name):
        def hook(_module, _inputs, output):
            # Drop the batch dimension; there is only one prompt.
            results[name] = output[0].contiguous().clone()

        return hook

    names = ["model.embed_tokens", "model.norm", "lm_head"]
    for index in range(model.config.num_hidden_layers):
        names += [f"model.layers.{index}.{part}".rstrip(".") for part in LAYER_PARTS]
    hooks = [model.get_submodule(n).register_forward_hook(record(n)) for n in names]
    model(input_ids)
    for hook in hooks:
        hook.remove()

    # Not model.generate(), because that stops at the end of the answer. Rig
    # wants a fixed number of tokens.
    ids = input_ids
    for _ in range(new_tokens):
        ids = torch.cat([ids, model(ids).logits[:, -1:].argmax(-1)], dim=1)

    results["input_ids"] = input_ids[0].contiguous()
    results["generated"] = ids[0, input_ids.shape[1] :].contiguous()
    return results


def fuzz_texts(count):
    rng = random.Random(0)
    return ["".join(rng.choices(FUZZ_PIECES, k=rng.randint(1, 12))) for _ in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--fuzz", type=int, default=20_000, help="number of random texts")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    texts = TEXTS + fuzz_texts(args.fuzz)
    cases = [{"text": t, "tokens": tokenizer(t).input_ids} for t in texts]
    (args.output_dir / "tokens.json").write_text(json.dumps(cases))

    # "eager" is the plain, by-the-book version of attention.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    with torch.inference_mode():
        results = trace(model, tokenizer, args.new_tokens)
    save_file(results, args.output_dir / "trace.safetensors")


if __name__ == "__main__":
    main()
