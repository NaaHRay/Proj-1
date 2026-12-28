"""Makes the tiny random model that `cargo test` uses.

    python scripts/tiny_model.py tests/tiny
    python scripts/reference.py tests/tiny tests/tiny/reference --new-tokens 16 --fuzz 300

It writes nonsense, but it has all the parts of a real Qwen3 model. Its sizes
are deliberately uneven (such as head_dim * heads != hidden_size), so that
mixing two of them up causes an error.
"""

import sys
from pathlib import Path

import torch
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from reference import TEXTS

# Copied from Qwen's tokenizer.json.
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def make_tokenizer():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    docs = [Path(__file__).read_text(), Path(__file__).with_name("reference.py").read_text()]
    tokenizer.train_from_iterator(TEXTS + docs, trainer)
    tokenizer.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    tokenizer.add_tokens([AddedToken(t, normalized=False) for t in ("<think>", "</think>")])
    return tokenizer


def main():
    output_dir = Path(sys.argv[1])
    tokenizer = make_tokenizer()
    stop_tokens = [tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=tokenizer.get_vocab_size() + 3,  # Real models have spare tokens too.
        hidden_size=40,
        intermediate_size=56,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        initializer_range=0.3,  # Large enough for attention to have clear favourites.
        eos_token_id=stop_tokens,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    # Norm weights start at exactly 1, which would hide forgetting to use them.
    for name, weight in model.named_parameters():
        if "norm" in name:
            torch.nn.init.uniform_(weight, 0.5, 1.5)
    model.generation_config.update(
        do_sample=True, temperature=0.6, top_k=20, top_p=0.95, eos_token_id=stop_tokens
    )
    model.save_pretrained(output_dir)
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(output_dir)


if __name__ == "__main__":
    main()
