"""Build a tiny RANDOM-WEIGHT qwen2 GGUF for llama-server protocol tests.

This is NOT a language model. Its output is noise; only the runtime protocol (loading, tokenising,
schema-constrained decoding, token limits, timings) is exercised. It is never model acceptance.

Usage: python scripts/make_protocol_gguf.py <ggml-vocab-qwen2.gguf from llama.cpp/models> <out.gguf>
Needs the ``gguf`` package from the same llama.cpp checkout (``pip install <llama.cpp>/gguf-py``).

Provenance: written for P04; tokenizer metadata is copied from the input vocabulary file.
"""

from __future__ import annotations

import sys

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter


def main(vocab: str, out: str) -> None:
    """Write the protocol model to ``out``. Provenance: new in P04."""
    reader = GGUFReader(vocab)
    writer = GGUFWriter(out, "qwen2")
    size = 0
    for name, field in reader.fields.items():
        if not name.startswith("tokenizer."):
            continue
        kind, value = field.types[0], field.contents()
        if name == "tokenizer.ggml.tokens":
            size = len(value)
        if kind == GGUFValueType.ARRAY:
            writer.add_array(name, value)
        elif kind == GGUFValueType.STRING:
            writer.add_string(name, value)
        elif kind == GGUFValueType.BOOL:
            writer.add_bool(name, value)
        else:
            writer.add_uint32(name, value)
    dim, heads = 64, 4
    writer.add_context_length(2048)
    writer.add_embedding_length(dim)
    writer.add_block_count(1)
    writer.add_feed_forward_length(128)
    writer.add_head_count(heads)
    writer.add_head_count_kv(heads)
    writer.add_layer_norm_rms_eps(1e-6)
    rng = np.random.default_rng(0)

    def tensor(name: str, *shape: int) -> None:
        writer.add_tensor(name, (rng.standard_normal(shape) * 0.02).astype(np.float32))

    tensor("token_embd.weight", size, dim)
    for part in ("attn_q", "attn_k", "attn_v"):
        tensor(f"blk.0.{part}.weight", dim, dim)
        writer.add_tensor(f"blk.0.{part}.bias", np.zeros(dim, dtype=np.float32))
    tensor("blk.0.attn_output.weight", dim, dim)
    tensor("blk.0.ffn_gate.weight", 128, dim)
    tensor("blk.0.ffn_up.weight", 128, dim)
    tensor("blk.0.ffn_down.weight", dim, 128)
    for norm in ("blk.0.attn_norm", "blk.0.ffn_norm", "output_norm"):
        writer.add_tensor(f"{norm}.weight", np.ones(dim, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
