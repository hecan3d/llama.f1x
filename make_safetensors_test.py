import json
import struct
import os
import random

OUT_DIR = r"C:\Users\kola\Desktop\llama.f1x\sf_test"
os.makedirs(OUT_DIR, exist_ok=True)

dim = 16
hidden_dim = 32
n_layers = 1
n_heads = 4
n_kv_heads = 2
head_dim = dim // n_heads
kv_dim = n_kv_heads * head_dim
vocab_size = 16
seq_len = 16

random.seed(123)

def rand_f32(n, s=0.1):
    return [random.uniform(-s, s) for _ in range(n)]

tensors = {
    "model.embed_tokens.weight": ([vocab_size, dim], rand_f32(vocab_size * dim)),
    "model.layers.0.input_layernorm.weight": ([dim], [1.0] * dim),
    "model.layers.0.self_attn.q_proj.weight": ([dim, dim], rand_f32(dim * dim)),
    "model.layers.0.self_attn.k_proj.weight": ([kv_dim, dim], rand_f32(kv_dim * dim)),
    "model.layers.0.self_attn.v_proj.weight": ([kv_dim, dim], rand_f32(kv_dim * dim)),
    "model.layers.0.self_attn.o_proj.weight": ([dim, dim], rand_f32(dim * dim)),
    "model.layers.0.post_attention_layernorm.weight": ([dim], [1.0] * dim),
    "model.layers.0.mlp.gate_proj.weight": ([hidden_dim, dim], rand_f32(hidden_dim * dim)),
    "model.layers.0.mlp.up_proj.weight": ([hidden_dim, dim], rand_f32(hidden_dim * dim)),
    "model.layers.0.mlp.down_proj.weight": ([dim, hidden_dim], rand_f32(dim * hidden_dim)),
    "model.norm.weight": ([dim], [1.0] * dim),
    "lm_head.weight": ([vocab_size, dim], rand_f32(vocab_size * dim)),
}

header = {}
data_bytes = bytearray()
for name, (shape, vals) in tensors.items():
    start = len(data_bytes)
    raw = struct.pack(f"<{len(vals)}f", *vals)
    data_bytes.extend(raw)
    end = len(data_bytes)
    header[name] = {
        "dtype": "F32",
        "shape": shape,
        "data_offsets": [start, end],
    }

header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
while len(header_bytes) % 8 != 0:
    header_bytes += b" "

with open(os.path.join(OUT_DIR, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    f.write(data_bytes)

config = {
    "hidden_size": dim,
    "intermediate_size": hidden_dim,
    "num_hidden_layers": n_layers,
    "num_attention_heads": n_heads,
    "num_key_value_heads": n_kv_heads,
    "vocab_size": vocab_size,
    "max_position_embeddings": seq_len,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
}
with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

tok = {
    "model": {
        "vocab": {
            "<unk>": 0, "<s>": 1, "</s>": 2,
            "h": 3, "e": 4, "l": 5, "o": 6, "\u0120": 7,
            "w": 8, "r": 9, "d": 10, "he": 11, "ll": 12,
            "hello": 13, "\u0120world": 14, "!": 15
        },
        "merges": [
            "h e",
            "l l",
            "he ll",
            "hell o",
            "\u0120 w",
            "o r",
            "l d"
        ]
    }
}
with open(os.path.join(OUT_DIR, "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(tok, f)

print("Generated safetensors + config.json + tokenizer.json in", OUT_DIR)
