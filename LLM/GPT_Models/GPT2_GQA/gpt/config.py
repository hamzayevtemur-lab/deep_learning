from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    context_length: int = 1024
    emb_dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4       # GQA: 4 Key and Value heads (12 // 4 = 3 queries per KV head!)
    n_layers: int = 12
    dropout: float = 0.0
    qkv_bias: bool = True