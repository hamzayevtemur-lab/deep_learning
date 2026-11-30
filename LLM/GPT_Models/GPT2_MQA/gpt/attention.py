import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiQueryAttention(nn.Module):
    """
    Multi-Query Attention (MQA) with KV Caching:
    - n_heads Queries (e.g. 12)
    - ONLY 1 Key head and 1 Value head (n_kv_heads = 1)
    - Saves 12x KV Cache memory!
    """
    def __init__(self, cfg):
        super().__init__()
        self.n_heads=cfg.n_heads
        self.n_kv_heads=cfg.n_kv_heads
        self.head_dim=cfg.emb_dim//cfg.n_heads

        # Query projection has all n_heads (768-> 768)
        self.W_q=nn.Linear(cfg.emb_dim, cfg.emb_dim, bias=cfg.qkv_bias)

        # Key and Value projections have ONLY n_kv_heads (768 -> 64)
        self.W_k = nn.Linear(cfg.emb_dim, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias)
        self.W_v = nn.Linear(cfg.emb_dim, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias)

        # Output projection back to emb_dim
        self.out_proj = nn.Linear(cfg.emb_dim, cfg.emb_dim)
        self.drop = nn.Dropout(cfg.dropout)


    def forward(self, x, cache=None, use_cache=False):
        b, seq_len, d=x.shape

        # 1. Project Q, K, V
        q = self.W_q(x)  # (b, seq_len, 768)
        k = self.W_k(x)  # (b, seq_len, 64)  <-- Only 1 head!
        v = self.W_v(x)  # (b, seq_len, 64)  <-- Only 1 head!

        # 2. Reshape Q to (b, n_heads, seq_len, head_dim)
        q=q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. Reshape K, V, to (b, 1, seq_len, head_dim)
        k=k.view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v=v.view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 4. KV Cache logic (1 head cached)
        if cache is not None:
            past_k, past_v=cache
            k=torch.cat([past_k, k], dim=2)
            v=torch.cat([past_v, v], dim=2)

        new_cache=(k, v) if use_cache else None



        # 5. Broadcast / expand the 1 Key & Value head to match all 12 Query heads
        # Shape: (b, 1, total_seq, 64) -> (b, 12, total_seq, 64)
        k_expanded = k.expand(-1, self.n_heads, -1, -1)
        v_expanded = v.expand(-1, self.n_heads, -1, -1)


        # 6. Scaled Dot-Product Attention
        is_causal = (cache is None) and (seq_len > 1)

        out=F.scaled_dot_product_attention(
            q, k_expanded, v_expanded, 
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=is_causal
        )

        # 7. Reshape back and project 
        out=(
            out.transpose(1, 2)
            .contiguous()
            .view(b, seq_len, self.n_heads* self.head_dim)
        )

        out=self.out_proj(out)
        
        return self.drop(out), new_cache

