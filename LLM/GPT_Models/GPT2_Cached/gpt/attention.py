import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.n_heads=cfg.n_heads
        self.head_dim=cfg.emb_dim//cfg.n_heads
        self.emb_dim=cfg.emb_dim

        # Combined Q, K, V projection
        self.c_attn = nn.Linear(cfg.emb_dim, 3 * cfg.emb_dim, bias=cfg.qkv_bias)
        self.c_proj = nn.Linear(cfg.emb_dim, cfg.emb_dim)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cache=None, use_cache=False):
        """
        x: (batch_size, seq_len, emb_dim)
        cache: optional tuple of (past_k, past_v) where each has shape:
               (batch_size, n_heads, past_seq_len, head_dim)
        use_cache: boolean flag indicating whether to return updated (k, v) cache
        """
        b, seq_len, d=x.shape

        # 1. Project x to Q, K, V
        qkv=self.c_attn(x)

        q, k, v=qkv.split(self.emb_dim, dim=2)

        # 2. Reshape to (batch, n_heads, seq_len, head_dim)
        q = q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. KV Caching Logic
        if cache is not None:
            past_k, past_v=cache

            # Concatenate along sequence dimension (dim=2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Save current k, v for the next step if caching is enabled
        new_cache=(k, v) if use_cache else None

        # 4. Scaled Dot-Product Attention
        # If cache was used and seq_len == 1, we don't need causal masking
        # because the 1 new query token can attend to all past tokens!
        is_causal=(cache is None) and (seq_len>1)

        out=F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=is_causal
        )

        # 5. Reshape back to (batch, seq_len, emb_dim) and project output
        out=out.transpose(1, 2).contiguous().view(b, seq_len, d)
        out=self.c_proj(out)
        out=self.drop(out)

        return out, new_cache

        
