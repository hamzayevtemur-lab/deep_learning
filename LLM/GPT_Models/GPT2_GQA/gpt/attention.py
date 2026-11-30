import torch
import torch.nn as nn
import torch.nn.functional as F

def repeat_kv(x, num_repeats):
    """
    Repeats Key/Value heads across the query groups.
    Shape: (b, n_kv_heads, seq_len, head_dim) -> (b, n_heads, seq_len, head_dim)
    """
    b, n_kv_heads, seq_len, head_dim=x.shape

    if num_repeats==1:
        return x

    return (
        x[:, :, None, :, :]
        .expand(b, n_kv_heads, num_repeats, seq_len, head_dim)
        .reshape(b, n_kv_heads * num_repeats, seq_len, head_dim)
    )



class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA):
    - n_heads Queries (e.g. 12)
    - n_kv_heads Keys and Values (e.g. 4)
    - Each KV head is shared across (n_heads // n_kv_heads = 3) Query heads.
    - Standard architecture in LLaMA 2/3, Mistral, and Gemma.
    """
    def __init__(self, cfg):
        super().__init__()
        self.n_heads=cfg.n_heads
        self.n_kv_heads=cfg.n_kv_heads
        self.num_repeats=cfg.n_heads//cfg.n_kv_heads
        self.head_dim=cfg.emb_dim//cfg.n_heads

        # Query projection (768 -> 768)
        self.W_q = nn.Linear(cfg.emb_dim, cfg.emb_dim, bias=cfg.qkv_bias)

        # Key and Value projections for 4 heads only! (768 -> 4 * 64 = 256)
        self.W_k = nn.Linear(
            cfg.emb_dim, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias
        )
        self.W_v = nn.Linear(
            cfg.emb_dim, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias
        )

        # Output projection back to emb_dim
        self.out_proj=nn.Linear(cfg.emb_dim, cfg.emb_dim)
        self.drop=nn.Dropout(cfg.dropout)

    
    def forward(self, x, cache=None, use_cache=False):
        b, seq_len, d=x.shape

        # 1. Project Q (12 heads), K (4 heads), V (4 heads)
        q = self.W_q(x)  # (b, seq_len, 768)
        k = self.W_k(x)  # (b, seq_len, 256) -> 4 heads!
        v = self.W_v(x)  # (b, seq_len, 256) -> 4 heads!

        # 2. Reshape to (b, num_heads, seq_len, head_dim)
        q = q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 3. KV Cache logic (stores 4 heads instead of 12!)
        if cache is not None:
            past_k, past_v=cache
            k=torch.cat([past_k, k], dim=2)
            v=torch.cat([past_v, v], dim=2)

        new_cache=(k, v) if use_cache else None

        # 4. Repeat 4 KV heads across each of the 3 query groups -> 12 heads
        # Shape: (b, 4, seq_len, 64) -> (b, 12, seq_len, 64)
        k_repeated = repeat_kv(k, self.num_repeats)
        v_repeated = repeat_kv(v, self.num_repeats)

        # 5. Scaled Dot-Product Attention
        is_causal = (cache is None) and (seq_len > 1)
        out = F.scaled_dot_product_attention(
            q,
            k_repeated,
            v_repeated,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=is_causal,
        )

        # 6. Reshape back and project
        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(b, seq_len, self.n_heads * self.head_dim)
        )
        
        out = self.out_proj(out)

        return self.drop(out), new_cache

