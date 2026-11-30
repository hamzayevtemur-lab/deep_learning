import torch
import torch.nn as nn
from .attention import MultiQueryAttention
from .config import GPTConfig


class LayerNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()

        self.eps=eps
        self.weight=nn.Parameter(torch.ones(emb_dim))
        self.bias=nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean=x.mean(dim=-1, keepdim=True)
        var=x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x=(x-mean)/torch.sqrt(var+self.eps)

        return self.weight * norm_x+ self.bias



class GELU(nn.Module):
    def forward(self, x):
        return (
            0.5* x* (
                1.0+ torch.tanh(
                    (2.0 / 3.141592653589793) ** 0.5
                    * (x + 0.044715 * torch.pow(x, 3.0))
                )
            )
        )



class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc=nn.Linear(cfg.emb_dim, 4*cfg.emb_dim)
        self.gelu=GELU()
        self.c_proj=nn.Linear(4*cfg.emb_dim, cfg.emb_dim)
        self.drop=nn.Dropout(cfg.dropout)

    
    def forward(self, x):
        x=self.c_fc(x)
        x=self.gelu(x)
        x=self.c_proj(x)
        return self.drop(x)


    

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.emb_dim)
        # Uses MultiQueryAttention instead of standard MHA
        self.attn = MultiQueryAttention(cfg)
        self.ln_2 = LayerNorm(cfg.emb_dim)
        self.mlp = FeedForward(cfg)

    def forward(self, x, cache=None, use_cache=False):
        # Attention with residual connection and MQA KV-caching
        attn_out, new_cache=self.attn(
            self.ln_1(x), cache=cache, use_cache=use_cache
        )
        x=x+attn_out

        # MLP with residual coonection
        x=x+self.mlp(self.ln_2(x))
        return x, new_cache

    


class GPT2Model(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()

        self.cfg = cfg

        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(cfg.vocab_size, cfg.emb_dim),
            "wpe": nn.Embedding(cfg.context_length, cfg.emb_dim),
            "drop": nn.Dropout(cfg.dropout),
            "h": nn.ModuleList(
                [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
            ),
            "ln_f": LayerNorm(cfg.emb_dim),
        })

        self.lm_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and LM head
        self.lm_head.weight = self.transformer["wte"].weight

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        """input_ids: (batch_size, seq_len)

        past_key_values: list of (past_k, past_v) tuples from each layer, where
        each tensor has shape: (batch_size, 1, past_seq_len, head_dim)
        use_cache: boolean flag indicating whether to return updated cache
        """
        b, seq_len = input_ids.shape
        device = input_ids.device

        # Offset positional IDs by cache length
        if past_key_values is not None and past_key_values[0] is not None:
            past_len = past_key_values[0][0].shape[2]
            pos_ids = torch.arange(past_len, past_len + seq_len, device=device)
        else:
            pos_ids = torch.arange(0, seq_len, device=device)


        # Embeddings
        tok_emb = self.transformer["wte"](input_ids)
        pos_emb = self.transformer["wpe"](pos_ids)
        x = self.transformer["drop"](tok_emb + pos_emb)

        # Pass through all 12 MQA Transformer blocks
        new_past_key_values = [] if use_cache else None

        for i, block in enumerate(self.transformer["h"]):
            layer_cache=(
                past_key_values[i] if past_key_values is not None else None
            )
            x, updated_cache=block(x, cache=layer_cache, use_cache=use_cache)

            if use_cache:
                new_past_key_values.append(updated_cache)
            
        
        # Final LayerNorm & LM Head
        x = self.transformer["ln_f"](x)
        logits = self.lm_head(x)


        if use_cache:
            return logits, new_past_key_values
        return logits



    
