import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelArgs, NUM_CLASSES


class GELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return 0.5 * x * (
            1 + torch.tanh(math.sqrt(2 / math.pi) *
            (x + 0.044715 * x.pow(3)))
        )

    
class LayerNorm(nn.Module):
    def __init__(self, model_dim: int, eps=1e-5):
        super().__init__()
        self.eps=eps
        self.weight=nn.Parameter(torch.ones(model_dim))
        self.bias=nn.Parameter(torch.zeros(model_dim))

    def forward(self, x: torch.Tensor):
        mean=x.mean(dim=-1, keepdim=True)
        var=x.var(dim=-1, keepdim=True, unbiased=False)
        return self.weight * ((x-mean)/torch.sqrt(var+self.eps)) + self.bias

    
class GPT2Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.head_dim=args.model_dim//args.n_heads
        self.n_heads=args.n_heads

        self.c_attn = nn.Linear(args.model_dim, 3 * args.model_dim, bias=args.qkv_bias)
        self.c_proj = nn.Linear(args.model_dim, args.model_dim)

        self.attn_dropout=args.dropout
        self.resid_dropout=nn.Dropout(args.dropout)

    def forward(self, x: torch.Tensor):
        b, seq_len, d_in=x.shape

        qkv=self.c_attn(x)

        q, k, v=qkv.split(d_in, dim=2)

        q = q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        out=F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout, is_causal=True)
        out=out.transpose(1, 2).contiguous().view(b, seq_len, d_in)

        return self.resid_dropout(self.c_proj(out))

    


class GPT2MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.c_fc=nn.Linear(args.model_dim, args.ffn_dim)
        self.gelu=GELU()
        self.c_proj=nn.Linear(args.ffn_dim, args.model_dim)

        self.dropout=nn.Dropout(args.dropout)

    def forward(self, x: torch.Tensor):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class GPT2Block(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.ln_1=LayerNorm(args.model_dim)
        self.attn=GPT2Attention(args)
        self.ln_2=LayerNorm(args.model_dim)
        self.mlp=GPT2MLP(args)

    def forward(self, x):
        x=x+self.attn(self.ln_1(x))
        x=x+self.mlp(self.ln_2(x))
        return x


class GPT2LMHeadModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.args=args
        self.transformer=nn.ModuleDict({
            "wte": nn.Embedding(args.vocab_size, args.model_dim),
            "wpe": nn.Embedding(args.context_length, args.model_dim),
            "h": nn.ModuleList([GPT2Block(args) for _ in range(args.n_layers)]),
            "ln_f": LayerNorm(args.model_dim)
        })

        # Standard GPT-2 language model head
        self.lm_head=nn.Linear(args.model_dim, args.vocab_size, bias=False)

        # Weight tying: share embedding weights with output head
        self.lm_head.weight = self.transformer.wte.weight


    def forward(self, x:torch.Tensor):
        seq_len=x.size(1)
        wte=self.transformer.wte(x)
        wpe=self.transformer.wpe(torch.arange(seq_len, device=x.device))

        x=wte+wpe
        for block in self.transformer.h:
            x=block(x)

        x=self.transformer.ln_f(x)
        return self.lm_head(x)


            

