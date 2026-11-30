import torch
from transformers import GPT2LMHeadModel as HF_GPT2


@torch.no_grad()
def load_pretrained_weights(model, hf_name="openai-community/gpt2"):

    """Loads official GPT-2 weights from HuggingFace and converts the 12 Key

    and Value heads into 4 Grouped heads for Grouped-Query Attention (GQA) via
    Group Mean Pooling.
    """
    
    print(f"Loading pretrained weights from {hf_name} into GQA Model...")
    hf_model = HF_GPT2.from_pretrained(hf_name)
    hf_sd = hf_model.state_dict()
    our_sd = model.state_dict()

    n_heads = model.cfg.n_heads  # 12
    n_kv_heads = model.cfg.n_kv_heads  # 4
    num_repeats = n_heads // n_kv_heads  # 3 heads per group
    head_dim = model.cfg.emb_dim // n_heads  # 64

    for i in range(model.cfg.n_layers):
        # 1. Extract HuggingFace c_attn weight: (768, 2304) -> Transpose to (2304, 768)
        hf_c_attn_w = hf_sd[f"transformer.h.{i}.attn.c_attn.weight"].t()
        hf_c_attn_b = hf_sd[f"transformer.h.{i}.attn.c_attn.bias"]

        # Split into Q (768), K (768), V (768)
        q_w, k_w, v_w = hf_c_attn_w.split(model.cfg.emb_dim, dim=0)
        q_b, k_b, v_b = hf_c_attn_b.split(model.cfg.emb_dim, dim=0)

        # 2. Assign Q directly (all 12 heads)
        our_sd[f"transformer.h.{i}.attn.W_q.weight"].copy_(q_w)
        our_sd[f"transformer.h.{i}.attn.W_q.bias"].copy_(q_b)

        # 3. Convert 12 heads into 4 heads via Group Mean Pooling:
        # Reshape to (4 groups, 3 heads_per_group, 64, 768) -> average across dim 1 -> (4, 64, 768) -> (256, 768)
        k_w_gqa = (
            k_w.view(n_kv_heads, num_repeats, head_dim, -1)
            .mean(dim=1)
            .reshape(n_kv_heads * head_dim, -1)
        )
        k_b_gqa = (
            k_b.view(n_kv_heads, num_repeats, head_dim)
            .mean(dim=1)
            .reshape(n_kv_heads * head_dim)
        )

        v_w_gqa = (
            v_w.view(n_kv_heads, num_repeats, head_dim, -1)
            .mean(dim=1)
            .reshape(n_kv_heads * head_dim, -1)
        )
        v_b_gqa = (
            v_b.view(n_kv_heads, num_repeats, head_dim)
            .mean(dim=1)
            .reshape(n_kv_heads * head_dim)
        )

        our_sd[f"transformer.h.{i}.attn.W_k.weight"].copy_(k_w_gqa)
        our_sd[f"transformer.h.{i}.attn.W_k.bias"].copy_(k_b_gqa)

        our_sd[f"transformer.h.{i}.attn.W_v.weight"].copy_(v_w_gqa)
        our_sd[f"transformer.h.{i}.attn.W_v.bias"].copy_(v_b_gqa)

        # 4. Attention output projection c_proj (transposed Conv1D -> Linear)
        our_sd[f"transformer.h.{i}.attn.out_proj.weight"].copy_(
            hf_sd[f"transformer.h.{i}.attn.c_proj.weight"].t()
        )
        our_sd[f"transformer.h.{i}.attn.out_proj.bias"].copy_(
            hf_sd[f"transformer.h.{i}.attn.c_proj.bias"]
        )

        # 5. LayerNorms
        our_sd[f"transformer.h.{i}.ln_1.weight"].copy_(
            hf_sd[f"transformer.h.{i}.ln_1.weight"]
        )
        our_sd[f"transformer.h.{i}.ln_1.bias"].copy_(
            hf_sd[f"transformer.h.{i}.ln_1.bias"]
        )
        our_sd[f"transformer.h.{i}.ln_2.weight"].copy_(
            hf_sd[f"transformer.h.{i}.ln_2.weight"]
        )
        our_sd[f"transformer.h.{i}.ln_2.bias"].copy_(
            hf_sd[f"transformer.h.{i}.ln_2.bias"]
        )

        # 6. MLP layers
        our_sd[f"transformer.h.{i}.mlp.c_fc.weight"].copy_(
            hf_sd[f"transformer.h.{i}.mlp.c_fc.weight"].t()
        )
        our_sd[f"transformer.h.{i}.mlp.c_fc.bias"].copy_(
            hf_sd[f"transformer.h.{i}.mlp.c_fc.bias"]
        )
        our_sd[f"transformer.h.{i}.mlp.c_proj.weight"].copy_(
            hf_sd[f"transformer.h.{i}.mlp.c_proj.weight"].t()
        )
        our_sd[f"transformer.h.{i}.mlp.c_proj.bias"].copy_(
            hf_sd[f"transformer.h.{i}.mlp.c_proj.bias"]
        )

    # 7. Global embeddings & final LayerNorm
    our_sd["transformer.wte.weight"].copy_(
        hf_sd["transformer.wte.weight"]
    )
    our_sd["transformer.wpe.weight"].copy_(
        hf_sd["transformer.wpe.weight"]
    )
    our_sd["transformer.ln_f.weight"].copy_(
        hf_sd["transformer.ln_f.weight"]
    )
    our_sd["transformer.ln_f.bias"].copy_(
        hf_sd["transformer.ln_f.bias"]
    )

    model.load_state_dict(our_sd)
    print("✓ Successfully initialized GQA Model with Group-Mean-Pooled weights!")
    return model


if __name__ == "__main__":
    from gpt import GPT2Model, GPTConfig

    cfg = GPTConfig()
    model = GPT2Model(cfg)
    load_pretrained_weights(model)