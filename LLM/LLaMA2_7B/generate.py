import torch
import torch.nn.functional as F
from llama import LlamaTinyConfig, LlamaForCausalLM


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = None,
) -> torch.Tensor:
    """Sample the next token using greedy argmax or temperature + top-k sampling.

    Args:
        logits: Tensor of shape [B, vocab_size]
        temperature: Sampling temperature. 0.0 or negative means greedy argmax.
        top_k: If set, only sample from the top-k most likely tokens.
    """
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None and top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        min_values = values[:, -1, None]
        logits = torch.where(
            logits < min_values,
            torch.full_like(logits, float("-inf")),
            logits,
        )

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_without_cache(
    model: LlamaForCausalLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int = None,
    eos_token_id: int = 2,
) -> torch.Tensor:
    """Standard autoregressive generation without caching.

    Every decoding step feeds the full prefix sequence [B, T] into the model.
    """
    model.eval()
    for _ in range(max_new_tokens):
        # Forward pass over the full context window
        out = model(idx, use_cache=False)
        logits = out["logits"]

        # Predict next token from the last position
        next_token_logits = logits[:, -1, :]
        next_token = sample_next_token(
            next_token_logits, temperature=temperature, top_k=top_k
        )

        idx = torch.cat([idx, next_token], dim=1)

        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

    return idx


@torch.no_grad()
def generate_with_cache(
    model: LlamaForCausalLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int = None,
    eos_token_id: int = 2,
) -> torch.Tensor:
    """Fast autoregressive generation using Key-Value (KV) caching.

    1. Prefill Phase: process the entire prompt of length T once to populate the KV cache.
    2. Decoding Phase: pass only the single newest token (T=1) on subsequent steps.
    """
    model.eval()

    # 1. Prefill Phase: process full prompt once
    out = model(idx, use_cache=True)
    logits = out["logits"]
    past_key_values = out["past_key_values"]

    next_token_logits = logits[:, -1, :]
    next_token = sample_next_token(
        next_token_logits, temperature=temperature, top_k=top_k
    )

    generated = [next_token]

    if eos_token_id is not None and (next_token == eos_token_id).all():
        return torch.cat([idx, next_token], dim=1)

    # 2. Decoding Phase: pass ONLY the newest token (seq_len = 1) each step
    for _ in range(max_new_tokens - 1):
        out = model(next_token, past_key_values=past_key_values, use_cache=True)
        logits = out["logits"]
        past_key_values = out["past_key_values"]

        next_token_logits = logits[:, -1, :]
        next_token = sample_next_token(
            next_token_logits, temperature=temperature, top_k=top_k
        )

        generated.append(next_token)

        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

    return torch.cat([idx] + generated, dim=1)


def main():
    print("=" * 65)
    print("  LLaMA 2 Generation with KV Caching Verification")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 1. Instantiate model with test config
    print("\n1. Initializing LLaMA 2 (TinyConfig) model...")
    cfg = LlamaTinyConfig()
    model = LlamaForCausalLM(cfg).to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Model initialized! Total parameters: {num_params:,}")

    # 2. Prepare dummy prompt tokens [Batch=1, Seq_len=6]
    prompt_ids = torch.tensor([[1, 306, 4658, 278, 6593, 310]], device=device)
    max_new_tokens = 15
    print(f"\n2. Prompt token IDs: {prompt_ids.tolist()[0]}")
    print(f"   Generating {max_new_tokens} new tokens...")

    # 3. Generate without cache
    print("\n3. Running generation WITHOUT cache (baseline)...")
    out_no_cache = generate_without_cache(
        model, prompt_ids.clone(), max_new_tokens=max_new_tokens, temperature=0.0
    )
    tokens_no_cache = out_no_cache[0].tolist()
    print(f"   Tokens generated: {tokens_no_cache}")

    # 4. Generate with KV cache
    print("\n4. Running generation WITH KV cache (optimized)...")
    out_with_cache = generate_with_cache(
        model, prompt_ids.clone(), max_new_tokens=max_new_tokens, temperature=0.0
    )
    tokens_with_cache = out_with_cache[0].tolist()
    print(f"   Tokens generated: {tokens_with_cache}")

    # 5. Mathematical Equivalence Check
    is_identical = torch.equal(out_no_cache, out_with_cache)
    print("\n" + "-" * 65)
    print(f"Mathematical Equivalence Check: {'PASSED ✓' if is_identical else 'FAILED ✗'}")
    print(f"Are outputs 100% identical? -> {is_identical}")
    print("-" * 65)


if __name__ == "__main__":
    main()

