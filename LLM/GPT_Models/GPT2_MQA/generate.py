import torch
from gpt import GPT2Model, GPTConfig
from load_weights import load_pretrained_weights
from transformers import GPT2TokenizerFast


@torch.no_grad()
def generate_mqa(model, idx, max_new_tokens=40):
    """Generates text autoregressively using Multi-Query Attention and KV

    Caching.
    """
    # 1. Prefill Phase: process full prompt once
    logits, past_key_values = model(idx, use_cache=True)
    next_token_logits = logits[:, -1, :]
    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

    generated = [next_token]

    # Inspect cache shape from Layer 0
    k_sample, v_sample = past_key_values[0]
    print(f"⚡ MQA KV Cache Tensor Shape: {k_sample.shape}")
    print(
        f"   (Batch={k_sample.shape[0]}, KV_Heads={k_sample.shape[1]} [ONLY 1!],"
        f" SeqLen={k_sample.shape[2]}, Dim={k_sample.shape[3]})"
    )

    if next_token.item() == 50256:  # <|endoftext|>
        return idx

    # 2. Decoding Phase: feed 1 single token at a time
    for _ in range(max_new_tokens - 1):
        logits, past_key_values = model(
            next_token, past_key_values=past_key_values, use_cache=True
        )
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        if next_token.item() == 50256:
            break

        generated.append(next_token)

    return torch.cat([idx] + generated, dim=1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("  GPT-2 with Multi-Query Attention (MQA) Generation Demo")
    print("=" * 60)

    cfg = GPTConfig()
    model = GPT2Model(cfg)
    model = load_pretrained_weights(model)
    model.to(device)
    model.eval()

    tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")

    prompt = "The secret to understanding deep learning is"
    input_ids = torch.tensor([tokenizer.encode(prompt)], device=device)

    print(f"\nPrompt: {prompt}\n")
    print("Generating with MQA KV Cache...")
    out_ids = generate_mqa(model, input_ids, max_new_tokens=40)
    output_text = tokenizer.decode(out_ids[0].tolist())

    print("\n" + "=" * 60)
    print("GENERATED TEXT:")
    print("=" * 60)
    print(output_text)
    print("=" * 60)


if __name__ == "__main__":
    main()