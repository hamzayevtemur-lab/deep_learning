from transformers import GPT2TokenizerFast
import torch
from gpt import GPTConfig, GPT2Model
from load_weights import load_pretrained_weights

@torch.no_grad()
def generate_without_cache(model, idx, max_new_tokens):
    """
    Standard generation without caching:
    Every step re-passes the entire sequence up to the current length.
    """
    for _ in range(max_new_tokens):
        # Crop to maximum context window if needed
        idx_cond = idx[:, -model.cfg.context_length :]

        # Forward pass without caching 
        logits=model(idx_cond, use_cache=False)

        # Focus only on the last token logits
        next_token_logits=logits[:, -1, :]

        # Greedy selection (argmax)
        next_token=torch.argmax(next_token_logits, dim=-1, keepdim=True)

        if next_token.item()==50256: 
            break

        idx=torch.cat((idx, next_token), dim=1)

    return idx




@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens):
    """
    Optimized generation using KV caching:
    1. Prefill Phase: process full prompt once, store past_key_values.
    2. Decoding Phase: pass only the single newest token (seq_len = 1).
    """
    # 1. Prefill Phase: full prompt 
    logits, past_key_values=model(idx, use_cache=True)
    next_token_logits=logits[:, -1, :]
    next_token=torch.argmax(next_token_logits, dim=-1, keepdim=True)

    generated=[next_token]

    if next_token.item() == 50256:
        return idx

    # 2. Decoding Phase: 1 token at a time!
    for _ in range(max_new_tokens - 1):
        # Pass ONLY the single new token!
        logits, past_key_values=model(
            next_token, past_key_values=past_key_values, use_cache=True
        )

        next_token_logits=logits[:, -1, :]
        next_token=torch.argmax(next_token_logits, dim=-1, keepdim=True)

        if next_token.item()==50256:
            break

        generated.append(next_token)

    return torch.cat([idx]+generated, dim=1)




def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Initializing GPT-2 (124M) with KV Cache support...")
    cfg=GPTConfig()
    model=GPT2Model(cfg)
    model=load_pretrained_weights(model)
    model.to(device)
    model.eval()

    tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")

    prompt = "Artificial Intelligence will change the future because"
    input_ids = torch.tensor([tokenizer.encode(prompt)], device=device)


    print("\n" + "=" * 60)
    print(f"PROMPT: {prompt}")
    print("=" * 60)

    # 1. Test without cache
    out_no_cache=generate_without_cache(model, input_ids.clone(), max_new_tokens=30)
    text_no_cache=tokenizer.decode(out_no_cache[0].tolist())
    print(f"\n[Without Cache Output]:\n{text_no_cache}")

    # 2. Test with cache
    out_with_cache=generate_with_cache(model, input_ids.clone(), max_new_tokens=30)
    text_with_cache=tokenizer.decode(out_with_cache[0].tolist())
    print(f"\n[With KV Cache Output]:\n{text_with_cache}")

    # 3. Mathematical proof that outputs match
    is_identical = torch.equal(out_no_cache, out_with_cache)
    print("\n" + "-" * 60)
    print(f"Are outputs 100% mathematically identical? -> {is_identical} ✓")
    print("-" * 60)



if __name__ == "__main__":
    main()
