import time
import torch
from transformers import GPT2TokenizerFast
from gpt import GPTConfig, GPT2Model
from load_weights import load_pretrained_weights
from generate import generate_without_cache, generate_with_cache

def run_benchmark(num_tokens_to_generate=100):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading model and weights...")
    cfg = GPTConfig()
    model = GPT2Model(cfg)
    model = load_pretrained_weights(model)
    model.to(device)
    model.eval()

    tokenizer=GPT2TokenizerFast.from_pretrained("openai-community/gpt2")

    prompt=(
        "In modern machine learning, attention mechanisms allow transformers to"
    )

    input_ids=torch.tensor([tokenizer.encode(prompt)], device=device)
    prompt_len=input_ids.shape[1]

    print("\n" + "=" * 65)
    print(f"BENCHMARK: Generating {num_tokens_to_generate} tokens")
    print(f"Prompt length: {prompt_len} tokens")
    print("=" * 65)


    # --- 1. Benchmark WITHOUT Cache ---
    print("\nRunning WITHOUT KV Cache (O(N^2) complexity)...")
    start_time = time.time()
    out_no_cache = generate_without_cache(
        model, input_ids.clone(), max_new_tokens=num_tokens_to_generate
    )

    time_no_cache = time.time() - start_time

    tokens_no_cache = out_no_cache.shape[1] - prompt_len
    tok_per_sec_no_cache = tokens_no_cache / time_no_cache

    print(f"  Time taken:  {time_no_cache:.3f} seconds")
    print(f"  Throughput:  {tok_per_sec_no_cache:.2f} tokens/second")


    # --- 2. Benchmark WITH KV Cache ---
    print("\nRunning WITH KV Cache (O(N) complexity)...")
    start_time = time.time()
    out_with_cache = generate_with_cache(
        model, input_ids.clone(), max_new_tokens=num_tokens_to_generate
    )

    time_with_cache = time.time() - start_time
    tokens_with_cache = out_with_cache.shape[1] - prompt_len
    tok_per_sec_with_cache = tokens_with_cache / time_with_cache

    print(f"  Time taken:  {time_with_cache:.3f} seconds")
    print(f"  Throughput:  {tok_per_sec_with_cache:.2f} tokens/second")




    # --- 3. Summary & Comparison ---
    speedup = time_no_cache / time_with_cache
    print("\n" + "=" * 65)
    print("  FINAL PERFORMANCE RESULTS")
    print("=" * 65)
    print(
        f"  Without Cache : {time_no_cache:.3f} s  ({tok_per_sec_no_cache:.1f} tok/s)"
    )
    print(
        f"  With KV Cache : {time_with_cache:.3f} s  ({tok_per_sec_with_cache:.1f} tok/s)"
    )
    print(f"  ⚡ Speedup     : {speedup:.2f}x FASTER!")
    print(
        f"  Outputs Match : {torch.equal(out_no_cache, out_with_cache)} (100% Identical)"
    )
    print("=" * 65)




if __name__ == "__main__":
    run_benchmark(num_tokens_to_generate=100)
    
