import os
import torch
import tiktoken
from gpt import GPTModel, GPT_CONFIG_124M, generate, text_to_token_ids, token_ids_to_text

def main():
    device = torch.device("cuda" 
    if torch.cuda.is_available() 
    else "mps" 
    if torch.backends.mps.is_available() 
    else "cpu"
    )

    cfg=GPT_CONFIG_124M
    model=GPTModel(cfg).to(device)

    # Load weights if trained, otherwise tests untrained model
    weights_path = "model.pth"

    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
    else:
        print("Warning: model.pth not found, using untrained random weights.")

    model.eval()
    tokenizer = tiktoken.get_encoding("gpt2")

    prompt = input("\nEnter prompt (or press Enter for default): ").strip()
    if not prompt:
        prompt = "Every effort moves you"

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(prompt, tokenizer).to(device),
        max_new_tokens=30,
        context_size=cfg["context_length"],
        temperature=0.7,
        top_k=25
    )

    generated_text = token_ids_to_text(token_ids, tokenizer)
    
    print("\nGenerated Output:")
    print("-" * 50)
    print(generated_text)
    print("-" * 50)


if __name__ == "__main__":
    main()
