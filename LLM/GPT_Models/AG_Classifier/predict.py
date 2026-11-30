import torch
import torch.nn as nn
import tiktoken
from config import ModelArgs, NUM_CLASSES, AG_NEWS_CLASSES
from model import GPT2LMHeadModel


def classify_text(text, model, tokenizer, device, max_length=128):
    model.eval()
    tokens = tokenizer.encode(text)[:max_length]
    tokens = tokens + [50256] * (max_length - len(tokens))

    input_tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        pred_class = torch.argmax(probs, dim=-1).item()

    return AG_NEWS_CLASSES[pred_class], probs[0].tolist()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    args = ModelArgs()
    model = GPT2LMHeadModel(args)
    model.lm_head = nn.Linear(args.model_dim, NUM_CLASSES, bias=True)

    weights_path = "ag_news_gpt2_partial.pth"
    import os
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
    else:
        print(f"Warning: {weights_path} not found. Running with untrained weights.")

    model.to(device)
    tokenizer = tiktoken.get_encoding("gpt2")

    samples = [
        "NASA announces new mission to explore Europa ocean.",
        "Real Madrid wins Champions League thriller in extra time.",
        "Federal Reserve signals interest rate adjustments amid inflation."
    ]

    for sample in samples:
        pred_label, probs = classify_text(sample, model, tokenizer, device)
        print(f"\nText: {sample}")
        print(f"Predicted Category: {pred_label}")
        for idx, p in enumerate(probs):
            print(f"  {AG_NEWS_CLASSES[idx]}: {p*100:.1f}%")
