import os
import torch
import tiktoken
from gpt import GPTModel, GPT_CONFIG_124M, create_dataloader, text_to_token_ids, token_ids_to_text, generate_simple



def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0

    if len(data_loader) == 0:
        return float("nan")

    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()

    return total_loss / num_batches

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()

    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)

    model.train()

    return train_loss, val_loss


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 1. Load data
    data_path = os.path.join("data", "the-verdict.txt")
    with open(data_path, "r", encoding="utf-8") as f:
        text_data = f.read()

    # 90% train, 10% validation
    split_idx = int(0.9 * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    cfg = GPT_CONFIG_124M

    torch.manual_seed(123)

    train_loader = create_dataloader(
        train_data, batch_size=2, max_length=cfg["context_length"],
        stride=cfg["context_length"], shuffle=True, drop_last=True
    )
    val_loader = create_dataloader(
        val_data, batch_size=2, max_length=cfg["context_length"],
        stride=cfg["context_length"], shuffle=False, drop_last=False
    )

    # 2. Initialize Model & Optimizer
    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
    tokenizer = tiktoken.get_encoding("gpt2")

    num_epochs = 10
    eval_freq = 5
    eval_iter = 5
    global_step = -1

    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                print(f"Ep {epoch+1} (Step {global_step:04d}): Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Sample generation at end of each epoch
        model.eval()
        prompt = "Every effort moves you"
        token_ids = generate_simple(
            model=model,
            idx=text_to_token_ids(prompt, tokenizer).to(device),
            max_new_tokens=15,
            context_size=cfg["context_length"]
        )
        
        print(f"Sample: {token_ids_to_text(token_ids, tokenizer).replace(chr(10), ' ')}")
    # 3. Save trained weights
    torch.save(model.state_dict(), "model.pth")
    print("\nModel saved to model.pth!")
if __name__ == "__main__":
    train()
