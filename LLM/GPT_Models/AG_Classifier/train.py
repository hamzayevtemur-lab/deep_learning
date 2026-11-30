import torch
import torch.nn.functional as F
from config import ModelArgs, NUM_CLASSES, LEARNING_RATE, NUM_EPOCHS
from model import GPT2LMHeadModel
from load_weights import load_pretrained_weights
from dataset import get_dataloaders
from evaluate import calc_accuracy, calc_loss


def setup_model(mode="partial", device="cpu"):
    """
    mode options:
      - 'scratch': Train custom model from random initialization
      - 'partial': Pretrained weights, freeze backbone, train only last block + head
      - 'full':    Pretrained weights, fine-tune all layers
    """

    args = ModelArgs()
    model = GPT2LMHeadModel(args, num_classes=NUM_CLASSES)

    if mode in ("partial", "full"):
        load_pretrained_weights(model, "openai-community/gpt2")


    if mode=="partial":
        # Freeze all layers
        for param in model.parameters():
            param.requires_grad=False

        # Unfreeze classifier head, final norm, and last transformer block
        for param in model.classifier.parameters():
            param.requires_grad = True
        for param in model.transformer.ln_f.parameters():
            param.requires_grad = True
        for param in model.transformer.h[-1].parameters():
            param.requires_grad = True


    
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    print(f"Model [{mode.upper()}]: Trainable Parameters: {sum(p.numel() for p in trainable_params):,}")

    return model, trainable_params



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load data
    train_loader, val_loader, tokenizer = get_dataloaders(max_length=128, train_samples=5000, val_samples=1000)

    # 2. Select mode: 'partial', 'full', or 'scratch'
    mode = "partial"
    model, trainable_params = setup_model(mode=mode, device=device)
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=0.1)

    # 3. Training Loop
    print("\n--- Starting Training ---")
    for epoch in range(NUM_EPOCHS):
        model.train()
        for step, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            if step % 100 == 0:
                print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Step {step:04d} | Batch Loss: {loss.item():.4f}")

        # Validation at end of each epoch
        val_acc = calc_accuracy(model, val_loader, device)
        val_loss = calc_loss(model, val_loader, device)
        print(f"--> Epoch {epoch+1} Complete | Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc*100:.2f}%\n")


    # 4. Save trained classifier
    torch.save(model.state_dict(), f"ag_news_gpt2_{mode}.pth")
    print(f"Model saved to ag_news_gpt2_{mode}.pth!")



if __name__ == "__main__":
    main()

    