import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import tiktoken
from config import BATCH_SIZE


class AGNewsDataset(Dataset):
    def __init__(self, split_data, tokenizer, max_length=128, pad_token_id=50256):
        # sh0416/ag_news labels are 1-indexed (1, 2, 3, 4); shift to 0-indexed (0, 1, 2, 3) for PyTorch cross-entropy
        self.labels = [int(l) - 1 for l in split_data["label"]]

        # Combine headline title and description
        texts = [f"{t} {d}" for t, d in zip(split_data["title"], split_data["description"])]

        self.encoded_texts = [tokenizer.encode(text) for text in texts]
        self.max_length = max_length

        # Truncate and pad
        self.encoded_texts = [
            seq[:self.max_length] + [pad_token_id] * max(0, self.max_length - len(seq[:self.max_length]))
            for seq in self.encoded_texts
        ]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encoded_texts[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )


def get_dataloaders(max_length=128, train_samples=5000, val_samples=1000):
    tokenizer = tiktoken.get_encoding("gpt2")
    ds = load_dataset("sh0416/ag_news")

    # Use a subset for fast, effective training (or use full ds['train'] for full run)
    train_split = ds["train"].select(range(train_samples))
    val_split = ds["test"].select(range(val_samples))

    train_ds = AGNewsDataset(train_split, tokenizer, max_length=max_length)
    val_ds = AGNewsDataset(val_split, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, tokenizer