from dataclasses import dataclass

@dataclass
class ModelArgs:
    model_dim: int=768
    ffn_dim: int=4*768
    n_heads: int=12
    n_layers: int=12
    vocab_size: int=50257
    context_length: int=1024
    dropout: float=0.1
    qkv_bias: bool=True



# AG News dataset has 4 classes
AG_NEWS_CLASSES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

NUM_CLASSES = 4
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
NUM_EPOCHS = 3