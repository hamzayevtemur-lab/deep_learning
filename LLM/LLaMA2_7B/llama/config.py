from dataclasses import dataclass
from typing import Optional


@dataclass
class LlamaConfig:
   vocab_size: int=32000
   hidden_size: int=4096
   intermediate_size: int=11008 # Standard SwiGLU dimension for LLaMA 2 7B

   num_hidden_layers: int=32
   num_attention_heads: int=32
   num_key_value_heads: int=32

   max_position_embeddings: int=4096

   rope_theta: float=10000.0
   rms_norm_eps: float=1e-5


   @property
   def head_dim(self)-> int:
    return self.hidden_size // self.num_attention_heads




@dataclass
class LlamaTinyConfig(LlamaConfig):
    vocab_size: int = 32000
    hidden_size: int = 512
    intermediate_size: int = 1376

    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    
    max_position_embeddings: int = 1024

