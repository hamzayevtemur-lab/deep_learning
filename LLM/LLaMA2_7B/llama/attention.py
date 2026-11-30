import torch
import torch.nn as nn
import torch.nn.functional as F
from .rope import RotaryEmbedding


class LlamaAttention(nn.Module):
    """Multi-Head Attention with Rotary Position Embeddings (RoPE) and Key-Value (KV) Caching.

    LLaMA 2 7B Architecture Specifications:
        - hidden_size = 4096
        - num_attention_heads = 32
        - head_dim = hidden_size // num_attention_heads = 128
        - No projection bias terms (bias=False for Q, K, V, O)
    """

    def __init__(self, config):
        super().__init__()

        self.config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.head_dim

        # Linear projections for queries, keys, values, and output (all without bias)
        # Input:  [B, T, hidden_size]
        # Output: [B, T, hidden_size]
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        # Rotary Positional Embedding helper
        self.rotary_emb = RotaryEmbedding(self.head_dim, config.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: tuple[torch.Tensor, torch.Tensor] = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Forward pass for LLaMA Attention.

        Args:
            x: Input activations of shape [B, T, hidden_size]
               - During Prefill:  T = prompt_length (e.g., 8, 128, 512)
               - During Decoding: T = 1 (only the single newest token!)
            position_ids: Token position indices of shape [1, T] or [B, T]
            past_key_values: Cached keys and values from prior decoding steps:
               tuple of (past_key, past_value)
               - During Prefill: None
               - During Decoding: each tensor has shape [B, num_heads, past_len, head_dim]
            use_cache: Whether to return updated (key, value) tensors for caching.

        Returns:
            output: Attention output of shape [B, T, hidden_size]
            present_key_values: Updated (key, value) cache tuple:
               each tensor has shape [B, num_heads, past_len + T, head_dim]
        """
        B, T, C = x.shape  # B = batch_size, T = seq_len, C = hidden_size


        # 1. Linear Projections (Q, K, V)
        # x:      [B, T, hidden_size]
        # q, k, v: [B, T, hidden_size]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)


        # 2. Reshape and Transpose for Multi-Head Attention
        # Split hidden_size (4096) into num_heads (32) x head_dim (128):
        # .view(B, T, num_heads, head_dim):
        #      shape -> [B, T, 32, 128]
        # .transpose(1, 2):
        #      shape -> [B, 32, T, 128]  ([B, num_heads, T, head_dim])
        q = q.view(B, T, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_attention_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_attention_heads, self.head_dim).transpose(1, 2)


        # 3. Apply Rotary Positional Embeddings (RoPE)
        # Rotates q and k based on position_ids:
        # Shapes remain unchanged: [B, num_heads, T, head_dim]
        # Note: RoPE is applied BEFORE caching keys, so cached keys are position-encoded!
        q, k = self.rotary_emb(q, k, position_ids)

        # 4. Key-Value (KV) Caching Logic
        key = k
        value = v
        if past_key_values is not None:
            past_key, past_value = past_key_values
            # Concatenate along the sequence length dimension (dim=2):
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)

        # Cache tuple containing full history up to current step:
        # Shape of each: [B, num_heads, total_seq_len, head_dim]
        present_key_values = (key, value) if use_cache else None


        # 5. Scaled Dot-Product Attention (Flash / SDPA)

        # Query: [B, num_heads, T, head_dim]            (T = prompt_len in prefill, 1 in decode)
        # Key:   [B, num_heads, total_seq_len, head_dim] (total_seq_len = past_len + T)
        # Value: [B, num_heads, total_seq_len, head_dim] (total_seq_len = past_len + T)
        
        # Attention Matrix: (Query @ Key.T) / sqrt(head_dim) -> [B, num_heads, T, total_seq_len]
        # Output: Attention Matrix @ Value -> [B, num_heads, T, head_dim]
        is_causal = (past_key_values is None) and (T > 1)
        attn_output = F.scaled_dot_product_attention(
            q, key, value, is_causal=is_causal
        )  # Shape: [B, num_heads, T, head_dim]


        # 6. Reshape and Project Output
        # .transpose(1, 2):
        #      [B, num_heads, T, head_dim] -> [B, T, num_heads, head_dim]
        # .contiguous().view(B, T, hidden_size):
        #      Merge all heads back: [B, T, 32 * 128] = [B, T, 4096]
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        )

        # Output linear projection: [B, T, hidden_size] -> [B, T, hidden_size]
        output = self.o_proj(attn_output)

        return output, present_key_values
