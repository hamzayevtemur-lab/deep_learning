import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import LlamaAttention
from .config import LlamaConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm).

    Matches LLaMA 2's implementation: scales activations by root-mean-square
    without subtracting the mean or using bias parameters:
        RMS(x) = sqrt( mean(x^2) + eps )
        y = (x / RMS(x)) * gamma

    Shape:
        Input:  [B, T, dim]
        Output: [B, T, dim]
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Learnable scale parameter gamma: [dim]
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Compute mean of squares along the last dimension:
        #    x: [B, T, dim] -> variance: [B, T, 1]
        variance = x.pow(2).mean(-1, keepdim=True)

        # 2. Normalize and scale by gamma:
        #    x_norm: [B, T, dim]
        x_norm = x * torch.rsqrt(variance + self.eps)

        # 3. Element-wise multiply with learnable weight gamma: [B, T, dim]
        return x_norm * self.weight


class LlamaMLP(nn.Module):
    """SwiGLU Feed-Forward Network:

    Computes: down_proj( SiLU(gate_proj(x)) * up_proj(x) )

    Dimensions (LLaMA 2 7B):
        - hidden_size = 4096
        - intermediate_size = 11008 (approx. 8/3 * hidden_size, rounded to 256)
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config

        # Projections without bias
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through SwiGLU MLP.

        Shapes:
            x:              [B, T, hidden_size]       e.g., [B, T, 4096]
            gate_proj(x):   [B, T, intermediate_size] e.g., [B, T, 11008]
            up_proj(x):     [B, T, intermediate_size] e.g., [B, T, 11008]
            gate * up:      [B, T, intermediate_size] (element-wise multiplication)
            down_proj(...): [B, T, hidden_size]       e.g., [B, T, 4096]
        """
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class LlamaDecoderLayer(nn.Module):
    """A single Transformer Decoder Layer for LLaMA 2.

    Architecture (Pre-LayerNorm with Residual Connections):
        1. Input -> RMSNorm -> Multi-Head Attention (RoPE + KV cache) -> + Residual
        2.       -> RMSNorm -> SwiGLU MLP                             -> + Residual
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config

        # 1. Pre-attention RMSNorm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 2. Self Attention with RoPE and KV Cache
        self.self_attn = LlamaAttention(config)

        # 3. Post-attention RMSNorm
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # 4. SwiGLU Feed-Forward Network
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: tuple = None,
        use_cache: bool = True,
    ):
        """Forward pass for a single decoder layer.

        Shapes:
            x: [B, T, hidden_size]
            past_key_values: tuple of (past_key, past_value) for THIS layer:
                - None during prefill
                - [B, num_heads, past_len, head_dim] during decoding
            present_key_values: tuple of (key, value) for THIS layer:
                - [B, num_heads, past_len + T, head_dim]
        """
        # 1. Pre-RMSNorm Attention with residual connection
        residual = x
        x = self.input_layernorm(x)  # [B, T, hidden_size]
        x, present_key_values = self.self_attn(
            x,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )  # x: [B, T, hidden_size]
        x = residual + x  # Residual add: [B, T, hidden_size]

        # 2. Pre-RMSNorm MLP with residual connection
        residual = x
        x = self.post_attention_layernorm(x)  # [B, T, hidden_size]
        x = self.mlp(x)  # [B, T, hidden_size]
        x = residual + x  # Residual add: [B, T, hidden_size]

        return x, present_key_values


class LlamaModel(nn.Module):
    """The core LLaMA 2 Transformer Backbone (without the final language modeling head).

    Contains:
        - Word token embedding lookup: vocab_size (32,000) -> hidden_size (4096)
        - Stack of 32 LlamaDecoderLayers
        - Final RMSNorm layer
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config

        # Word Token Embeddings: maps token IDs to vectors of size hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Stack of 32 Decoder Layers
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

        # Final RMSNorm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list = None,
        use_cache: bool = True,
        position_ids: torch.Tensor = None,
    ):
        """Forward pass for the full LLaMA Transformer backbone.

        Shapes:
            input_ids: [B, T]
                - Prefill:  T = prompt_length (e.g., [1, 8])
                - Decoding: T = 1             (e.g., [1, 1])

            past_key_values: A Python list of length `num_hidden_layers` (32 layers).
                Each element in the list is a tuple: (past_key, past_value)
                Shape of each past_key and past_value:
                    [B, num_attention_heads, past_len, head_dim]
                    e.g., [1, 32, past_len, 128]

            position_ids: [1, T]
                - Prefill:  [0, 1, 2, ..., T - 1]
                - Decoding: [past_len] (points to the absolute position in the sequence!)

            present_key_values: A Python list of length `num_hidden_layers` (32 layers).
                Each element is updated: (key, value)
                Shape of each tensor:
                    [B, num_attention_heads, past_len + T, head_dim]

        Returns:
            x: Hidden states of shape [B, T, hidden_size]
            present_key_values: Updated KV cache list for all 32 layers
        """
        B, T = input_ids.shape

        # 1. Determine Past Cache Length and Compute Position IDs
        past_len = 0
        if past_key_values is not None and past_key_values[0] is not None:
            # past_key shape is [B, num_heads, past_len, head_dim] -> dimension 2 is past_len
            past_len = past_key_values[0][0].shape[2]

        if position_ids is None:
            # e.g., if past_len=10 and T=1: position_ids = tensor([[10]])
            # e.g., if past_len=0  and T=8: position_ids = tensor([[0, 1, ..., 7]])
            position_ids = torch.arange(
                past_len, past_len + T, device=input_ids.device
            ).unsqueeze(0)

        # 2. Token Embedding Lookup
        # input_ids: [B, T] -> x: [B, T, hidden_size]
        x = self.embed_tokens(input_ids)
        present_key_values = [] if use_cache else None

        # 3. Pass through all 32 Decoder Layers sequentially
        for i, layer in enumerate(self.layers):
            layer_past = (
                past_key_values[i] if past_key_values is not None else None
            )

            # Pass through layer i:
            # layer_present is a tuple of (k, v) for this specific layer
            x, layer_present = layer(
                x,
                position_ids=position_ids,
                past_key_values=layer_past,
                use_cache=use_cache,
            )

            if use_cache:
                present_key_values.append(layer_present)

        # 4. Final RMSNorm
        # x: [B, T, hidden_size] -> x: [B, T, hidden_size]
        x = self.norm(x)

        return x, present_key_values


class LlamaForCausalLM(nn.Module):
    """LLaMA 2 Model with an LM Head for Autoregressive Language Modeling.

    Wraps LlamaModel and projects the final hidden representations into vocab logits.
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.model = LlamaModel(config)

        # Language Modeling Head:
        # Maps hidden representations to unnormalized vocabulary logits:
        # Input:  [B, T, hidden_size] (e.g., [B, T, 4096])
        # Output: [B, T, vocab_size]  (e.g., [B, T, 32000])
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list = None,
        use_cache: bool = True,
        position_ids: torch.Tensor = None,
    ):
        """Forward pass for Causal Language Modeling.

        Args:
            input_ids: [B, T] tensor of input token IDs.
            past_key_values: List of (past_key, past_value) tuples for each layer.
            use_cache: Whether to return updated KV cache.
            position_ids: Optional explicit position indices.

        Returns:
            Dictionary containing:
                "logits": [B, T, vocab_size] next-token prediction logits
                "past_key_values": List of 32 (key, value) cache tuples
        """
        # 1. Run through the transformer backbone:
        # hidden_states: [B, T, hidden_size]
        hidden_states, present_key_values = self.model(
            input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_ids=position_ids,
        )

        # 2. Project to vocabulary logits:
        # [B, T, hidden_size] @ [hidden_size, vocab_size] -> [B, T, vocab_size]
        logits = self.lm_head(hidden_states)

        return {
            "logits": logits,
            "past_key_values": present_key_values,
        }
