import torch
import torch.nn as nn


def rotate_half_interleave(x: torch.Tensor) -> torch.Tensor:
    """Interleaved rotation matching HuggingFace LLaMA RoPE implementation.

    Rotates adjacent pairs of features in the last dimension:
        x = [x0, x1, x2, x3, ...] -> [-x1, x0, -x3, x2, ...]

    Shape:
        Input:  [..., head_dim]
        Output: [..., head_dim]
    """
    # Split into even and odd feature indices
    # x1: [..., head_dim // 2] (indices 0, 2, 4, ...)
    # x2: [..., head_dim // 2] (indices 1, 3, 5, ...)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]

    # Stack [-x2, x1] along a new final dimension: [..., head_dim // 2, 2]
    # Flatten last two dimensions back to [..., head_dim]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


# Keep backward-compatible alias
rotata_half_interleave = rotate_half_interleave


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE).

    Encodes absolute positions into query and key representations such that
    their dot-product naturally reflects the relative distance between tokens:
        q_m^T * k_n = f(q, k, m - n)

    Formulas:
        theta_i = 1.0 / (theta ** (2 * i / head_dim))  for i in [0, 1, ..., head_dim/2 - 1]
        freqs   = position_ids * theta_i
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta

        # Frequency bands for each dimension pair: [head_dim // 2]
        # Example for head_dim=64: 32 frequencies from 1.0 down to ~1e-4
        freqs = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to queries and keys.

        Args:
            q: Query tensor of shape [B, num_heads, T, head_dim]
            k: Key tensor of shape   [B, num_heads, T, head_dim]
            position_ids: Token position indices of shape [B, T] or [1, T]

        Returns:
            q, k rotated by position angles, keeping shapes [B, num_heads, T, head_dim]
        """
        # 1. position_ids: [1, T] -> unsqueeze to [1, T, 1]
        #    freqs buffer: [head_dim // 2]
        #    Outer product gives angle for each token position and dim-pair:
        #    freqs: [1, T, head_dim // 2]
        freqs = position_ids.unsqueeze(-1).float() * self.freqs

        # 2. Duplicate frequencies to match both elements in each pair:
        #    [1, T, head_dim // 2] -> [1, T, head_dim]
        freqs = torch.repeat_interleave(freqs, 2, dim=-1)

        # 3. Add head dimension for broadcasting across all attention heads:
        #    [1, T, head_dim] -> [1, 1, T, head_dim]
        freqs = freqs.unsqueeze(1)

        # 4. Compute cosine and sine components: [1, 1, T, head_dim]
        cos = freqs.cos()
        sin = freqs.sin()

        # 5. Apply 2D planar rotation:
        #    q_rotated = q * cos(theta) + rotate_half(q) * sin(theta)
        #    Shapes remain: [B, num_heads, T, head_dim]
        q = q * cos + rotate_half_interleave(q) * sin
        k = k * cos + rotate_half_interleave(k) * sin

        return q, k
