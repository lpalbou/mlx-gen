import mlx.core as mx
from mlx import nn

from mflux.models.flux2.model.flux2_transformer.attention import Flux2Attention
from mflux.models.flux2.model.flux2_transformer.feed_forward import Flux2FeedForward


class Flux3Block(nn.Module):
    EPS = 1e-6

    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, mlp_ratio: float = 3.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=Flux3Block.EPS, affine=False)
        self.attn = Flux2Attention(dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=Flux3Block.EPS)
        self.ff = Flux2FeedForward(dim=dim, mult=mlp_ratio)

    def __call__(
        self,
        x: mx.array,
        rotary_emb: tuple[mx.array, mx.array],
        modulation: tuple[mx.array, mx.array, mx.array],
    ) -> mx.array:
        # Attention and feed-forward read the same modulated input and share one gate.
        shift, scale, gate = modulation
        x_mod = (1 + scale) * self.norm(x) + shift
        attn_out, _ = self.attn(x_mod, None, rotary_emb)
        return x + gate * (attn_out + self.ff(x_mod))
