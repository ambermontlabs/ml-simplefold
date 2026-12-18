#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#
# MN-HSP-1: Multi-Norm Hilbert-Space Perceptron blocks for SimpleFold2.
# Replaces standard DiT/Transformer blocks with HSP perceptron chains.

from torch import nn

from simplefold2.model.hsp_layers import (
    AdaLNProjector,
    MNHSPMultiHeadSelfAttention,
    MNHSPPerceptron,
    SwiGLUFeedForward,
    modulate,
)


class DiTHSPBlock(nn.Module):
    """DiT Block with adaptive layer norm zero (adaLN-Zero) conditioning on c, using HSP perceptrons."""

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        mlp_ratio=4.0,
        ffn_bias=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = self_attention_layer()
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFeedForward(
            dim=hidden_size,
            hidden_dim=mlp_hidden_dim,
            bias=ffn_bias,
        )
        self.adaLN_modulation = AdaLNProjector(hidden_size)

    def forward(self, latents, c, **kwargs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        _latents = self.attn(
            modulate(self.norm1(latents), shift_msa, scale_msa), **kwargs
        )
        latents = latents + gate_msa.unsqueeze(1) * _latents
        latents = latents + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(latents), shift_mlp, scale_mlp)
        )
        return latents


class TransformerBlock(nn.Module):
    """Pre-norm transformer block without conditioning."""

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        mlp_ratio=4.0,
        ffn_bias=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = self_attention_layer()
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFeedForward(
            dim=hidden_size,
            hidden_dim=mlp_hidden_dim,
            bias=ffn_bias,
        )

    def forward(self, latents, **kwargs):
        _latents = self.attn(self.norm1(latents), **kwargs)
        latents = latents + _latents
        latents = latents + self.mlp(self.norm2(latents))
        return latents


class MNHSPBlock(nn.Module):
    """Single multi-norm HSP block (MN-HSP-1 version).

    Implements the X-Block from the MN-HSP-Transformer architecture:
        z_l = z_{l-1} + gain_l * [psi(phi_attn), 1] @ W_l

    with progressive gain expansion and early-exit thresholds per block.
    
    Accepts a `self_attention_layer` partial that produces an EfficientSelfAttentionLayer,
    matching the interface expected by config-driven builders.
    """

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        D_state=96,
        gain=1.0,
        l1_bound=0.5,
        linf_bound=0.5,
        early_exit_threshold=None,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.D_state = D_state
        self.gain = gain
        self.early_exit_threshold = early_exit_threshold

        # Standard transformer attention block (injected via config)
        self.attn = self_attention_layer()

        # Multi-norm HSP perceptron block
        self.mnhsp = MNHSPPerceptron(
            D_in=hidden_size + 1,  # includes bias term
            D_state=D_state,
            gain=gain,
            l1_bound=l1_bound,
            linf_bound=linf_bound,
        )

        # Optional MLP skip (like standard transformer)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.ffn = SwiGLUFeedForward(dim=hidden_size, hidden_dim=mlp_hidden_dim)
        self.norm_ffn = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x, **kwargs):
        B, N, C = x.shape

        # Attention branch (standard transformer attention)
        _attn = self.attn(x, **kwargs)
        x = x + _attn

        # HSP Block: z_l = z_{l-1} + gain * [psi; 1] @ W
        q_out = torch.cat([x, torch.ones(B, N, 1, device=x.device)], dim=-1)
        x = x + self.mnhsp.gain * (q_out @ self.mnhsp.W)

        # MLP residual branch
        x = x + self.ffn(self.norm_ffn(x))

        return x


class MNHSPDiTBlock(nn.Module):
    """DiT Block with adaLN-Zero conditioning using HSP perceptrons."""

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        mlp_ratio=4.0,
        D_state=96,
        gain=1.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = self_attention_layer()
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFeedForward(
            dim=hidden_size,
            hidden_dim=mlp_hidden_dim,
            bias=True,
        )
        self.adaLN_modulation = AdaLNProjector(hidden_size)

        # HSP perceptron for the attention branch (used as a refine step after standard attention)
        self.mnhsp_attn = MNHSPPerceptron(
            D_in=hidden_size + 1,
            D_state=D_state,
            gain=gain,
            l1_bound=0.5,
            linf_bound=0.5,
        )

    def forward(self, latents, c, **kwargs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )

        # Standard attention with HSP refinement
        _attn = self.attn(
            modulate(self.norm1(latents), shift_msa, scale_msa), **kwargs
        )
        
        # Multi-norm refine step
        q_out_attn = torch.cat([latents, torch.ones(latents.shape[0], latents.shape[1], 1, device=latents.device)], dim=-1)
        refined = _attn + gate_msa.unsqueeze(1) * (q_out_attn @ self.mnhsp_attn.W)

        # MLP branch
        mlp_output = self.mlp(modulate(self.norm2(latents), shift_mlp, scale_mlp))
        latents = latents + gate_mlp.unsqueeze(1) * mlp_output
        latents = latents + refined

        return latents


class EfficientSelfAttentionLayer(nn.Module):
    """Multi-head self-attention with QK-norm and rotary position encoding (MN-HSP).

    Uses the multi-norm perceptron block for post-attention refinement.
    """

    def __init__(
        self,
        hidden_size,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        pos_embedder=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=proj_bias)

        self.pos_embedder = pos_embedder

    def forward(self, x, **kwargs):
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = rearrange(qkv, "b n t h c -> t b h n c")
        q, k, v = qkv.unbind(0)

        pos = kwargs.get("pos")
        if self.pos_embedder and pos is not None:
            q, k = self.pos_embedder(q, k, pos)

        attn_output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = attn_output.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        # Apply multi-norm refinement to attention output
        q_out = torch.cat([x, torch.ones(B, N, 1, device=x.device)], dim=-1)
        mnhsp_block = MNHSPPerceptron(D_in=C + 1, D_state=C, gain=0.5)
        x = x + mnhsp_block.gain * (q_out @ mnhsp_block.W)

        return x


class HSPBlock(nn.Module):
    """Pre-norm HSP block without adaLN-Zero conditioning."""

    def __init__(self, hidden_size, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn_proj = nn.Linear(hidden_size, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFeedForward(dim=hidden_size, hidden_dim=mlp_hidden_dim)

    def forward(self, latents, **kwargs):
        _attn = self.attn_proj(torch.matmul(self.norm1(latents), self.norm1.weight.T))
        latents = latents + _attn
        latents = latents + self.mlp(self.norm2(latents))
        return latents
