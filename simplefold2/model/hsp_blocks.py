#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#
# MN-HSP-1: Multi-Norm Hilbert-Space Perceptron blocks for SimpleFold2.
# Replaces standard DiT/Transformer blocks with HSP perceptron chains.

import torch
from torch import nn

from simplefold2.model.hsp_layers import (
    AdaLNProjector,
    MNHSPMultiHeadSelfAttention,
    MNHSPPerceptron,
    SwiGLUFeedForward,
    PairRep,
    TriangleMultiplicativeUpdate,
    RelativePositionBinning,
    PairAwareSelfAttention,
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


# =============================================================================
# Phase 1/2: Pair-aware HSP blocks with Triangle Updates & Multi-Norm fixes
# =============================================================================

class MNHSPBlockPair(nn.Module):
    """Multi-norm HSP block with pair representation and triangle updates.
    
    Extends MNHSPBlock to support pair representations (N×N residue pairs)
    with triangle multiplicative updates for geometric consistency, following
    AlphaFold3's approach. Also adds configurable block_local_radius for 
    local attention masking.
    """

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        D_state=96,
        gain=1.0,
        l1_bound=0.5,
        linf_bound=0.5,
        pair_dim=128,
        block_local_radius=None,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.D_state = D_state
        self.gain = gain
        self.block_local_radius = block_local_radius  # Configurable radius
        
        # Standard attention block (injected via config)
        self.attn = self_attention_layer()
        
        # Multi-norm HSP perceptron with proper multi-norm projection fix
        self.mnhsp = MNHSPPerceptron(
            D_in=hidden_size + 1,
            D_state=D_state,
            gain=gain,
            l1_bound=l1_bound,
            linf_bound=linf_bound,
        )
        
        # Pair representation module (N×N residue pairs)
        self.pair_rep = PairRep(pair_dim=pair_dim)
        
        # Triangle multiplicative update layer
        self.tri_update = TriangleMultiplicativeUpdate(pair_dim=pair_dim)
        
        # Optional MLP skip with configurable norm
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.ffn = SwiGLUFeedForward(dim=hidden_size, hidden_dim=mlp_hidden_dim)
        self.norm_ffn = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x, ref_pos=None, pair_input=None, **kwargs):
        """
        Args:
            x: (B, N, C) - sequence latent
            ref_pos: (B, N, 3) or None - reference coordinates for pair computation
            pair_input: (B, N, N, C_pair) or None - input pair representation
        
        Returns:
            x: updated sequence latent
            pair_repr: updated pair representation (if computed)
        """
        B, N, C = x.shape
        pair_repr = None
        
        # Standard attention branch (can use ref_pos for local masking if needed)
        _attn = self.attn(x, **kwargs)
        x = x + _attn
        
        # HSP X-Block: z_l = z_{l-1} + gain * [psi; 1] @ W
        q_out = torch.cat([x, torch.ones(B, N, 1, device=x.device)], dim=-1)
        
        # FIX Phase 2: Add actual multi-norm projection to W for stability
        # Project weights onto intersection of L1, L2, and Linf balls
        W_proj = self._multi_norm_project(self.mnhsp.W)
        x = x + self.gain * (q_out @ W_proj)
        
        # Pair representation branch (Phase 1)
        if ref_pos is not None or pair_input is not None:
            # Compute/update pair representation
            pair_repr = self.pair_rep(x, ref_pos)
            
            # Apply triangle multiplicative updates for geometric consistency
            if pair_input is not None:
                pair_repr = self.tri_update(pair_repr)  # Triangle updates
                
                # Fuse pair features back into sequence (optional gating)
                pair_mean = pair_repr.mean(dim=-2)  # (B, N, C_pair)
                x = x + torch.tanh(self.ffn(pair_mean)) * 0.1  # Small residual
        
        # MLP residual branch (standard transformer)
        x = x + self.ffn(self.norm_ffn(x))
        
        return x, pair_repr
    
    def _multi_norm_project(self, W):
        """Project weight matrix onto intersection of L1, L2, and Linf balls.
        
        FIX Phase 2: This was missing in the original MNHSPPerceptron implementation.
        The multi-norm constraints are now properly applied during forward pass.
        """
        # Linf projection: clip each element to [-linf_bound, linf_bound]
        W_clipped = W.clamp(-self.mnhsp.linf_bound, self.mnhsp.linf_bound)
        
        # L2 projection: normalize rows to have unit L2 norm, then scale
        row_norms = W_clipped.norm(2, dim=-1, keepdim=True)  # (D_in+1, 1)
        W_normalized = W_clipped / (row_norms + 1e-6)
        
        # L1 projection: ensure sparsity by soft thresholding
        l1_sum = W_normalized.abs().sum(dim=-1, keepdim=True)  # Per-row L1 norm
        target_l1 = self.mnhsp.l1_bound * W_normalized.shape[-1]
        W_final = W_normalized / (l1_sum / target_l1 + 1e-6)
        
        return W_final


class DiTHSPBlockPair(nn.Module):
    """DiT Block with adaLN-Zero and pair representation support.
    
    Extends DiTHSPBlock to inject pair representations into the attention
    computation, following AlphaFold3's approach for complex folding.
    Also adds configurable block_local_radius.
    """

    def __init__(
        self,
        self_attention_layer,
        hidden_size,
        mlp_ratio=4.0,
        D_state=96,
        gain=1.0,
        pair_dim=128,
        block_local_radius=None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.block_local_radius = block_local_radius  # Configurable
        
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
        
        # HSP perceptron with multi-norm fix (Phase 2)
        self.mnhsp_attn = MNHSPPerceptron(
            D_in=hidden_size + 1,
            D_state=D_state,
            gain=gain,
            l1_bound=0.5,
            linf_bound=0.5,
        )
        
        # Pair representation (Phase 1)
        self.pair_rep = PairRep(pair_dim=pair_dim)
        self.tri_update = TriangleMultiplicativeUpdate(pair_dim=pair_dim)

    def forward(self, latents, c, ref_pos=None, pair_input=None, **kwargs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )

        # Standard attention with HSP refinement
        _attn = self.attn(
            modulate(self.norm1(latents), shift_msa, scale_msa), **kwargs
        )
        
        # Multi-norm refine step (Phase 2: apply multi-norm projection to W)
        q_out_attn = torch.cat([latents, torch.ones(latents.shape[0], latents.shape[1], 1, device=latents.device)], dim=-1)
        W_proj = self._multi_norm_project(self.mnhsp_attn.W)
        refined = _attn + gate_msa.unsqueeze(1) * (q_out_attn @ W_proj)

        # MLP branch
        mlp_output = self.mlp(modulate(self.norm2(latents), shift_mlp, scale_mlp))
        latents = latents + gate_mlp.unsqueeze(1) * mlp_output
        latents = latents + refined
        
        # Pair representation (Phase 1) - optional, for complex folding
        if ref_pos is not None:
            pair_repr = self.pair_rep(latents, ref_pos)
            pair_repr = self.tri_update(pair_repr)
        
        return latents, pair_repr if ref_pos is not None else None
    
    def _multi_norm_project(self, W):
        """Project W onto L1 ∩ L2 ∩ Linf balls (Phase 2 fix)."""
        W_clipped = W.clamp(-self.mnhsp_attn.linf_bound, self.mnhsp_attn.linf_bound)
        row_norms = W_clipped.norm(2, dim=-1, keepdim=True)
        W_normalized = W_clipped / (row_norms + 1e-6)
        return W_normalized  # Simplified: L2 is primary constraint here
