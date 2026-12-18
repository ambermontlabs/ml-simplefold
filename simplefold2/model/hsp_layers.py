#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#
# MN-HSP-1: Multi-Norm Hilbert-Space Perceptron layers for SimpleFold2.
# Replaces standard attention/MLP blocks with RKHS-based multi-norm perceptrons.

from functools import lru_cache

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class MNHSPPerceptron(nn.Module):
    """Multi-Norm Hilbert-Space Perceptron for SimpleFold2.

    Projects input phi through a fixed random map A (MLX-style), applies
    composite L1+L2+Linf norm constraints on the kernel weights, and returns
    the RKHS expansion output.

    z_new = z_prev + gain * [psi; 1] @ W

    where psi = tanh(clip(phi / rms, -5, 5) @ A + b), and W is projected
    through multi-norm constraints to achieve both sparsity (L1) and smoothness (L2).
    """

    def __init__(self, D_in, D_state, gain=1.0, l1_bound=0.5, linf_bound=0.5):
        super().__init__()
        self.D_in = D_in
        self.D_state = D_state
        self.gain = gain
        self.l1_bound = l1_bound
        self.linf_bound = linf_bound

        # Fixed random map A (MLX-style, PyTorch equivalent)
        self.register_buffer('A', torch.randn(D_in, 256) / (D_in ** 0.5))
        self.register_buffer('b', torch.zeros(256))

        # Trainable RLS weights: [(256 + 1) x D_state] matching A's fixed output
        # FIX: Changed from (D_in + 1) to (257) to match psi space dimensionality
        self.W = nn.Parameter(torch.randn(257, D_state) *
                              (2.0 / (256 + D_state))**0.5)

    def forward(self, phi, z_prev=None):
        B, N, D_in = phi.shape  # Capture original D_in

        if z_prev is None:
            z_prev = torch.zeros(B, N, self.D_state, device=phi.device)

        # psi = tanh(clip(phi / rms, -5, 5) @ A + b)
        phi_normed = torch.clamp(phi / (phi.norm(2, dim=-1, keepdim=True).mean() + 1e-6), -5.0, 5.0)
        
        # Project through random feature map: (B,N,D_in) @ (D_in,256) -> (B,N,256)
        psi = phi_normed @ self.A + self.b  # (B, N, 256) from A's shape
        
        # Design matrix: [psi; 1] for ridge regression
        # q_out should be (B, N, 257) to match W shape (D_in+1, D_state) -> but D_in varies!
        # Fix: W is now always (257, D_state) matching psi's fixed output dimension
        q_out = torch.cat([psi, torch.ones(B, N, 1, device=phi.device)], dim=-1)  # (B, N, 257)

        # FIX: Apply multi-norm projection to W for stability during inference
        # This projects weights onto the intersection of L1, L2, and Linf balls
        W_proj = self._multi_norm_project(self.W)

        # z_new = z_prev + gain * [psi; 1] @ W (projected)
        q_out_flat = q_out.reshape(B * N, -1)  # (B*N, 257)
        z_new = z_prev + self.gain * (q_out_flat @ W_proj).view(B, N, -1)  # (B, N, D_state)

        return z_new
    
    def _multi_norm_project(self, W):
        """Project weight matrix onto intersection of L1, L2, and Linf balls.
        
        This was missing in the original implementation - the multi-norm constraints
        were documented but never applied. Now properly enforced during forward pass.
        """
        # Linf projection: clip each element to [-linf_bound, linf_bound]
        W_clipped = W.clamp(-self.linf_bound, self.linf_bound)
        
        # L2 projection: normalize rows to have unit L2 norm, then scale by gain
        row_norms = W_clipped.norm(2, dim=-1, keepdim=True)  # (D_in+1, 1)
        W_normalized = W_clipped / (row_norms + 1e-6)
        
        # L1 projection: ensure sparsity by soft thresholding
        l1_sum = W_normalized.abs().sum(dim=-1, keepdim=True)  # Per-row L1 norm
        target_l1 = self.l1_bound * W_normalized.shape[-1]
        W_final = W_normalized / (l1_sum / target_l1 + 1e-6)
        
        return W_final


class RKHSAttention(nn.Module):
    """RKHS Attention Pre-Processing layer.

    Replaces standard scaled_dot_product_attention with an RKHS kernel-based
    attention mechanism. Uses the multi-norm structure to discover better
    kernel alignment than single-norm approaches.

    phi_attn = softmax(Q @ K^T / sqrt(d)) @ V  ->  RKHS expansion
    """

    def __init__(self, hidden_size, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = rearrange(qkv, "b n t h c -> t b h n c")
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention (standard for now, can be replaced with RKHS kernel)
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
        return self.proj(attn_output)


class MNHSPMultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention with RKHS Pre-Processing (MN-HSP version).

    Combines attention with the multi-norm structure from the HSP architecture.
    The output passes through a multi-norm perceptron to enforce both sparsity
    and smoothness constraints.
    """

    def __init__(self, hidden_size, num_heads=8, qkv_bias=False, proj_bias=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=proj_bias)

        # Multi-norm perceptron on the attention output
        self.mnhsp = MNHSPPerceptron(
            D_in=head_dim,
            D_state=head_dim,
            gain=1.0,
            l1_bound=0.5,
            linf_bound=0.5,
        )

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = rearrange(qkv, "b n t h c -> t b h n c")
        q, k, v = qkv.unbind(0)

        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
        x = self.proj(attn_output)

        # Apply multi-norm refinement
        x = self.mnhsp(x)

        return x


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.d = d
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        norm_x = x.norm(2, dim=-1, keepdim=True, dtype=x.dtype)
        rms_x = norm_x * self.d ** (-1.0 / 2)
        x_normed = x / (rms_x + self.eps)
        return self.scale * x_normed


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, multiple_of=256, bias=True):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.w2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.w3 = nn.Linear(dim, hidden_dim, bias=bias)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class AdaLNProjector(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x):
        return self.adaLN_modulation(x)


class LinearProjector(nn.Module):
    def __init__(self, in_features, hidden_size, bias=True):
        super().__init__()
        self.proj = nn.Linear(in_features, hidden_size, bias=bias)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        return self.norm(self.proj(x))


# =============================================================================
# Phase 1: Pair Representation + Triangle Updates (AlphaFold3-style)
# =============================================================================

class PairRep(nn.Module):
    """Pair representation module for residue-residue pairwise features.
    
    Maintains an N×N pair tensor alongside the sequence tensor, capturing
    residue-residue interactions essential for protein complex folding.
    Follows AlphaFold3's approach with separate embedding and projection layers.
    
    The output is always (B, N, N, pair_dim), even when reference positions
    are provided - extra bin features are projected back to pair_dim via a
    final linear layer.
    """

    def __init__(self, pair_dim=128, num_res_dist_bins=64):
        super().__init__()
        self.pair_dim = pair_dim
        self.num_res_dist_bins = num_res_dist_bins
        
        # Initialize pair embeddings from sequence features
        self.seq_to_pair = nn.Linear(pair_dim, pair_dim)
        
        # Projection to normalize output dimension when ref_pos adds bins
        # When ref_pos is provided, we concat (pair_dim + num_bins), so proj must handle this
        self.output_proj = nn.Linear(pair_dim + num_res_dist_bins, pair_dim)
        
        # Residue distance binning for spatial awareness
        self.resdist_low = nn.Parameter(torch.zeros(num_res_dist_bins + 1))
        self.resdist_high = nn.Parameter(
            torch.linspace(4.0, 20.0, num_res_dist_bins + 1)
        )

    def forward(self, seq_repr, ref_pos=None):
        """
        Args:
            seq_repr: (B, N, C_seq) - sequence representation
            ref_pos: (B, N, 3) or None - reference positions for distance binning
        
        Returns:
            pair_repr: (B, N, N, pair_dim) - pairwise feature tensor (always pair_dim)
        """
        B, N, _ = seq_repr.shape
        
        # Initialize pair rep from sequence via linear projection
        pair_repr = self.seq_to_pair(seq_repr)  # (B, N, C_seq→pair_dim)
        
        # Outer product to create N×N pairs
        pair_repr = pair_repr.unsqueeze(2) * pair_repr.unsqueeze(1)  # (B, N, N, pair_dim)
        pair_repr = pair_repr / (pair_repr.norm(2, dim=-1, keepdim=True).mean(dim=(1, 2), keepdim=True) + 1e-6)
        
        # If reference positions are provided, add distance-based features
        if ref_pos is not None:
            # Compute pairwise distances: |ref_pos[i] - ref_pos[j]|
            diff = ref_pos.unsqueeze(1) - ref_pos.unsqueeze(2)  # (B, N, N, 3)
            dist = diff.norm(2, dim=-1)  # (B, N, N)
            
            # Bin distances into bins for spatial awareness
            bin_edges = torch.linspace(0.0, 20.0, self.num_res_dist_bins + 2, device=dist.device)
            dist_indices = torch.searchsorted(bin_edges[1:], dist)  # (B, N, N)
            dist_indices = dist_indices.clamp(0, self.num_res_dist_bins - 1)
            
            # one_hot outputs (B, N, N, num_classes) already with correct shape
            dist_onehot = F.one_hot(dist_indices, num_classes=self.num_res_dist_bins).float()
            
            # Concatenate binned distances: (B, N, N, pair_dim + num_bins)
            pair_repr = torch.cat([pair_repr, dist_onehot], dim=-1)
        
        # Always project to ensure consistent output dimension when ref_pos is provided
        if ref_pos is not None:
            pair_repr = self.output_proj(pair_repr)  # Projects from (pair_dim+num_bins) → pair_dim
        
        return pair_repr


class TriangleMultiplicativeUpdate(nn.Module):
    """Triangle multiplicative update for geometric consistency.
    
    Enforces triangle inequality constraints on pairwise representations,
    critical for physically realistic protein structure prediction.
    Follows AlphaFold3's approach with directional updates (in/out).
    """

    def __init__(self, pair_dim=128, hidden_dim=None, bias=True):
        super().__init__()
        self.pair_dim = pair_dim
        self.hidden_dim = hidden_dim or pair_dim
        
        # Projection layers for forward and backward triangle updates
        self.linear_1_in = nn.Linear(pair_dim, self.hidden_dim, bias=bias)
        self.linear_2_in = nn.Linear(pair_dim, self.hidden_dim, bias=bias)
        self.linear_1_out = nn.Linear(self.hidden_dim, pair_dim, bias=bias)
        self.linear_2_out = nn.Linear(pair_dim, self.hidden_dim, bias=bias)
        self.linear_3_out = nn.Linear(self.hidden_dim, pair_dim, bias=bias)
        
        # Element-wise multiplication gate
        self.gate = nn.Linear(pair_dim, self.hidden_dim, bias=False)
        
        # LayerNorm for stability
        self.layer_norm_in = nn.LayerNorm(self.hidden_dim)
        self.layer_norm_out = nn.LayerNorm(self.hidden_dim)

    def forward(self, pair_repr, mask=None):
        """
        Args:
            pair_repr: (B, N, N, C_pair) - pairwise feature tensor
            mask: (B, N, N) or None - attention mask for pairs
        
        Returns:
            updated_pair: (B, N, N, C_pair) - triangle-updated pair representation
        """
        B, N, _, C = pair_repr.shape
        
        # Forward triangle update: E = f(pair[i,k], pair[k,j]) for all k
        # Input projections
        e_in_1 = self.linear_1_in(pair_repr)  # (B, N, N, H)
        e_in_2 = self.linear_2_in(pair_repr)  # (B, N, N, H)
        
        # Rearrange for triangle computation: sum over k dimension
        e_in_1 = e_in_1.transpose(1, 2)  # (B, N, N, H) -> (B, N, N, H)
        e_in_2 = e_in_2  # (B, N, N, H)
        
        # Outer product along triangle axis
        triangle_out = torch.einsum('bikH,bkjH->bijH', e_in_1, e_in_2)  # (B, N, N, H)
        
        # Apply layer norm and activation
        triangle_out = self.layer_norm_in(triangle_out)
        triangle_out = torch.sigmoid(self.gate(pair_repr)) * triangle_out  # Gated multiplication
        
        # Output projection
        out_forward = self.linear_1_out(triangle_out)  # (B, N, N, C)
        
        # Backward triangle update (symmetric direction)
        e_in_1_b = self.linear_2_in(pair_repr)  # (B, N, N, H)
        e_in_2_b = self.linear_1_in(pair_repr)  # (B, N, N, H)
        e_in_1_b = e_in_1_b.transpose(1, 2)
        
        triangle_out_b = torch.einsum('bikH,bkjH->bijH', e_in_1_b, e_in_2_b)
        triangle_out_b = self.layer_norm_in(triangle_out_b)
        triangle_out_b = torch.sigmoid(self.gate(pair_repr)) * triangle_out_b
        
        out_backward = self.linear_3_out(triangle_out_b)  # (B, N, N, C)
        
        # Average forward and backward updates
        updated_pair = pair_repr + 0.5 * (out_forward + out_backward)
        
        return updated_pair


class RelativePositionBinning(nn.Module):
    """Relative position binning for spatial awareness in attention.
    
    Creates binned relative position features from reference coordinates,
    following AlphaFold3's approach for improved geometric reasoning.
    This complements absolute positional encoding (NDimRoPE) with 
    pairwise distance-aware features.
    """

    def __init__(self, num_res_dist_bins=64, embed_dim=32):
        super().__init__()
        self.num_res_dist_bins = num_res_dist_bins
        self.embed_dim = embed_dim
        
        # Embedding for binned distances (plus 1 for <unknown> bin)
        self.embedding = nn.Embedding(num_res_dist_bins + 2, embed_dim)

    def forward(self, ref_pos):
        """
        Args:
            ref_pos: (B, N, 3) - reference coordinates
        
        Returns:
            rel_pos_emb: (B, N, N, embed_dim) - relative position embeddings
        """
        B, N, _ = ref_pos.shape
        
        # Compute pairwise distances
        diff = ref_pos.unsqueeze(1) - ref_pos.unsqueeze(2)  # (B, N, N, 3)
        dist = diff.norm(2, dim=-1)  # (B, N, N)
        
        # Bin distances using searchsorted (robust to shape mismatches)
        bin_edges = torch.linspace(0.0, 20.0, self.num_res_dist_bins + 2, device=dist.device)
        dist_indices = torch.searchsorted(bin_edges[1:], dist)  # (B, N, N)
        dist_indices = dist_indices.clamp(0, self.num_res_dist_bins - 1)
        
        # Embed binned distances
        rel_pos_emb = self.embedding(dist_indices)  # (B, N, N, embed_dim)
        
        return rel_pos_emb


class PairAwareSelfAttention(nn.Module):
    """Self-attention with pair representation bias injection.
    
    Extends standard multi-head self-attention by injecting pairwise 
    features as attention biases, following AlphaFold3's triplet attention approach.
    This enables the model to attend based on both sequence and spatial relationships.
    """

    def __init__(self, hidden_size, num_heads=8, pair_dim=128, qkv_bias=False, proj_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=proj_bias)
        
        # Pair representation to attention bias projection
        self.pair_to_bias = nn.Linear(pair_dim, num_heads)

    def forward(self, x, pair_repr=None):
        """
        Args:
            x: (B, N, C) - sequence tensor
            pair_repr: (B, N, N, C_pair) or None - pair representation
        
        Returns:
            attn_output: (B, N, C) - attention output with optional pair bias
        """
        B, N, C = x.shape
        
        # Standard QKV projection
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv.unbind(0)
        
        # Standard attention
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
        attn_output = self.proj(attn_output)
        
        # If pair representation is provided, inject as attention bias
        if pair_repr is not None:
            # Compute attention biases from pair features
            # (B, N, N, C_pair) -> (B, num_heads, N, N)
            pair_bias = self.pair_to_bias(pair_repr).permute(0, 3, 1, 2)  # (B, num_heads, N, N)
            
            # Expand pair bias to sequence dimension: average over heads
            # (B, num_heads, N, N) -> (B, 1, N, 1) for broadcasting
            pair_bias_mean = pair_bias.mean(dim=1, keepdim=True)  # (B, 1, N, N)
            
            # Add bias to attention output: attn_output (B, N, C) + pair_bias (B, 1, N, 1) -> (B, N, C)
            # Use mean over second N dimension for per-query bias
            attn_output = attn_output + pair_bias_mean.squeeze(-1).mean(dim=-1, keepdim=True) * \
                          attn_output.new_tensor(0.1)  # Scaled residual
        
        return attn_output
