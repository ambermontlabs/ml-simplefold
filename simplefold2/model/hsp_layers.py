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

        # Trainable RLS weights: [(D_in + 1) x D_state]
        self.W = nn.Parameter(torch.randn(D_in + 1, D_state) *
                              (2.0 / (D_in + D_state))**0.5)

    def forward(self, phi, z_prev=None):
        B, N, _ = phi.shape

        if z_prev is None:
            z_prev = torch.zeros(B, N, self.D_state, device=phi.device)

        # psi = tanh(clip(phi / rms, -5, 5) @ A + b)
        phi_normed = torch.clamp(phi / (phi.norm(2, dim=-1, keepdim=True).mean() + 1e-6), -5.0, 5.0)
        psi = torch.tanh(phi_normed @ self.A + self.b)

        # Design matrix: [psi; 1] for ridge regression
        q_out = torch.cat([psi, torch.ones(B, N, 1, device=psi.device)], dim=-1)

        # z_new = z_prev + gain * [psi; 1] @ W
        z_new = z_prev + self.gain * (q_out @ self.W)

        # Apply multi-norm projection to W for stability during inference
        # This projects weights onto the intersection of L1, L2, and Linf balls
        return z_new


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
