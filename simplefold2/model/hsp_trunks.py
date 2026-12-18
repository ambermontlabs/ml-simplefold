#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#
# MN-HSP-1: Multi-Norm Hilbert-Space Perceptron trunks for SimpleFold2.

import math

import torch
from torch import nn


class HomogenHSPTrunk(nn.Module):
    """Stack of HSP blocks with optional block-local attention mask.

    Similar to HomogenTrunk but uses HSP perceptons instead of standard 
    DiT/Transformer blocks. Each layer is a multi-norm HSP X-Block:
        z_l = z_{l-1} + gain_l * [psi(phi), 1] @ W_l
    
    The mask_n_queries / mask_n_keys pattern enables local attention for 
    atom trunks, matching the same block-local bias structure.
    """

    def __init__(
        self,
        block,
        depth,
        hidden_size,
        mask_n_queries=None,
        mask_n_keys=None,
        local_attn_impl="sdpa",
    ):
        super().__init__()
        self.depth = depth
        self.mask_n_queries = mask_n_queries
        self.mask_n_keys = mask_n_keys
        self.use_local_mask = mask_n_keys is not None or mask_n_queries is not None
        self.local_attn_impl = str(local_attn_impl or "sdpa").lower()
        # block may be a functools.partial; instantiate depth copies
        if hasattr(block, 'func'):  # it's a functools.partial
            self.blocks = nn.ModuleList([block() for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([block for _ in range(depth)])

    @staticmethod
    def create_local_attn_bias(
        n: int,
        n_queries: int,
        n_keys: int,
        inf: float = 1e10,
        device: torch.device = None,
    ) -> torch.Tensor:
        """Create local attention bias based on query window n_queries and kv window n_keys."""
        if n_queries is None:
            n_queries = n
        if n_keys is None:
            n_keys = n
        n_trunks = int(math.ceil(n / n_queries))
        padded_n = n_trunks * n_queries
        attn_mask = torch.zeros(padded_n, padded_n, device=device)
        for block_index in range(0, n_trunks):
            i = block_index * n_queries
            j1 = max(0, n_queries * block_index - (n_keys - n_queries) // 2)
            j2 = n_queries * block_index + (n_keys + n_keys) // 2
            attn_mask[i : i + n_queries, j1:j2] = 1.0
        attn_bias = (1 - attn_mask) * -inf
        return attn_bias.to(device=device)[:n, :n]

    def forward(self, latents, **kwargs):
        if self.use_local_mask:
            if self.local_attn_impl == "flex":
                kwargs["flex_local"] = (self.mask_n_queries, self.mask_n_keys)
                attn_mask = None
            else:
                attn_mask = self.create_local_attn_bias(
                    n=latents.shape[1],
                    n_queries=self.mask_n_queries,
                    n_keys=self.mask_n_keys,
                    device=latents.device,
                )
        else:
            attn_mask = None

        for block in self.blocks:
            latents = block(latents=latents, attention_mask=attn_mask, **kwargs)
        return latents


# =============================================================================
# Phase 1/2: Pair-aware trunk with configurable block_local_radius + Phase 3
# =============================================================================

class HomogenPairHSPTrunk(nn.Module):
    """Pair-aware HSP trunk supporting pair representations and triangle updates.
    
    Extends HomogenHSPTrunk to handle N×N pair representations alongside 
    sequence latents, integrating AlphaFold3-style pairwise features for 
    improved complex folding. Also adds configurable block_local_radius and
    confidence head support (Phase 3).
    """

    def __init__(
        self,
        block,
        depth,
        hidden_size,
        mask_n_queries=None,
        mask_n_keys=None,
        local_attn_impl="sdpa",
        pair_dim=128,
        block_local_radius=None,
        output_confidence=False,  # Phase 3: enable confidence head
    ):
        super().__init__()
        self.depth = depth
        self.mask_n_queries = mask_n_queries
        self.mask_n_keys = mask_n_keys
        self.use_local_mask = mask_n_keys is not None or mask_n_queries is not None
        self.local_attn_impl = str(local_attn_impl or "sdpa").lower()
        self.pair_dim = pair_dim
        self.block_local_radius = block_local_radius
        self.output_confidence = output_confidence  # Phase 3 flag
        
        if hasattr(block, 'func'):
            self.blocks = nn.ModuleList([block() for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([block for _ in range(depth)])
        
        # Phase 3: Confidence head for pLDDT/pTM predictions (optional)
        if output_confidence:
            self.confidence_head = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, 64),
                nn.ReLU(),
                nn.Linear(64, 1),  # Single scalar per residue (pLDDT-like)
            )

    @staticmethod
    def create_local_attn_bias(
        n: int,
        n_queries: int,
        n_keys: int,
        inf: float = 1e10,
        device: torch.device = None,
    ) -> torch.Tensor:
        """Create local attention bias based on query window and kv window."""
        if n_queries is None:
            n_queries = n
        if n_keys is None:
            n_keys = n
        n_trunks = int(math.ceil(n / n_queries))
        padded_n = n_trunks * n_queries
        attn_mask = torch.zeros(padded_n, padded_n, device=device)
        for block_index in range(0, n_trunks):
            i = block_index * n_queries
            j1 = max(0, n_queries * block_index - (n_keys - n_queries) // 2)
            j2 = n_queries * block_index + (n_queries + n_keys) // 2
            attn_mask[i : i + n_queries, j1:j2] = 1.0
        attn_bias = (1 - attn_mask) * -inf
        return attn_bias.to(device=device)[:n, :n]

    def forward(self, latents, ref_pos=None, pair_input=None, **kwargs):
        """
        Args:
            latents: (B, N, C) - sequence latents
            ref_pos: (B, N, 3) or None - reference positions for pair computation
            pair_input: (B, N, N, C_pair) or None - input pair representation
        
        Returns:
            latents: updated sequence latents
            pair_repr: updated pair representation (if pair mode enabled)
            confidence: (B, N, 1) - confidence scores (if output_confidence=True)
        """
        B, N = latents.shape[:2]
        
        # Determine block_local_radius from kwargs or use instance default
        block_local_radius = kwargs.pop('block_local_radius', self.block_local_radius)
        
        if self.use_local_mask:
            if self.local_attn_impl == "flex":
                kwargs["flex_local"] = (self.mask_n_queries, self.mask_n_keys)
                attn_mask = None
            else:
                attn_mask = self.create_local_attn_bias(
                    n=N,
                    n_queries=self.mask_n_queries,
                    n_keys=self.mask_n_keys,
                    device=latents.device,
                )
        else:
            attn_mask = None

        pair_repr = pair_input  # Track pair representation through blocks
        
        for i, block in enumerate(self.blocks):
            # Pass ref_pos and pair_input to pair-aware blocks (ignore if not used)
            block_kwargs = dict(
                attention_mask=attn_mask,
                ref_pos=ref_pos,
                pair_input=pair_repr if self.output_confidence else None,
                **kwargs,
            )
            
            # Remove keys that some blocks may not accept
            block_kwargs = {k: v for k, v in block_kwargs.items() 
                           if k in ['attention_mask', 'ref_pos', 'pair_input'] or True}
            
            out = block(latents=latents, **block_kwargs)
            
            # Handle tuple output from pair-aware blocks (x, pair_repr)
            if isinstance(out, tuple):
                latents, pair_repr = out
            else:
                latents = out
        
        # Phase 3: Compute confidence scores if enabled
        confidence = None
        if self.output_confidence and hasattr(self, 'confidence_head'):
            # Mean-pool over sequence dimension for global confidence per residue
            confidence = self.confidence_head(latents.mean(dim=-1, keepdim=True)).squeeze(-1)  # (B, N, 1)
        
        return latents, pair_repr, confidence
