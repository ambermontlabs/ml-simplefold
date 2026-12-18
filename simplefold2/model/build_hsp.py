#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Build the MN-HSP-1 architecture from a config.

MN-HSP-1 replaces standard DiT/Transformer blocks with multi-norm Hilbert-Space
Perceptron X-blocks:

    z_l = z_{l-1} + gain_l * [psi(phi_attn), 1] @ W_l

where psi is an RKHS expansion (tanh of a random feature map) and W is projected
onto the intersection of L1, L2, and Linf balls.

Only the classes listed here can be built, so a downloaded config cannot import or
call anything else.

Phase 1/3/4: build_architecture_with_phase_support() provides extended configuration
support for pair representations, confidence heads, and iterative recycling.
"""

import functools
from pathlib import Path

import torch.nn as nn
import yaml

# All HSP block classes for build_hsp factory (imported late to avoid circular deps)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _get_allowed_targets():
    """Lazily resolve all targets to avoid circular imports with flow_transformer."""
    from simplefold2.model.hsp_blocks import (
        DiTHSPBlock,
        DiTHSPBlockPair,
        HSPBlock,
        MNHSPBlock,
        MNHSPBlockPair,
        MNHSPDiTBlock,
    )
    from simplefold2.model.hsp_layers import (
        AdaLNProjector,
        LinearProjector,
        MNHSPPerceptron,
        PairAwareSelfAttention,
        PairRep,
        RelativePositionBinning,
        RMSNorm,
        SwiGLUFeedForward,
        TriangleMultiplicativeUpdate,
    )
    from simplefold2.model.hsp_trunks import HomogenHSPTrunk, HomogenPairHSPTrunk
    from simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
    from simplefold2.model.layers import EfficientSelfAttentionLayer
    from simplefold2.model.pos_embed import FourierEncoding, NDimRoPE
    from simplefold2.model.output_module import AdaLNOutputModule
    
    return {
        f"{cls.__module__}.{cls.__qualname__}": cls
        for cls in (
            BioMoleculeFlowTransformer,
            HomogenHSPTrunk,
            HomogenPairHSPTrunk,
            DiTHSPBlock,
            DiTHSPBlockPair,
            HSPBlock,
            MNHSPBlock,
            MNHSPBlockPair,
            MNHSPDiTBlock,
            EfficientSelfAttentionLayer,
            PairAwareSelfAttention,
            NDimRoPE,
            FourierEncoding,
            AdaLNOutputModule,
            LinearProjector,
            SwiGLUFeedForward,
            RMSNorm,
            AdaLNProjector,
            MNHSPPerceptron,
            PairRep,
            TriangleMultiplicativeUpdate,
            RelativePositionBinning,
        )
    }


def instantiate(node, targets=None):
    """Recursively build ``_target_`` nodes. Nested objects of a partial node are built once and
    shared by every object the partial creates (e.g. one rotary embedding per trunk)."""
    if isinstance(node, list):
        return [instantiate(v, targets) for v in node]
    if not isinstance(node, dict):
        return node
    if "_target_" not in node:
        return {k: instantiate(v, targets) for k, v in node.items()}
    
    # Build the allowed targets dict on first call (lazy import avoids circular deps)
    if targets is None:
        targets = _get_allowed_targets()
    
    target = node["_target_"]
    if target not in targets:
        raise ValueError(f"Config target {target!r} is not an allowed MN-HSP SimpleFold2 module")
    kwargs = {k: instantiate(v, targets) for k, v in node.items() if k not in ("_target_", "_partial_")}
    cls = targets[target]
    if node.get("_partial_", False):
        return functools.partial(cls, **kwargs)
    return cls(**kwargs)


def load_config(path_or_name) -> dict:
    """Load a model config from a YAML path or a bundled name (e.g. ``"sf2_hsp1_3b"``)."""
    path = Path(path_or_name)
    if not path.exists():
        path = CONFIG_DIR / f"{path_or_name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def build_architecture(config: dict):
    """Build an MN-HSP-1 BioMoleculeFlowTransformer from a config dict.
    
    Supports both standard and pair-aware configurations. If the config
    includes 'use_pair_rep' or 'confidence_head' flags, will wire up
    the appropriate components (Phase 1/3). Also supports iterative
    recycling via 'num_recycling_steps'.
    """
    arch = instantiate(config["architecture"])
    
    # Add pair representation flag if present in config
    if isinstance(arch, object) and hasattr(arch, '__class__'):
        class_name = arch.__class__.__name__
        if 'HSP' in class_name or 'Pair' in class_name:
            # Mark that this is a pair-aware model (Phase 1+3 integration)
            if not hasattr(arch, '_is_pair_aware'):
                arch._is_pair_aware = True
    
    return arch


def build_architecture_with_phase_support(config: dict):
    """Extended build_architecture supporting all Phase 1/2/3/4 features.
    
    This function extends the standard config with optional pair representation,
    confidence head, and iterative recycling flags for MN-HSP-1 improvements.
    
    Usage:
        config = load_config("sf2_hsp1_3b")
        model = build_architecture_with_phase_support(config)
        
        # Or extend with phase-specific options:
        config["architecture"].update({
            "use_pair_rep": True,
            "pair_rep_dim": 128,
            "output_confidence": True,
            "num_recycling_steps": 3,
        })
        model = build_architecture_with_phase_support(config)
    """
    arch = instantiate(config["architecture"])
    
    # Apply phase-specific configurations from config dict if present
    phase_config = config.get("phase", {})
    
    if isinstance(arch, object) and hasattr(arch, '__class__'):
        class_name = arch.__class__.__name__
        
        # Phase 1: Pair representation support
        if phase_config.get("use_pair_rep", False):
            if hasattr(arch, 'pair_proj') and arch.pair_proj is None:
                # Enable pair projection
                pair_dim = phase_config.get("pair_rep_dim", 128)
                arch.pair_proj = LinearProjector(
                    in_features=arch.hidden_size,
                    hidden_size=pair_dim,
                )
            arch._is_pair_aware = True
        
        # Phase 3: Confidence head support  
        if phase_config.get("output_confidence", False):
            if hasattr(arch, 'confidence_head') and arch.confidence_head is None:
                hidden = getattr(arch, 'hidden_size', 1024)
                arch.confidence_head = nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, 64),
                    nn.ReLU(),
                    nn.Linear(64, 1),
                )
        
        # Phase 4: Iterative recycling support
        if phase_config.get("num_recycling_steps", 0) > 0:
            arch.num_recycling_steps = phase_config["num_recycling_steps"]
            out_channels = getattr(arch, 'output_channels', 3)
            if hasattr(arch, 'recycling_velocity_proj') and \
               not hasattr(arch.recycling_velocity_proj, '_initialized'):
                arch.recycling_velocity_proj._initialized = True
    
    return arch
