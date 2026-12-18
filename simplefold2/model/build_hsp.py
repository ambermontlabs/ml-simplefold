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
"""

import functools
from pathlib import Path

import yaml

# All HSP block classes for build_hsp factory (imported late to avoid circular deps)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _get_allowed_targets():
    """Lazily resolve all targets to avoid circular imports with flow_transformer."""
    from simplefold2.model.hsp_blocks import (
        DiTHSPBlock,
        HSPBlock,
        MNHSPDiTBlock,
        MNHSPBlock,
    )
    from simplefold2.model.hsp_layers import (
        AdaLNProjector,
        LinearProjector,
        MNHSPPerceptron,
        RMSNorm,
        SwiGLUFeedForward,
    )
    from simplefold2.model.hsp_trunks import HomogenHSPTrunk
    from simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
    from simplefold2.model.layers import EfficientSelfAttentionLayer
    from simplefold2.model.pos_embed import FourierEncoding, NDimRoPE
    from simplefold2.model.output_module import AdaLNOutputModule
    
    return {
        f"{cls.__module__}.{cls.__qualname__}": cls
        for cls in (
            BioMoleculeFlowTransformer,
            HomogenHSPTrunk,
            DiTHSPBlock,
            MNHSPDiTBlock,
            HSPBlock,
            MNHSPBlock,
            EfficientSelfAttentionLayer,
            NDimRoPE,
            FourierEncoding,
            AdaLNOutputModule,
            LinearProjector,
            SwiGLUFeedForward,
            RMSNorm,
            AdaLNProjector,
            MNHSPPerceptron,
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
    """Build an MN-HSP-1 BioMoleculeFlowTransformer from a config dict."""
    return instantiate(config["architecture"])
