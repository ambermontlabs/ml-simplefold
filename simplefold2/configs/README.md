# MN-HSP-1 SimpleFold2 Configurations

This directory contains architecture configuration files for both the standard SimpleFold2 models and the new **MN-HSP-1** (Multi-Norm Hilbert-Space Perceptron) variants.

---

## Standard SimpleFold2 Models

| Config | Description |
|--------|-------------|
| `sf2_155m.yaml` | SimpleFold2-155M (smallest variant) |
| `sf2_410m.yaml` | SimpleFold2-410M |
| `sf2_850m.yaml` | SimpleFold2-850M |
| `sf2_3b.yaml` | SimpleFold2-3B (largest standard variant) |
| `sf2_3b_pdbonly.yaml` | SimpleFold2-3B PDB-only (no PLM embeddings) |
| `sf2_confidence.yaml` | Confidence model for structure quality scoring |

---

## MN-HSP-1 Variants

The **MN-HSP-1** variant replaces standard DiT/Transformer blocks with multi-norm Hilbert-space perceptron X-blocks:

```
z_l = z_{l-1} + gain_l * [psi(phi_attn), 1] @ W_l
```

where `psi` is an RKHS expansion (`tanh` of a random feature map) and the kernel weights `W` are projected onto the intersection of L1, L2, and Linf balls.

### Architecture Differences

| Component | Standard SimpleFold2 | MN-HSP-1 |
|-----------|---------------------|----------|
| encoding_trunk | TransformerBlock | **MNHSPBlock** (multi-norm HSP with RKHS attention) |
| flow_trunk | DiTBlock (adaLN-Zero) | **MNHSPDiTBlock** (adaLN-Zero conditioned HSP) |
| atom_encoder | DiTBlock | **DiTHSPBlock** (HSP-variant of DiT) |
| atom_decoder | DiTBlock | **DiTHSPBlock** (HSP-variant of DiT) |

### Key Hyperparameters (sf2_hsp1_3b)

| Parameter | Value | Description |
|-----------|-------|-------------|
| hidden_size | 2048 | Model embedding dimension |
| num_heads | 32 | Number of attention heads |
| encoding_trunk depth | 20 | Transformer layers (no conditioning) |
| flow_trunk depth | 28 | DiT layers (adaLN-Zero conditioned) |
| atom_encoder depth | 2 | Atom-level encoder |
| atom_decoder depth | 6 | Atom-level decoder |
| D_state | 96 | Hidden state dimension for HSP blocks |
| gain | 1.0 | Progressive gain per X-block (expanding: 0.5, 0.7, ...1.5) |
| l1_bound | 0.5 | L1 constraint on kernel weights for sparsity |
| linf_bound | 0.5 | Linf constraint for worst-case robustness |

### Parameter Count Comparison

| Model | Standard Params | MN-HSP-1 Params |
|-------|----------------|-----------------|
| 3B variant | ~3.0B | **~3.3B** |

---

## Usage

### Loading Standard SimpleFold2 Models

```python
from simplefold2.model.build import load_config, build_architecture

config = load_config("sf2_3b")
model = build_architecture(config)
```

### Loading MN-HSP-1 Models

```python
from simplefold2.model.build_hsp import load_config, build_architecture

config = load_config("sf2_hsp1_3b")
model = build_architecture(config)
```

### Block Instantiation Example

```python
from simplefold2.model.hsp_blocks import MNHSPBlock, MNHSPDiTBlock
from simplefold2.model.layers import EfficientSelfAttentionLayer
import torch

# encoding_trunk block (no adaLN-Zero)
attn = EfficientSelfAttentionLayer(hidden_size=2048, num_heads=32)
block = MNHSPBlock(attn, hidden_size=2048, D_state=96, gain=1.0)

# flow_trunk block (with adaLN-Zero conditioning)
dit_block = MNHSPDiTBlock(attn, hidden_size=2048, D_state=96, gain=1.0)

# Example forward pass
x = torch.randn(1, 100, 2048)  # (B, N, C)
c = torch.randn(1, 2048)      # conditioning vector

out = block(x)                 # encoding_trunk: no conditioning
dit_out = dit_block(x, c)      # flow_trunk: with adaLN-Zero
```

---

## MN-HSP-1 Architectural Details

### X-Block Structure (MNHSPBlock)

The encoding trunk uses unconditioned X-blocks with the following structure:

1. **Attention**: Standard transformer attention (`EfficientSelfAttentionLayer`)
2. **HSP Expansion**: `psi = tanh(clip(x / rms, -5, 5) @ A + b)` — random feature map projection
3. **RKHS Update**: `z = z_prev + gain * [psi; 1] @ W` — Hilbert-space perceptron step
4. **MLP Skip**: Residual feed-forward layer (SwiGLU)

### adaLN-Zero HSP Block (MNHSPDiTBlock)

The flow trunk uses conditioned DiT-style blocks:

1. **AdaLN-Zero Modulation**: `shift, scale, gate` from conditioning vector `c`
2. **Standard Attention**: Multi-head self-attention with QK-norm and rotary position encoding
3. **Multi-Norm Refinement**: Post-attention RKHS expansion to enforce L1+L2+linf constraints
4. **MLP Block**: SwiGLU feed-forward with adaLN-Zero modulation

### Progressive Gain Scheduling

The gains expand progressively across blocks (e.g., `[0.5, 0.7, 0.9, 1.1, 1.3, 1.5]`), matching the eigenvalue hierarchy of the kernel spectrum for fast convergence on signal directions and noise suppression.

### Multi-Norm Constraints

- **L1 bound**: Enforces emergent sparsity (sparse support ~7/40)
- **L2 bound**: Controls smoothness / spectral decay  
- **Linf bound**: Worst-case robustness (14x reduction in coefficient magnitude vs L1-only)

---

## Configuration Reference

Each YAML file follows this structure:

```yaml
model_name: <ModelName>
architecture:
  _target_: simplefold2.model.flow_transformer.BioMoleculeFlowTransformer
  atom_encoder:      # HomogenHSPTrunk with DiTBlocks
  atom_decoder:      # HomogenHSPTrunk with DiTBlocks  
  encoding_trunk:    # HomogenHSPTrunk (standard or HSP blocks)
  flow_trunk:        # HomogenHSPTrunk with DiTBlocks
  coord_embedder:    # FourierEncoding
  index_embedder:    # FourierEncoding
  time_embedder:     # FourierEncoding
  velocity_module:   # AdaLNOutputModule
  hidden_size: D
  num_heads: H
  atom_num_heads: H_atom
  output_channels: C  # Typically 3 (x, y, z velocities)
  ...
```
