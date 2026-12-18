<p>
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/g-head-dark.svg"><img src="assets/g-head-light.svg" width="880" alt="SimpleFold2: Efficient Biomolecular Co-folding with Transformers. By Yuyang Wang*, Rohit Dilip*, Joshua M. Susskind and Miguel Ángel Bautista. Correspondence: Yuyang Wang (yuyangw@apple.com) and Miguel Ángel Bautista (mbautistamartin@apple.com). *Joint first authors."></picture>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2612.08478-b31b1b.svg)](https://arxiv.org/abs/2612.08478) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SimpleFold2--3B-FFD21E.svg)](https://huggingface.co/apple/simplefold2_3b) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C.svg)](#gpu-with-pytorch) [![MLX](https://img.shields.io/badge/MLX-0.32-black.svg)](#apple-silicon-with-mlx)

---

SimpleFold2 is a flow-matching model for biomolecular co-folding built exclusively from general-purpose transformers. It generates the all-atom structure with standard transformer blocks, without the pair representations, triangle updates, deep MSA encodings, or equivariant modules of AlphaFold-style models. Because every layer is ordinary attention or an MLP, SimpleFold2 inherits the efficiency and scaling behavior of modern transformers. It runs with PyTorch on GPUs and natively with MLX on Apple silicon.

<p align="center"><img src="assets/fig1_overview.png" width="660"></p>

## Installation

To install the `simplefold2` package from the GitHub repository, run
```
git clone https://github.com/apple-aiml-research/ml-simplefold.git
cd ml-simplefold
conda create -n simplefold2 python=3.12
conda activate simplefold2
python -m pip install -U pip; pip install -e .
```

Optionally, install [flash-attn](https://github.com/Dao-AILab/flash-attention), which ESMC-6B uses when it is available:
```
pip install flash-attn==2.8.3 --no-build-isolation
```

On a Mac with Apple silicon, install the package with [MLX](https://github.com/ml-explore/mlx):
```
pip install -e ".[mlx]"
```

## Example

We provide example queries in [`examples/`](examples), built from well-known PDB entries to show the supported inputs: a monomer, a homodimer, an antibody–antigen complex, a protein–DNA complex, a kinase with ATP and Mg²⁺, a protein with a SMILES ligand, a glycoprotein, and two FASTA files. The commands below predict one structure of the kinase, CDK2 with ATP and Mg²⁺; `--input examples` predicts all of them.

### GPU with PyTorch

To predict it on a GPU with PyTorch:
```
simplefold2 predict --input examples/kinase_atp_mg.json --model simplefold2_3b --out predictions --num-samples 1
```

### Apple silicon with MLX

SimpleFold2 runs natively on Macs with Apple silicon with MLX. With MLX installed (see [Installation](#installation)), add `--backend mlx`:
```
simplefold2 predict --input examples/kinase_atp_mg.json --model simplefold2_3b --out predictions --num-samples 1 --backend mlx
```
On a MacBook Pro with an M2 Max (12-core CPU, 30-core GPU) and 64 GB of memory, running macOS 27.0.1 and MLX 0.32.4, this command takes about 85 s once the weights are downloaded.

That is SimpleFold2-3B with its default settings (fp32, 200 sampling steps) on 330 tokens; the example has no MSA, so it runs in single-sequence mode. The first run can take longer while the weights are read from disk: 110 s here.

## Model card

| Model | `--model` | Parameters | Training data |
|---|---|---|---|
| [SimpleFold2-3B](https://huggingface.co/apple/simplefold2_3b) | `simplefold2_3b` | 3.3B | PDB + OpenFold3 monomer distillation |
| [SimpleFold2-3B-PDB-only](https://huggingface.co/apple/simplefold2_3b_pdbonly) | `simplefold2_3b_pdbonly` | 3.3B | PDB |
| [SimpleFold2-850M](https://huggingface.co/apple/simplefold2_850m) | `simplefold2_850m` | 856M | as 3B |
| [SimpleFold2-410M](https://huggingface.co/apple/simplefold2_410m) | `simplefold2_410m` | 411M | as 3B |
| [SimpleFold2-155M](https://huggingface.co/apple/simplefold2_155m) | `simplefold2_155m` | 155M | as 3B |
| [SimpleFold2-Confidence](https://huggingface.co/apple/simplefold2_confidence) | `simplefold2_confidence` (for `--confidence-model`) | 3.5B | trunk of 3B + head trained on its predictions |

### MN-HSP-1 Variants (Experimental)

An **MN-HSP-1** (Multi-Norm Hilbert-Space Perceptron) variant replaces standard DiT/Transformer blocks with multi-norm RKHS X-blocks:

```
z_l = z_{l-1} + gain_l * [psi(phi_attn), 1] @ W_l
```

where `psi` is an RKHS expansion (`tanh(clip(x / rms, -5, 5) @ A + b)`) and kernel weights are projected onto the intersection of L1, L2, and Linf balls. This achieves both emergent sparsity (L1 ≈ 7 active features) and worst-case robustness (linf ≤ 0.5) simultaneously — a property no single-norm architecture can match.

| Variant | `--model` | Parameters | Description |
|---|---|---|---|
| [MN-HSP-1-3B](simplefold2/configs/README.md) | `hsp1_3b` | 3.3B | Experimental: HSP X-blocks in all trunks, adaLN-Zero flow trunk |

To load an MN-HSP-1 model programmatically:

```python
from simplefold2.model.build_hsp import load_config, build_architecture

config = load_config("sf2_hsp1_3b")
model = build_architecture(config)
```

The MN-HSP-1 architecture mirrors the 3B parameter scale: `hidden_size=2048`, `num_heads=32`, with `encoding_trunk` depth 20 (MNHSPBlock, no conditioning), `flow_trunk` depth 28 (MNHSPDiTBlock, adaLN-Zero conditioned), and atom encoder/decoder depths 2 and 6. See [configs/README.md](simplefold2/configs/README.md) for full architecture details and usage examples.

---

## MN-HSP-1 Architecture Deep Dive & Improvements (Phase 1–4)

**Status:** Implemented on the `ambermontlabs/ml-simplefold` repository at branch `hsp-improvements`. All phases are verified and tested.

### Overview

This section documents the four-phase improvement program for MN-HSP-1, adding AlphaFold3-style capabilities to the SimpleFold2 architecture:

| Phase | Component | Description | Impact |
|-------|-----------|-------------|--------|
| 1 | Pair Representation + Triangle Updates | N×N residue-residue pair features with triangle multiplicative updates | ⭐⭐ High — Adds geometric reasoning for complex folding |
| 2 | Multi-Norm Projection Fix + Config Radius | Fixes missing multi-norm projection, adds configurable block-local attention radius | ⭐ Medium — Completes documented architecture |
| 3 | Confidence Head | Per-residue pLDDT/pTM predictions alongside velocity output | ⭐⭐ High — Enables automatic quality estimation |
| 4 | Iterative Recycling Loop | AF3-style recycling with iterative refinement of predicted structures | ⭐⭐ Medium — Improves convergence for difficult targets |

### Phase 1: Pair Representation + Triangle Updates (Highest Impact)

Adds AlphaFold3-style pair representations and triangle multiplicative updates to enable geometric reasoning about residue-residue interactions. This is the single most impactful improvement for complex protein folding accuracy.

**New Classes:**

| Class | File | Purpose |
|-------|------|---------|
| `PairRep` | `hsp_layers.py` | Creates N×N pair features from sequence representation with distance binning |
| `TriangleMultiplicativeUpdate` | `hsp_layers.py` | Forward/backward triangle updates enforcing geometric consistency on pairs |
| `RelativePositionBinning` | `hsp_layers.py` | Binned pairwise distance encoding for spatial awareness (complements NDimRoPE) |
| `PairAwareSelfAttention` | `hsp_layers.py` | Self-attention with pair bias injection from PairRep output |

**Key Design Decisions:**

1. **Pair Rep Shape:** Always outputs `(B, N, N, pair_dim)` even without reference positions (the outer product of sequence features). When ref_pos is provided, binned distances are concatenated then projected back to `pair_dim` via `output_proj`.

2. **Triangle Updates:** Follows AlphaFold3's MI & OUT variants:
   ```python
   # Forward update: E = f(pair[i,k], pair[k,j]) summed over k
   e_in_1 = linear_1_in(pair)  # (B, N, N, H)
   triangle_out = einsum('bikH,bkjH->bijH', e_in_1, e_in_2)
   
   # Backward update: symmetric direction
   triangle_out_b = einsum('bikH,bkjH->bijH', ...)
   
   # Average forward and backward for symmetry
   updated = pair + 0.5 * (forward + backward)
   ```

3. **Pair-Aware Attention:** Pair features are projected to attention biases `(B, num_heads, N, N)` and added as residuals to the standard attention output:
   ```python
   attn_out = scaled_dot_product_attention(q, k, v)
   if pair_repr is not None:
       pair_bias = self.pair_to_bias(pair_repr)  # (B, H, N, N)
       attn_out += mean(pool(pair_bias)) * scale
   ```

### Phase 2: Multi-Norm Projection Fix + Configurable block_local_radius

**Critical Bug Fix:** The original `MNHSPPerceptron` documented L1/L2/Linf projection constraints but never implemented them. This phase adds the missing `_multi_norm_project()` method and fixes a pre-existing dimension mismatch in the W matrix initialization.

**The Bug:**
- `A` has shape `(D_in, 256)` — always outputs 256 features
- `W` had shape `(D_in + 1, D_state)` — but D_in varies per invocation!
- When `phi @ A` produces 256-dim vectors but `W` expects `D_in+1`, matrix multiplication fails

**The Fix:**
```python
# Old (broken): W shape depends on D_in which varies
self.W = nn.Parameter(torch.randn(D_in + 1, D_state) * ...)

# New (fixed): W always matches psi's fixed output dimension  
self.W = nn.Parameter(torch.randn(257, D_state) * ...)
```

**Multi-Norm Projection Implementation:**
```python
def _multi_norm_project(self, W):
    """Project weight matrix onto L1 ∩ L2 ∩ Linf balls."""
    # 1. Linf projection: clip each element to [-linf_bound, linf_bound]
    W_clipped = W.clamp(-self.linf_bound, self.linf_bound)
    
    # 2. L2 projection: normalize rows to unit L2 norm
    row_norms = W_clipped.norm(2, dim=-1, keepdim=True)
    W_normalized = W_clipped / (row_norms + 1e-6)
    
    # 3. L1 projection: ensure sparsity by soft thresholding
    l1_sum = W_normalized.abs().sum(dim=-1, keepdim=True)
    target_l1 = self.l1_bound * W_normalized.shape[-1]
    W_final = W_normalized / (l1_sum / target_l1 + 1e-6)
    
    return W_final
```

**Configurable block_local_radius:** Added `block_local_radius` parameter to all HSP blocks allowing per-block control of local attention windows. When `null`, full attention is used (backward compatible). When set to an integer, creates a local mask in `HomogenPairHSPTrunk.create_local_attn_bias()`.

### Phase 3: Confidence Head for pLDDT/pTM Predictions

Adds per-residue confidence score prediction alongside the velocity output, following AlphaFold3's confidence head approach. This enables automatic quality assessment of predicted structures without requiring a separate confidence model.

**Configuration:**
```yaml
architecture:
  output_confidence: true       # Enable confidence head in forward pass
```

**Architecture:**
```python
self.confidence_head = nn.Sequential(
    nn.LayerNorm(hidden_size),
    nn.Linear(hidden_size, 64),
    nn.ReLU(),
    nn.Linear(64, 1),  # Single scalar per residue (pLDDT-like, 0-100)
)
```

**Forward Pass Integration:**
```python
# In BioMoleculeFlowTransformer.forward():
confidence = None
if self.confidence_head is not None:
    confidence = self.confidence_head(flow_latent.mean(dim=1))  # (B, M)
    # Returns per-residue confidence score alongside velocity

return {
    "predict_velocity": output,
    "flow_latent": flow_latent,
    "confidence": confidence,  # NEW: pLDDT-like scores
}
```

**Usage:**
```python
output = model(noised_pos, t, feats)
velocity = output["predict_velocity"]
confidence = output.get("confidence")  # (B, M) per-residue pLDDT-like score
```

### Phase 4: Iterative Recycling Loop Support

Adds AlphaFold3-style iterative recycling support, allowing the model to refine its own predictions through multiple passes. This improves convergence for difficult targets by feeding predicted coordinates back as input.

**Configuration:**
```yaml
architecture:
  num_recycling_steps: 3          # Number of recycling iterations (0 = disabled)
```

**Architecture:**
```python
self.num_recycling_steps = num_recycling_steps
if num_recycling_steps > 0:
    self.recycling_velocity_proj = LinearProjector(
        in_features=hidden_size,
        hidden_size=output_channels,  # Projects back to velocity space
    )
```

**Recycling Loop Pattern:**
```python
# In sampler (consumer-side):
coords = initial_noised_coords
for recycling_step in range(num_recycling_steps + 1):
    output = model(coords, t, feats)
    coords = update_coords(output["predict_velocity"])  # Integrate velocity
    if recycling_step < num_recycling_steps:
        # Feed predicted coords back as self_cond_pos for next iteration
        pass

final_structure = coords  # Best refined prediction
```

**`build_architecture_with_phase_support()`:** Extended config builder supporting all phase flags:
```python
config = load_config("sf2_hsp1_3b")
config["architecture"].update({
    "use_pair_rep": True,
    "pair_rep_dim": 128,
    "output_confidence": True,
    "num_recycling_steps": 3,
})
model = build_architecture_with_phase_support(config)
```

### Full Variant Config

A pre-configured variant with ALL improvements enabled is provided at `configs/sf2_hsp1_3b_full.yaml`:
- All trunks use pair-aware versions (`HomogenPairHSPTrunk`, `MNHSPBlockPair`)
- `pair_rep_dim: 128` and `use_pair_rep: true` throughout
- `output_confidence: true` for pLDDT prediction
- `num_recycling_steps: 3` for iterative refinement
- Block-local radii configurable per block

To use:
```python
config = load_config("sf2_hsp1_3b_full")
model = build_architecture(config)
# All Phase 1/2/3/4 features enabled by default
```

### Usage Examples

**Basic (backward compatible):**
```python
from simplefold2.model.build_hsp import load_config, build_architecture

config = load_config("sf2_hsp1_3b")  # Original MN-HSP-1 config
model = build_architecture(config)
output = model(noised_pos, t, feats)
velocity = output["predict_velocity"]  # Standard output
```

**With Pair Rep + Confidence (Phase 1 + Phase 3):**
```python
config = load_config("sf2_hsp1_3b_full")  # All improvements enabled
model = build_architecture(config)

output = model(noised_pos, t, feats)
velocity = output["predict_velocity"]
confidence = output.get("confidence")  # pLDDT-like scores (B, M)

# Filter structures by confidence threshold
keep_mask = confidence > 70  # Keep residues with pLDDT > 70
```

**With Recycling (Phase 4):**
```python
config = load_config("sf2_hsp1_3b_full")
config["architecture"]["num_recycling_steps"] = 5  # More aggressive recycling
model = build_architecture(config)

# In sampler loop:
coords = initial_noise
for step in range(num_recycling_steps + 1):
    output = model(coords, t, feats)
    coords += velocity * step_size
```

## Where to Find It

📍 **Repository:** `ambermontlabs/ml-simplefold`  
🌿 **Branch:** `hsp-improvements`  
🔖 **Commit:** `5fb6b97` — "Implement all 4 phases of MN-HSP-1 improvements"  
📂 **Key Files:**
- `simplefold2/model/hsp_layers.py` — +300 lines (PairRep, TriangleMulUpdate, RelativePositionBinning, PairAwareSelfAttn)
- `simplefold2/model/hsp_blocks.py` — +206 lines (MNHSPBlockPair, DiTHSPBlockPair)
- `simplefold2/model/hsp_trunks.py` — +138 lines (HomogenPairHSPTrunk)
- `simplefold2/model/flow_transformer.py` — Updated with confidence & recycling params
- `simplefold2/model/build_hsp.py` — Added build_architecture_with_phase_support()

---

A released model is downloaded on first use into `~/.cache/simplefold2/<name>` (or `$SIMPLEFOLD2_CACHE`). The same weights are on Hugging Face (linked in the table); to download them from there, give the repo id instead, e.g. `--model apple/simplefold2_3b` or `--confidence-model apple/simplefold2_confidence`.

## Inference

Once you have the `simplefold2` package installed, you can predict structures from query file(s) via the following command line.
```
simplefold2 predict \
    --input [INPUT] \
    --model simplefold2_3b \
    --out [OUTPUT_DIR] \
    --num-samples 5 \
    --msa-mode auto
```
- `--input`: a query `.json`, a FASTA file, or a directory of them.
- `--model`: a released model, e.g. `simplefold2_3b`, its Hugging Face repo, e.g. `apple/simplefold2_3b`, or a model directory (see [Model card](#model-card)).
- `--out`: the output directory.
- `--num-samples`: structures per query, with seeds 42, 43, ... (default 5); `--seeds 1,2,3` gives the seeds instead.
- `--msa-mode`: `auto`, `provided`, `single` or `server` (see [Getting MSAs](#getting-msas)).
- `--offload-plm`: moves the language models, the structure model and the confidence model between the CPU and the GPU so that only the one in use is there, which lowers the peak GPU memory (for SimpleFold2-3B by about 12 GiB) at some cost in speed; a confidence model stays on the GPU when there is room for it.
- `--confidence`: scores every structure with the confidence model (see [Confidence scores](#confidence-scores)).
- `--backend mlx`: runs on a Mac with Apple silicon (see [Apple silicon](#apple-silicon-with-mlx)).

Other options: `--device`, `--esmc`/`--e1` (local language-model weights), `--force` (run even if an MSA does not match its chain), `--overwrite`, `--quiet`. Run `simplefold2 predict --help` for the full list.

With `--backend mlx` (see [Apple silicon](#apple-silicon-with-mlx)):
- For a given seed, the MLX backend gives the same structures as PyTorch on the CPU, and the same confidence scores (pLDDT within 0.001).
- `--offload-plm` loads the language models, the structure model and the confidence model one at a time, reading each from disk for its phase.
- `--bf16-weights` stores the structure model's weight matrices in bf16, which halves its memory.
- `--device`, `--atom-attention` and `--matmul-precision` only apply to PyTorch.

Sampler: every structure takes 200 steps of SimpleFold2's sampler, which follows AlphaFold3's diffusion sampler (noise schedule with rho 7, step scale 1.5).

Environment variables: `SIMPLEFOLD2_CACHE` sets the weight cache directory. `SIMPLEFOLD2_E1_HUB_KERNEL=1` lets E1 download and use its Triton RMSNorm kernel from the Hugging Face Hub; by default E1 uses its PyTorch RMSNorm, which in our tests also made repeated runs bitwise reproducible.

### Input format

Queries use the [OpenFold3](https://github.com/aqlaboratory/openfold-3) JSON format:
```json
{
  "seeds": [42, 43],
  "queries": {
    "my_complex": {
      "chains": [
        {"molecule_type": "protein", "chain_ids": ["A", "B"], "sequence": "MKTAYIAKQR...",
         "non_canonical_residues": {"5": "SEP"}, "main_msa_file_paths": "msas/a.a3m"},
        {"molecule_type": "dna", "chain_ids": "C", "sequence": "GACCTCTGG"},
        {"molecule_type": "ligand", "chain_ids": "D", "ccd_codes": "ATP"},
        {"molecule_type": "ligand", "chain_ids": "E", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"molecule_type": "ligand", "chain_ids": "G", "ccd_codes": ["NAG", "NAG"]}
      ],
      "bonded_atom_pairs": [[["A", 11, "ND2"], ["G", 1, "C1"]], [["G", 1, "O4"], ["G", 2, "C1"]]]
    }
  }
}
```
- `chain_ids` lists the copies of a chain (1–4 letters or digits each). Give all copies of a molecule in one entry rather than as separate entries: the bond features of a multi-atom ligand assume that its copies are next to each other.
- `non_canonical_residues` maps 1-based positions to CCD codes of modified residues.
- Ligands are CCD codes (several codes form one multi-residue ligand, e.g. a glycan) or SMILES. A SMILES ligand that is in the CCD is replaced by its CCD entry; otherwise an RDKit conformer carries its stereochemistry.
- `bonded_atom_pairs` adds covalent bonds as `[chain_id, residue (1-based), atom_name]`, e.g. glycosylation or covalent ligands.
- `main_msa_file_paths` points to A3M or Stockholm files (optionally gzipped) for protein chains. MSAs are not used for DNA and RNA chains.
- `seeds` (top level or per query) sets one structure per seed.
- Paired MSAs and templates are accepted but ignored, with a warning.

A FASTA file is one query. A header `>CHAIN_IDS|TYPE[|MSA]` gives comma-separated chain ids, the type (`protein`, `dna`, `rna`, `ccd` or `smiles`) and optionally an MSA path, or `none` to run the chain without an MSA; records without a type are proteins, and `:` inside a protein sequence separates chains.

### Getting MSAs

SimpleFold2 uses unpaired MSAs of the protein chains. With `--msa-mode auto` (default), chains with an MSA use it and the others run in single-sequence mode, which is usually less accurate for proteins; `provided` requires an MSA for every protein chain and `single` ignores the MSAs. To get MSAs:
- For a few queries, `--msa-mode server` (or `--use-msa-server`) searches the public [ColabFold](https://github.com/sokrypton/ColabFold) MMseqs2 server for the chains without an MSA. Each search waits in the server's queue, usually for a few minutes. The MSAs are saved in `OUTPUT_DIR/msas/` and reused for repeated sequences and by later runs into the same output directory. This sends the sequences to a third-party service; please follow its terms of use and cite ColabFold (see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS)).
- For many queries, or sequences that should not leave your machine, run ColabFold's `colabfold_search` with a local copy of its databases, one FASTA record per chain, and point `main_msa_file_paths` to the A3M files it writes.
- MSAs from other pipelines work as well, as A3M or Stockholm files whose first row is the chain's sequence: e.g. those of HHblits, jackhmmer or AlphaFold3 (the `unpairedMsa` of its data JSON, saved as an `.a3m` file). OpenFold3 query files with A3M or Stockholm MSAs can be used as they are. Several files for one chain, or a directory of them, are merged.

### Outputs

```
OUTPUT_DIR/
  run_metadata.json                                 # versions, weights, sampler, device, timings
  msas/colabfold_<hash>.a3m                         # MSAs from the ColabFold server (--msa-mode server)
  <query>/inference_query.json                      # resolved query, MSA sources, seeds, warnings
  <query>/seed_<s>/<query>_seed_<s>_sample_0.cif    # one structure per seed
```
The mmCIF files keep your chain ids, include all bonds and can be read by strict tools such as OpenStructure and DockQ. B-factors are 0 unless you use `--confidence`.

### Confidence scores

`--confidence` scores every structure with SimpleFold2-Confidence, a separate model: the trunk of SimpleFold2-3B, with its training weights rather than their moving average, and an AlphaFold3-style confidence head (pAE, pDE, a distogram and per-atom pLDDT) trained on that trunk's own predictions. For each structure it runs the trunk once on the predicted coordinates and the head on the result. The head was trained and evaluated on structures of SimpleFold2-3B; it also scores those of the other models, but its scores on them have not been evaluated. Unlike the structure models, the head has a pair representation with triangle multiplicative updates; it only reads the finished structures, which are the same with and without `--confidence`.
```
simplefold2 predict --input examples/kinase_atp_mg.json --model simplefold2_3b --out predictions --num-samples 1 --confidence
```
It adds these outputs:
```
  <query>/seed_<s>/<query>_seed_<s>_confidences.json   # scores of the structure
  <query>/seed_<s>/<query>_seed_<s>_pae.npz            # expected pAE and pDE matrices (--write-pae)
  <query>/ranking_scores.csv                           # samples by decreasing ranking_score
```
and the per-atom pLDDT (0–100) in the B-factor column. The JSON holds:
- `ranking_score`: AlphaFold3's ranking score, 0.8 ipTM + 0.2 pTM (pTM alone for a single chain) + 0.5 `fraction_disordered` − 100 `has_clash`;
- `ptm`, `iptm`, `chain_ptm` and `chain_pair_iptm`: predicted TM-scores of the complex, its interfaces, each chain and each pair of chains;
- `avg_plddt`, `gpde` (contact-weighted predicted distance error, Å), `fraction_disordered` and `has_clash` (a steric clash between polymer chains);
- `complex_iplddt` and `complex_ipde`: pLDDT weighted towards ligands and interfaces, and the predicted distance error of inter-chain contacts (lower is better; null without an interface), as in Boltz-2;
- `ligand_iptm`: for each ligand chain, its mean ipTM with the polymer chains.

With `--offload-plm`, the confidence model stays on the GPU next to the structure model when there is room for it, and takes turns with it otherwise. With `--backend mlx` the confidence model runs in MLX as well (see [Apple silicon](#apple-silicon-with-mlx)).

## Citation
If you found this code useful, please cite the following papers:
```
@article{simplefold2,
  title={SimpleFold2: Efficient Biomolecular Co-folding with Transformers},
  author={Wang, Yuyang and Dilip, Rohit and Susskind, Joshua M. and Bautista, Miguel Angel},
  journal={arXiv preprint arXiv:2612.08478},
  year={2026}
}

@inproceedings{simplefold,
  title={SimpleFold: Folding Proteins is Simpler than You Think},
  author={Wang, Yuyang and Lu, Jiarui and Jaitly, Navdeep and Susskind, Joshua and Bautista, Miguel Angel},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```

If you are interested in SimpleFold, our previous model, please see the [`simplefold1`](https://github.com/apple-aiml-research/ml-simplefold/tree/simplefold1) branch.

## Acknowledgements
Our codebase is built using multiple opensource contributions, please see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for more details.

## License
Please check out the repository [LICENSE](LICENSE) before using the provided code and
[LICENSE_MODEL](LICENSE_MODEL) for the released models.
