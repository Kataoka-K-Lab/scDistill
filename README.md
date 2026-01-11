# scDistill

A 2-phase knowledge distillation framework for single-cell RNA-seq batch correction.

## Overview

scDistill learns batch correction by distilling knowledge from a teacher method (e.g., Harmony, ComBat) into a neural network that can generalize to new data. The key innovation is a **2-phase training architecture** that cleanly separates encoder and decoder learning.

## Architecture

```
Phase 1: X → Encoder → Z,  Loss = ||Z - Z*||
Phase 2: X → Encoder(fixed) → Z → Decoder → X_corrected,  Loss = ||X_corrected - X||
```

Where:
- `X`: Original gene expression matrix (N cells × G genes)
- `Z*`: Teacher's batch-corrected latent representation (N cells × D dims)
- `Z`: Student encoder's output
- `X_corrected`: Batch-corrected expression

## Theoretical Foundation

### Why 2-Phase Training?

The problem of batch correction can be decomposed into two distinct objectives:

1. **Phase 1 (Encoder)**: Learn to map any expression profile to a batch-invariant latent space
2. **Phase 2 (Decoder)**: Learn to reconstruct expression from the batch-corrected latent space

Separating these phases ensures each network component has a single, well-defined objective.

### Phase 1: Encoder Training

```
Objective: ||Encoder(X) - Z*||²
```

The encoder learns to map raw expression `X` to the teacher's batch-corrected representation `Z*`. After training:
- `Encoder(X) ≈ Z*` for all cells
- The encoder removes batch effects while preserving biological signal
- New samples can be projected into the batch-corrected space

### Phase 2: Decoder Training

```
Objective: ||Decoder(Encoder(X)) - X||²
```

**Critical insight**: The decoder learns to reconstruct the *original* expression `X`, not some arbitrary output. This is crucial because:

1. **Reconstruction constraint**: By minimizing `||X_corrected - X||`, the decoder must preserve gene expression patterns from the input
2. **Encoder is fixed**: Since the encoder is frozen, gradients only update the decoder
3. **Implicit batch correction**: The decoder receives `Z` (batch-corrected), but must output something close to `X`. This forces the decoder to learn the inverse mapping that preserves biological signal

#### Why NOT Cycle Consistency?

An alternative formulation would be:
```
Wrong: ||Encoder(Decoder(Z*)) - Z*||²
```

This **cycle consistency loss** is problematic for decoder learning because:

1. **Underdetermined mapping**: `Z*` is low-dimensional (50D), while `X` is high-dimensional (2000+ genes). The mapping `Z* → X` is severely underdetermined.
2. **Information loss**: The constraint only ensures that decoder outputs encode back to `Z*`, but says nothing about whether the output resembles valid expression profiles.
3. **Lost biological signal**: In practice, this causes loss of differential expression information because the decoder can output any `X'` that satisfies `Encoder(X') ≈ Z*`.

The reconstruction loss `||Decoder(Encoder(X)) - X||` solves this by anchoring the decoder to real expression profiles.

### Inference

For new samples:
```python
Z = encoder(X_new)           # Batch-corrected latent
X_corrected = decoder(Z)     # Batch-corrected expression
```

Since `Z` is computed from `X_new` via the frozen encoder, and the decoder learned to invert the encoding, `X_corrected` preserves the biological signal while being in a batch-corrected space.

## Installation

```bash
pip install scdistill
# or
uv add scdistill
```

## Quick Start

```python
import scanpy as sc
from scdistill import Distiller

# Load data
adata = sc.read_h5ad("data.h5ad")

# Initialize distiller
distiller = Distiller(
    adata,
    batch_key="batch",
    teacher="harmony",
)

# Train (2-phase)
distiller.train()

# Get results
Z = distiller.get_latent_representation()        # Batch-corrected latent
X_corrected = distiller.get_corrected_expression()  # Batch-corrected expression

# Differential expression analysis
lfc, lfc_std = distiller.get_log_fold_change(
    condition_key="condition",
    group1="control",
    group2="treatment",
)
```

## Key Features

- **2-Phase Training**: Clean separation of encoder/decoder objectives
- **Teacher Flexibility**: Support for Harmony, ComBat, and custom teachers
- **Uncertainty Quantification**: LFC estimates with uncertainty via Monte Carlo dropout
- **Covariate Preservation**: Optional covariate conditioning for preserving biological effects

## API Reference

### `Distiller`

Main class for batch correction.

#### Parameters

- `adata`: AnnData object with expression data
- `batch_key`: Column in `adata.obs` containing batch labels
- `covariate_key`: Optional column for covariates to preserve
- `n_latent`: Latent dimension (default: 50)
- `n_hidden`: Hidden layer size (default: 128)
- `n_layers`: Number of hidden layers (default: 2)
- `teacher`: Teacher method ("harmony" or "combat")

#### Methods

- `train(max_epochs_phase1=200, max_epochs_phase2=200)`: Run 2-phase training
- `get_latent_representation()`: Get batch-corrected latent `Z`
- `get_teacher_representation()`: Get teacher's representation `Z*`
- `get_corrected_expression()`: Get batch-corrected expression `X_corrected`
- `get_log_fold_change(condition_key, group1, group2)`: Compute LFC with uncertainty

## Benchmark Results

On simulated data with known ground truth:

| Metric | Value |
|--------|-------|
| DE Precision | 1.000 |
| DE Recall | 0.990 |
| DE F1 | 0.995 |
| Effect Correlation | 0.999 |
| Direction Agreement | 1.000 |
| Student iLISI | 0.898 |
| Student NMI | 1.000 |

## License

MIT License

## Citation

If you use scDistill in your research, please cite:

```bibtex
@software{scdistill,
  title = {scDistill: 2-Phase Knowledge Distillation for Single-Cell Batch Correction},
  author = {Yuya Sato},
  year = {2025},
}
```
