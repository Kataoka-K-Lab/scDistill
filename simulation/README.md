# GraphVI Simulation Validation

Comprehensive validation of GraphVI using scDesign3-generated simulation data with controlled batch effects and biological covariates.

## Overview

This validation suite tests GraphVI's ability to:
1. **Remove batch effects** while preserving biological signals
2. **Maintain biological variation** (conditions, covariates)
3. **Reconstruct expression** accurately

## Scenarios

Five scenarios with increasing complexity:

| Scenario | Cells | Genes | Batches | Covariates | Confounding | Description |
|----------|-------|-------|---------|------------|-------------|-------------|
| **scenario1** | 5,000 | 2,000 | 2 | condition | None | Basic validation with balanced design |
| **scenario2** | 8,000 | 3,000 | 3 | condition, age_group | None | Multiple covariates, balanced |
| **scenario3** | 10,000 | 3,000 | 4 | condition, age_group | None | Imbalanced batch sizes |
| **scenario4** | 8,000 | 3,000 | 3 | condition | Weak | Partial batch-condition correlation |
| **scenario5** | 8,000 | 3,000 | 3 | condition | Strong | Strong batch-condition confounding |

## Quick Start

### 1. Generate Simulation Data

```bash
# Generate data for scenario1
Rscript tests/simulation/generate_data.R scenario1

# Or generate all scenarios
for scenario in scenario1 scenario2 scenario3 scenario4 scenario5; do
    Rscript tests/simulation/generate_data.R $scenario
done
```

**Output**: `tests/simulation/results/{scenario}/data.h5ad`

### 2. Run GraphVI Validation

```bash
# Validate scenario1
python tests/simulation/run_validation.py scenario1
```

This will:
- Train GraphVI (3 stages: ZINB-VAE → Harmony → Decoder retraining)
- Extract embeddings (Z_raw, Z★)
- Compute evaluation metrics
- Save results to `tests/simulation/results/{scenario}/`

### 3. Visualize Results

```bash
# Create plots
python tests/simulation/visualize.py scenario1
```

**Output plots** in `tests/simulation/results/{scenario}/plots/`:
- `umap_comparison.png`: UMAP before/after batch correction
- `metrics_comparison.png`: Quantitative metrics comparison
- `batch_mixing_pca.png`: PCA visualization of batch mixing
- `summary_report.png`: Comprehensive summary

## Evaluation Metrics

### Batch Effect Removal (higher is better for LISI/kBET, lower for ASW)

- **ASW (batch)**: Average Silhouette Width for batch labels
  - Lower = better batch mixing (batches less separated)
  - Target: decrease after correction

- **LISI**: Local Inverse Simpson's Index
  - Higher = better local batch diversity
  - Range: [1, n_batches], target: increase to n_batches

- **kBET**: k-nearest neighbor Batch Effect Test
  - Acceptance rate of null hypothesis (balanced batch distribution)
  - Range: [0, 1], target: increase to ~1.0

### Biological Conservation (higher is better)

- **ASW (bio)**: Average Silhouette Width for biological labels
  - Higher = biological groups well-separated
  - Target: maintain or increase

- **NMI**: Normalized Mutual Information
  - Agreement between true and clustered labels
  - Range: [0, 1], target: maintain

- **ARI**: Adjusted Rand Index
  - Clustering accuracy
  - Range: [-1, 1], target: maintain

### Reconstruction Quality (higher correlation, lower RMSE)

- **Pearson (global)**: Global gene expression correlation
- **Pearson (gene median)**: Median per-gene correlation
- **RMSE**: Root mean squared error

## Directory Structure

```
tests/simulation/
├── scenarios.yaml              # Scenario definitions
├── generate_data.R             # scDesign3 data generation (R)
├── run_validation.py           # GraphVI validation (Python)
├── visualize.py                # Result visualization (Python)
├── metrics.py                  # Evaluation metrics
├── install_packages.R          # R package installation
├── README.md                   # This file
└── results/
    ├── scenario1/
    │   ├── data.h5ad           # Generated data
    │   ├── data_with_results.h5ad  # Data + embeddings + UMAP
    │   ├── scenario_info.json  # Scenario metadata
    │   ├── metrics.json        # Evaluation metrics
    │   ├── embeddings.npz      # Z_raw, Z★, labels
    │   └── plots/              # Visualizations
    ├── scenario2/
    └── ...
```

## Dependencies

### R (for data generation)

```r
# Install via pak (already done)
pak::pak(c(
  "SONGDONGYUAN1994/scDesign3",
  "SingleCellExperiment",
  "anndata",
  "yaml"
))
```

### Python (for validation)

```bash
# Core dependencies (already in pyproject.toml)
pip install torch scanpy anndata harmonypy scipy numpy pandas

# Additional for validation
pip install scikit-learn matplotlib seaborn pyyaml
```

## Usage Examples

### Example 1: Basic workflow

```bash
# Step 1: Generate data
Rscript tests/simulation/generate_data.R scenario1

# Step 2: Validate
python tests/simulation/run_validation.py scenario1

# Step 3: Visualize
python tests/simulation/visualize.py scenario1
```

### Example 2: Batch processing

```bash
#!/bin/bash
# Validate all scenarios

for scenario in scenario1 scenario2 scenario3 scenario4 scenario5; do
    echo "Processing $scenario..."

    # Generate
    Rscript tests/simulation/generate_data.R $scenario

    # Validate
    python tests/simulation/run_validation.py $scenario

    # Visualize
    python tests/simulation/visualize.py $scenario

    echo "✓ $scenario complete"
    echo ""
done
```

### Example 3: Custom scenario

Edit `scenarios.yaml` to add a new scenario:

```yaml
scenario_custom:
  name: "Custom test"
  n_cells: 6000
  n_genes: 2500
  n_batches: 2
  covariates:
    - name: "treatment"
      type: "categorical"
      levels: ["control", "drug_a", "drug_b"]
  design:
    type: "balanced"
  batch_effect_strength: "strong"
  biological_effect_strength: "medium"
```

Then run:
```bash
Rscript tests/simulation/generate_data.R scenario_custom
python tests/simulation/run_validation.py scenario_custom
```

## Expected Results

### Scenario 1-3 (Non-confounded)
- **Batch removal**: LISI ↑, kBET ↑, ASW(batch) ↓
- **Bio conservation**: ASW(bio), NMI, ARI maintained or improved
- **Reconstruction**: Pearson > 0.8

### Scenario 4 (Weak confounding)
- **Batch removal**: Moderate improvement
- **Bio conservation**: Slight decrease acceptable
- Demonstrates robustness to partial confounding

### Scenario 5 (Strong confounding)
- **Challenging**: Batch and biology highly correlated
- Identifies model limitations
- Useful for understanding when correction fails

## Troubleshooting

### R package installation fails

```bash
# Retry with pak
Rscript tests/simulation/install_packages.R
```

### Python import errors

```bash
# Ensure src/ is in PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Memory issues

Reduce `n_cells` or `n_genes` in `scenarios.yaml`:

```yaml
scenario1:
  n_cells: 2000  # Reduced from 5000
  n_genes: 1000  # Reduced from 2000
```

### scDesign3 fitting fails

- Check R version (>= 4.0)
- Ensure reference data has sufficient cells/genes
- Reduce `n_cores` if memory limited

## Citation

If you use this validation framework:

```bibtex
@software{graphvi2025,
  title={GraphVI: Three-stage ZINB-VAE + Harmony for Batch Correction},
  year={2025},
  note={Based on scVI, Harmony, and scGen methodologies}
}
```

## References

- **scDesign3**: Song et al., "scDesign3 generates realistic in silico data for multimodal single-cell and spatial omics", Nature Biotechnology (2024)
- **scVI**: Lopez et al., "Deep generative modeling for single-cell transcriptomics", Nature Methods (2018)
- **Harmony**: Korsunsky et al., "Fast, sensitive and accurate integration of single-cell data with Harmony", Nature Methods (2019)
- **scGen**: Lotfollahi et al., "scGen predicts single-cell perturbation responses", Nature Methods (2019)
