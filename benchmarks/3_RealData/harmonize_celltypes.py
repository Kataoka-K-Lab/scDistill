#!/usr/bin/env python
"""Harmonize cell type labels between Wilk and Stephenson COVID datasets.

The two studies use different naming conventions:
- Wilk: Coarse labels (CD4 T, CD8 T, NK, B, etc.)
- Stephenson: Fine labels (CD4.Naive, CD8.TE, NK_16hi, etc.)

This script creates a 'celltype_major' column with unified labels.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/harmonize_celltypes.py
"""

from pathlib import Path
import scanpy as sc
import pandas as pd

# Cell type mapping: original -> harmonized
CELLTYPE_MAPPING = {
    # CD4 T cells
    'CD4 T': 'CD4_T',
    'CD4.Naive': 'CD4_T',
    'CD4.CM': 'CD4_T',
    'CD4.EM': 'CD4_T',
    'CD4.Tfh': 'CD4_T',
    'CD4.Th1': 'CD4_T',
    'CD4.Th2': 'CD4_T',
    'CD4.IL22': 'CD4_T',
    'CD4.Prolif': 'CD4_T',
    'Treg': 'CD4_T',

    # CD8 T cells
    'CD8 T': 'CD8_T',
    'CD8.TE': 'CD8_T',
    'CD8.Naive': 'CD8_T',
    'CD8.EM': 'CD8_T',
    'CD8.Prolif': 'CD8_T',

    # NK cells
    'NK': 'NK',
    'NK_16hi': 'NK',
    'NK_56hi': 'NK',
    'NK_prolif': 'NK',
    'NKT': 'NK',

    # Monocytes
    'CD14 Monocyte': 'Monocyte',
    'CD14_mono': 'Monocyte',
    'CD83_CD14_mono': 'Monocyte',
    'CD16 Monocyte': 'Monocyte',
    'CD16_mono': 'Monocyte',
    'C1_CD16_mono': 'Monocyte',
    'Mono_prolif': 'Monocyte',

    # B cells
    'B': 'B',
    'B_naive': 'B',
    'B_switched_memory': 'B',
    'B_non-switched_memory': 'B',
    'B_immature': 'B',
    'B_exhausted': 'B',

    # Plasma cells
    'PB': 'Plasma',
    'Plasmablast': 'Plasma',
    'Plasma_cell_IgG': 'Plasma',
    'Plasma_cell_IgA': 'Plasma',
    'Plasma_cell_IgM': 'Plasma',

    # Dendritic cells
    'DC': 'DC',
    'DC1': 'DC',
    'DC2': 'DC',
    'DC3': 'DC',
    'pDC': 'pDC',
    'DC_prolif': 'DC',
    'ASDC': 'DC',

    # Gamma-delta T cells
    'gd T': 'gdT',
    'gdT': 'gdT',

    # Other
    'MAIT': 'MAIT',
    'ILC1_3': 'ILC',
    'ILC2': 'ILC',
    'Granulocyte': 'Other',
    'Platelet': 'Other',
    'Platelets': 'Other',
    'RBC': 'Other',
    'HSC_CD38pos': 'Other',
    'HSC_CD38neg': 'Other',
    'HSC_erythroid': 'Other',
    'HSC_myeloid': 'Other',
    'HSC_prolif': 'Other',
    'HSC_MK': 'Other',
}

# Major cell types for per-celltype DE (min 1000 cells per group)
MAJOR_CELLTYPES = ['Monocyte', 'CD8_T', 'NK', 'CD4_T', 'B']


def harmonize_celltypes(input_path: str, output_path: str = None) -> sc.AnnData:
    """Add harmonized cell type labels to COVID data.

    Args:
        input_path: Path to input h5ad file
        output_path: Path to save output (optional)

    Returns:
        AnnData with 'celltype_major' column added
    """
    print(f"Loading data from {input_path}")
    adata = sc.read_h5ad(input_path)
    print(f"  Shape: {adata.shape}")
    print(f"  Original cell types: {adata.obs['celltype'].nunique()}")

    # Apply mapping
    adata.obs['celltype_major'] = adata.obs['celltype'].map(CELLTYPE_MAPPING)

    # Check for unmapped
    unmapped = adata.obs[adata.obs['celltype_major'].isna()]['celltype'].unique()
    if len(unmapped) > 0:
        print(f"  WARNING: Unmapped cell types: {list(unmapped)}")
        adata.obs.loc[adata.obs['celltype_major'].isna(), 'celltype_major'] = 'Other'

    # Convert to category
    adata.obs['celltype_major'] = adata.obs['celltype_major'].astype('category')

    print(f"  Harmonized cell types: {adata.obs['celltype_major'].nunique()}")
    print()
    print("=== Cell type distribution ===")
    print(adata.obs['celltype_major'].value_counts().to_string())

    print()
    print("=== Per study x condition ===")
    crosstab = pd.crosstab(
        [adata.obs['study'], adata.obs['condition']],
        adata.obs['celltype_major']
    )
    print(crosstab.to_string())

    if output_path:
        print()
        print(f"Saving to {output_path}")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(output_path)
        print("  Done!")

    return adata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Harmonize COVID cell type labels")
    parser.add_argument(
        "--input",
        default="benchmarks/__depr/v1/3_real_data/data/processed/combined_covid.h5ad",
        help="Input h5ad file"
    )
    parser.add_argument(
        "--output",
        default="benchmarks/3_RealData/data/covid/combined_harmonized.h5ad",
        help="Output h5ad file"
    )
    args = parser.parse_args()

    harmonize_celltypes(args.input, args.output)
