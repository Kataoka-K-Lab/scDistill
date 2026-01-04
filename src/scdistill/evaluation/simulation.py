"""
Simulation data generation using scDesign3.

This module provides a Python wrapper for generating simulation data
using scDesign3 (R package) via subprocess.

Key features:
- Generates realistic single-cell RNA-seq data
- Adds controlled batch effects and biological signals
- Saves ground truth expression (counts_no_batch) for evaluation
"""

import subprocess
from pathlib import Path
from typing import Optional, List, Union

import numpy as np
import anndata as ad


# Default paths
DEFAULT_RSCRIPT_PATH = "/work3/yuyasato/micromamba/envs/r_env/bin/Rscript"


def _get_simulation_r_script_path() -> Path:
    """Get path to simulation.R script bundled with this package."""
    return Path(__file__).parent / "simulation.R"


def generate_simulation_data(
    output_dir: Union[str, Path],
    n_cells: int = 5000,
    n_genes: int = 2000,
    n_batches: int = 2,
    n_celltypes: int = 3,
    conditions: List[str] = ["control", "treated"],
    design_type: str = "balanced",
    batch_effect_strength: str = "medium",
    biological_effect_strength: str = "strong",
    de_fraction: float = 0.2,
    rscript_path: Optional[str] = None,
    random_seed: int = 42,
    skip_if_exists: bool = True,
    verbose: bool = True,
) -> ad.AnnData:
    """Generate simulation data using scDesign3.

    Parameters
    ----------
    output_dir : str or Path
        Directory to save generated data.
    n_cells : int
        Number of cells to generate.
    n_genes : int
        Number of genes.
    n_batches : int
        Number of batches.
    n_celltypes : int
        Number of cell types.
    conditions : list of str
        Condition labels (e.g., ["control", "treated"]).
    design_type : str
        Design type: "balanced", "weakly_confounded", "strongly_confounded".
    batch_effect_strength : str
        Batch effect strength: "weak", "medium", "strong".
    biological_effect_strength : str
        Biological effect strength: "weak", "medium", "strong".
    de_fraction : float
        Fraction of genes that are differentially expressed.
    rscript_path : str, optional
        Path to Rscript executable. Defaults to DEFAULT_RSCRIPT_PATH.
    random_seed : int
        Random seed for reproducibility.
    skip_if_exists : bool, default=True
        If True and data.h5ad exists in output_dir, skip generation and load existing data.
    verbose : bool
        Print progress messages.

    Returns
    -------
    adata : AnnData
        Generated data with:
        - X: Raw counts with batch effect
        - layers['counts']: Same as X
        - layers['counts_no_batch']: Raw counts without batch effect (ground truth)
        - obs: Cell metadata (batch, condition, celltype)
        - var: Gene metadata (is_de_gene, de_log2fc)
    """
    output_dir = Path(output_dir)
    adata_path = output_dir / "data.h5ad"

    # Skip generation if data exists
    if skip_if_exists and adata_path.exists():
        if verbose:
            print(f"Data already exists at {adata_path}, loading...", flush=True)
        adata = ad.read_h5ad(adata_path)
        if verbose:
            print(f"  Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes", flush=True)
            if 'counts_no_batch' in adata.layers:
                print(f"  Layers: {list(adata.layers.keys())}", flush=True)
            else:
                print(f"  WARNING: counts_no_batch layer not found. Consider regenerating.", flush=True)
        return adata

    output_dir.mkdir(parents=True, exist_ok=True)
    rscript_path = rscript_path or DEFAULT_RSCRIPT_PATH

    if verbose:
        print(f"Generating simulation data with scDesign3...", flush=True)
        print(f"  Output: {output_dir}", flush=True)
        print(f"  Cells: {n_cells}, Genes: {n_genes}, Batches: {n_batches}", flush=True)

    # Get path to simulation.R script
    r_script_path = _get_simulation_r_script_path()
    if not r_script_path.exists():
        raise FileNotFoundError(f"simulation.R not found at {r_script_path}")

    # Build command
    cmd = [
        rscript_path,
        str(r_script_path),
        "--output_dir", str(output_dir),
        "--n_cells", str(n_cells),
        "--n_genes", str(n_genes),
        "--n_batches", str(n_batches),
        "--n_celltypes", str(n_celltypes),
        "--conditions", ",".join(conditions),
        "--design_type", design_type,
        "--batch_strength", batch_effect_strength,
        "--bio_strength", biological_effect_strength,
        "--de_fraction", str(de_fraction),
        "--seed", str(random_seed),
    ]

    if verbose:
        print(f"  Running R script...", flush=True)

    # Run R script
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600,  # 10 minute timeout
    )

    if result.returncode != 0:
        print(f"R script stderr:\n{result.stderr}")
        raise RuntimeError(f"R script failed with code {result.returncode}")

    if verbose:
        # Print R output (last few lines)
        lines = result.stdout.strip().split('\n')
        for line in lines[-10:]:
            print(f"    {line}", flush=True)

    # Load generated data
    if not adata_path.exists():
        raise RuntimeError(f"Generated data not found at {adata_path}")

    adata = ad.read_h5ad(adata_path)

    if verbose:
        print(f"  Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes", flush=True)
        if 'counts_no_batch' in adata.layers:
            print(f"  Layers: {list(adata.layers.keys())}", flush=True)

    return adata


def load_simulation_data(
    data_path: Union[str, Path],
    log_normalize: bool = True,
) -> ad.AnnData:
    """Load simulation data and optionally log-normalize.

    Parameters
    ----------
    data_path : str or Path
        Path to .h5ad file.
    log_normalize : bool
        Whether to log-normalize the counts.

    Returns
    -------
    adata : AnnData
        Loaded data with X_no_batch in layers if available.
    """
    import scanpy as sc

    adata = ad.read_h5ad(data_path)

    # Store raw counts if not already stored
    if 'counts' not in adata.layers:
        adata.layers['counts'] = adata.X.copy()

    if log_normalize:
        # Log-normalize X (with batch effects)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        # Also log-normalize X_no_batch if available
        if 'counts_no_batch' in adata.layers:
            # Create temporary AnnData for normalization
            adata_temp = ad.AnnData(X=adata.layers['counts_no_batch'].copy())
            sc.pp.normalize_total(adata_temp, target_sum=1e4)
            sc.pp.log1p(adata_temp)
            adata.layers['X_no_batch'] = adata_temp.X

    return adata


def regenerate_existing_scenario(
    scenario_name: str,
    scenarios_yaml_path: Union[str, Path] = "tests/simulation/scenarios.yaml",
    output_base_dir: Union[str, Path] = "tests/simulation/results",
    rscript_path: Optional[str] = None,
    skip_if_exists: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Regenerate data for an existing scenario from scenarios.yaml.

    This function reads the scenario configuration and generates new data
    with counts_no_batch layer added.

    Parameters
    ----------
    scenario_name : str
        Name of scenario (e.g., "scenario1").
    scenarios_yaml_path : str or Path
        Path to scenarios.yaml file.
    output_base_dir : str or Path
        Base directory for output.
    rscript_path : str, optional
        Path to Rscript executable.
    skip_if_exists : bool, default=False
        If True, skip regeneration if data exists.
    verbose : bool
        Print progress.

    Returns
    -------
    adata : AnnData
        Generated data with counts_no_batch layer.
    """
    import yaml

    scenarios_yaml_path = Path(scenarios_yaml_path)
    output_base_dir = Path(output_base_dir)

    with open(scenarios_yaml_path, 'r') as f:
        scenarios = yaml.safe_load(f)

    if scenario_name not in scenarios:
        raise ValueError(f"Scenario '{scenario_name}' not found in {scenarios_yaml_path}")

    scenario = scenarios[scenario_name]

    # Extract parameters
    conditions = ["control", "treated"]  # Default
    if 'covariates' in scenario:
        for cov in scenario['covariates']:
            if cov['name'] == 'condition':
                conditions = cov['levels']
                break

    output_dir = output_base_dir / scenario_name

    return generate_simulation_data(
        output_dir=output_dir,
        n_cells=scenario.get('n_cells', 5000),
        n_genes=scenario.get('n_genes', 2000),
        n_batches=scenario.get('n_batches', 2),
        n_celltypes=3,  # Fixed for now
        conditions=conditions,
        design_type=scenario.get('design', {}).get('type', 'balanced'),
        batch_effect_strength=scenario.get('batch_effect_strength', 'medium'),
        biological_effect_strength=scenario.get('biological_effect_strength', 'strong'),
        de_fraction=0.2,  # Fixed 20%
        rscript_path=rscript_path,
        random_seed=scenarios.get('scdesign3', {}).get('random_seed', 42),
        skip_if_exists=skip_if_exists,
        verbose=verbose,
    )
