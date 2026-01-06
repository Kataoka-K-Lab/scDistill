"""Configuration for multi-teacher benchmark."""
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
SIMULATION_DIR = PROJECT_ROOT / "simulation" / "results"
BENCHMARK_DIR = Path(__file__).parent.parent
RESULTS_DIR = BENCHMARK_DIR / "results"

# Scenarios
SCENARIOS = {
    1: {
        "name": "Balanced design",
        "data": SIMULATION_DIR / "scenario1" / "data.h5ad",
    },
    2: {
        "name": "Multiple covariates",
        "data": SIMULATION_DIR / "scenario2" / "data.h5ad",
    },
    3: {
        "name": "Imbalanced batches",
        "data": SIMULATION_DIR / "scenario3" / "data.h5ad",
    },
    4: {
        "name": "Weak confounding",
        "data": SIMULATION_DIR / "scenario4" / "data.h5ad",
    },
    5: {
        "name": "Strong confounding",
        "data": SIMULATION_DIR / "scenario5" / "data.h5ad",
    },
    6: {
        "name": "Zero-inflated (ZINB)",
        "data": SIMULATION_DIR / "scenario6" / "data.h5ad",
    },
}

# Teachers to evaluate
TEACHERS = [
    "Harmony",
    "ComBat",
    "Scanorama",
    "MNN",
    "fastMNN",
    "Symphony",
    "LIGER",
]

# Column name mapping (handle variations in data)
COLUMN_MAPPING = {
    "batch_key": "batch",
    "condition_key": "condition",
    "celltype_key": "celltype",  # Some data uses "cell_type"
}

# Model hyperparameters
MODEL_CONFIG = {
    "n_hidden": 128,
    "n_layers_encoder": 2,
    "n_layers_decoder": 2,
    "max_epochs": 200,
}

# DE analysis parameters
DE_CONFIG = {
    "fdr_target": 0.05,
    "n_samples": 100,
}
