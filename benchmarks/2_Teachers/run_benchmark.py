#!/usr/bin/env python
"""Teacher Ablation Study for scDistill.

Compares scDistill performance with different teacher methods:
- Harmony (default)
- ComBat
- Scanorama
- fastMNN (requires R)
- Symphony (requires R)
- LIGER (requires R)

Usage:
    # Run all teachers on scenario 1
    uv run python benchmarks/2_Teachers/run_benchmark.py \
        --input simulation/results/scenario1/data.h5ad \
        --output-dir benchmarks/2_Teachers/results/scenario1 \
        --teachers harmony,combat,scanorama

    # Run specific teachers
    uv run python benchmarks/2_Teachers/run_benchmark.py \
        --input simulation/results/scenario1/data.h5ad \
        --output-dir benchmarks/2_Teachers/results/scenario1 \
        --teachers harmony,fastmnn,liger
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Force unbuffered stdout/stderr for real-time log and tqdm display
os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import logging
from typing import Optional

import numpy as np
from anndata import AnnData

from benchmarks.utils import BenchmarkConfigBase, BenchmarkRunner
from benchmarks.utils.wrapper_base import BatchCorrectionWrapper

logger = logging.getLogger("benchmark")


# ==============================================================================
# scDistill Wrapper with configurable Teacher
# ==============================================================================

def create_scdistill_teacher_wrapper(teacher_name: str):
    """Factory function to create scDistill wrapper with specific teacher.

    Parameters
    ----------
    teacher_name : str
        Name of teacher method: 'harmony', 'combat', 'scanorama',
        'fastmnn', 'symphony', 'liger'

    Returns
    -------
    type
        Wrapper class for scDistill with specified teacher.
    """
    from scdistill.teachers import TEACHER_REGISTRY, get_teacher_config

    # Map lowercase names to registry keys
    teacher_key_map = {
        "harmony": "Harmony",
        "combat": "ComBat",
        "scanorama": "Scanorama",
        "fastmnn": "fastMNN",
        "symphony": "Symphony",
        "liger": "LIGER",
    }

    teacher_key = teacher_key_map.get(teacher_name.lower())
    if teacher_key is None:
        raise ValueError(f"Unknown teacher: {teacher_name}. "
                         f"Available: {list(teacher_key_map.keys())}")

    teacher_config = get_teacher_config(teacher_key)
    if teacher_config is None:
        raise ValueError(f"Teacher {teacher_key} not found in registry")

    class scDistillTeacherWrapper(BatchCorrectionWrapper):
        """scDistill wrapper with {teacher_key} teacher."""

        def __init__(
            self,
            n_hidden: int = 128,
            n_layers: int = 2,
            n_latent: int = 50,
            n_epochs: int = 100,
            pca_method: str = "standard",
            **kwargs,
        ):
            super().__init__(
                method_name=f"scDistill_{teacher_key}",
                n_hidden=n_hidden,
                n_layers=n_layers,
                n_latent=n_latent,
                n_epochs=n_epochs,
                **kwargs,
            )
            self.n_hidden = n_hidden
            self.n_layers = n_layers
            self.n_latent = n_latent
            self.n_epochs = n_epochs
            self.pca_method = pca_method
            self.teacher_name = teacher_key
            self.teacher_config = teacher_config

        def train(
            self,
            adata: AnnData,
            batch_key: str = "batch",
            labels_key: Optional[str] = None,
            condition_key: Optional[str] = None,
            **kwargs,
        ) -> None:
            """Train scDistill with specified teacher."""
            from scdistill import Distiller

            # Create teacher instance
            teacher_cls = self.teacher_config["class"]
            teacher_kwargs = self.teacher_config.get("kwargs", {}).copy()

            # Note: Do NOT pass covariate_key to Harmony
            # This ensures we use standard harmonypy for fair comparison,
            # consistent with 1_Method_Comparison benchmark.
            # Covariate protection (HarmonyWithProtection) is a separate feature
            # that would require its own benchmark.

            teacher = teacher_cls(**teacher_kwargs)

            logger.info(f"  Creating scDistill with teacher: {self.teacher_name}")
            logger.info(f"  Teacher config: {teacher_kwargs}")

            self.model = Distiller(
                adata,
                batch_key=batch_key,
                teacher=teacher,
                n_hidden=self.n_hidden,
                n_layers=self.n_layers,
                n_latent=self.n_latent,
                pca_method=self.pca_method,
            )

            logger.info(f"  Training scDistill_{self.teacher_name} "
                        f"(n_latent={self.n_latent}, epochs={self.n_epochs}x2)...")
            self.model.train(
                n_epochs_encoder=self.n_epochs,
                n_epochs_decoder=self.n_epochs,
                **kwargs,
            )
            self.is_trained = True

        def correct(self, adata: AnnData, **kwargs) -> AnnData:
            """Get batch-corrected data."""
            if not self.is_trained:
                raise ValueError("Model not trained. Call train() first.")

            X_corrected = self.model.get_corrected_expression()
            embedding_student = self.model.get_latent_representation()
            embedding_teacher = self.model.get_teacher_representation()

            adata_corrected = adata.copy()
            adata_corrected.X = X_corrected
            adata_corrected.obsm["X_emb"] = embedding_student
            adata_corrected.obsm["X_emb_teacher"] = embedding_teacher

            return adata_corrected

        def get_umap(self, adata: AnnData, n_neighbors: int = 15) -> dict:
            """Compute UMAP for both teacher and student embeddings."""
            import scanpy as sc

            result = {}

            # Student UMAP
            adata_student = adata.copy()
            if "X_emb" in adata_student.obsm:
                sc.pp.neighbors(adata_student, use_rep="X_emb", n_neighbors=n_neighbors)
                sc.tl.umap(adata_student)
                result[f"student_{self.teacher_name.lower()}"] = adata_student.obsm["X_umap"]

            # Teacher UMAP
            adata_teacher = adata.copy()
            if "X_emb_teacher" in adata_teacher.obsm:
                adata_teacher.obsm["X_emb"] = adata_teacher.obsm["X_emb_teacher"]
                sc.pp.neighbors(adata_teacher, use_rep="X_emb", n_neighbors=n_neighbors)
                sc.tl.umap(adata_teacher)
                result[f"teacher_{self.teacher_name.lower()}"] = adata_teacher.obsm["X_umap"]

            return result

        def save(self, path: Path) -> None:
            """Save model."""
            if not self.is_trained:
                raise ValueError("Model not trained. Cannot save.")
            self.model.save(str(path), overwrite=True)

        @classmethod
        def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "scDistillTeacherWrapper":
            """Load saved model."""
            from scdistill import Distiller

            instance = cls(**kwargs)
            instance.model = Distiller.load(str(path), adata=adata)
            instance.is_trained = True
            return instance

        @property
        def outputs_embedding(self) -> bool:
            return True

        @property
        def has_native_de(self) -> bool:
            return True

        @property
        def de_method(self) -> str:
            return "scdistill_pseudobulk"

        @property
        def needs_raw_counts(self) -> bool:
            return True

    # Set class name and docstring dynamically
    scDistillTeacherWrapper.__name__ = f"scDistill_{teacher_key}Wrapper"
    scDistillTeacherWrapper.__doc__ = f"scDistill wrapper with {teacher_key} teacher."

    return scDistillTeacherWrapper


# ==============================================================================
# Available Teachers
# ==============================================================================

# Python-based teachers (no R required)
PYTHON_TEACHERS = ["harmony", "combat", "scanorama"]

# R-based teachers
R_TEACHERS = ["fastmnn", "symphony", "liger"]

ALL_TEACHERS = PYTHON_TEACHERS + R_TEACHERS


def get_teacher_wrappers(teachers: list[str]) -> dict:
    """Create wrapper dictionary for specified teachers.

    Parameters
    ----------
    teachers : list[str]
        List of teacher names.

    Returns
    -------
    dict
        Dictionary mapping method names to wrapper classes.
    """
    wrappers = {}
    for teacher in teachers:
        teacher_lower = teacher.lower()
        wrapper_cls = create_scdistill_teacher_wrapper(teacher_lower)
        # Use lowercase name for consistency with benchmark runner
        method_name = f"scdistill_{teacher_lower}"
        wrappers[method_name] = wrapper_cls
    return wrappers


# ==============================================================================
# Benchmark Configuration
# ==============================================================================

class TeacherBenchmarkConfig(BenchmarkConfigBase):
    """Configuration for teacher ablation benchmark."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Default to Python-only teachers (no R dependency)
        if not self.methods:
            self.methods = [f"scdistill_{t}" for t in PYTHON_TEACHERS]


# ==============================================================================
# CLI Entry Point
# ==============================================================================

def main():
    import argparse
    import scanpy as sc

    parser = argparse.ArgumentParser(
        description="Teacher Ablation Study for scDistill",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input h5ad file")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for results")
    parser.add_argument("--teachers", type=str, default=None,
                        help=f"Comma-separated list of teachers. "
                             f"Available: {', '.join(ALL_TEACHERS)}")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Force retraining all models (ignore cache)")
    parser.add_argument("--pca-method", type=str, default="standard",
                        choices=["standard", "pearson_residuals"],
                        help="PCA method for scDistill")

    args = parser.parse_args()

    # Parse teachers
    if args.teachers:
        teachers = [t.strip().lower() for t in args.teachers.split(",")]
        # Validate teachers
        for t in teachers:
            if t not in ALL_TEACHERS:
                raise ValueError(f"Unknown teacher: {t}. Available: {ALL_TEACHERS}")
    else:
        teachers = PYTHON_TEACHERS  # Default to Python-only

    print(f"Teachers to benchmark: {teachers}")

    # Create wrappers
    wrappers = get_teacher_wrappers(teachers)
    methods = list(wrappers.keys())

    # Setup config
    config = TeacherBenchmarkConfig()
    config.results_dir = Path(args.output_dir)
    config.pca_method = args.pca_method
    config.methods = methods

    # Load data
    input_path = Path(args.input)
    config.data_dir = input_path.parent
    adata = sc.read_h5ad(input_path)

    print(f"Data shape: {adata.shape}")
    print(f"Methods: {methods}")

    # Run benchmark
    runner = BenchmarkRunner(config, wrappers)
    results = runner.run(
        adata=adata,
        methods=methods,
        use_cache=not args.force_rerun,
    )

    print("\n" + "=" * 60)
    print("TEACHER ABLATION RESULTS")
    print("=" * 60)
    print(results.to_string())


if __name__ == "__main__":
    main()
