"""Generic benchmark runner for batch correction methods.

Provides a reusable framework for running benchmarks with multiple methods,
evaluation metrics, caching, and logging.
"""

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Type, Callable

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

# Force unbuffered output
os.environ["PYTHONUNBUFFERED"] = "1"

from .logger import setup_logging, get_logger, FlushingStreamHandler


def configure_library_logging(logger: logging.Logger) -> None:
    """Configure third-party library logging for real-time output.

    Sets up scvi-tools, scdistill, and scanpy logging to use our handlers.
    """
    # Get the file handler and console handler from our logger
    file_handler = None
    console_handler = None
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            file_handler = handler
        elif isinstance(handler, (logging.StreamHandler, FlushingStreamHandler)):
            console_handler = handler

    # Configure scvi-tools logging
    try:
        import scvi
        scvi.settings.verbosity = logging.INFO
        scvi.settings.progress_bar_style = "tqdm"

        scvi_logger = logging.getLogger("scvi")
        scvi_logger.setLevel(logging.INFO)
        scvi_logger.handlers.clear()
        if file_handler:
            scvi_logger.addHandler(file_handler)
        if console_handler:
            scvi_logger.addHandler(console_handler)
    except ImportError:
        pass

    # Configure scdistill logging
    scdistill_logger = logging.getLogger("scdistill")
    scdistill_logger.setLevel(logging.INFO)
    scdistill_logger.handlers.clear()
    if file_handler:
        scdistill_logger.addHandler(file_handler)
    if console_handler:
        scdistill_logger.addHandler(console_handler)

    # Configure scanpy to show progress
    sc.settings.verbosity = 1  # info level


from .config import BenchmarkConfigBase
from .data_loader import prepare_adata, get_ground_truth_de, set_random_seed
from .metrics import evaluate_latent_space, evaluate_de_detection
from .wrapper_base import BatchCorrectionWrapper


class BenchmarkRunner:
    """Generic benchmark runner for batch correction methods.

    Parameters
    ----------
    config : BenchmarkConfigBase
        Benchmark configuration.
    wrappers : Dict[str, Type[BatchCorrectionWrapper]]
        Dictionary mapping method names to wrapper classes.

    Examples
    --------
    >>> from benchmarks.utils import BenchmarkRunner, BenchmarkConfigBase
    >>> from benchmarks.utils.wrapper_base import scDistillWrapper
    >>>
    >>> config = BenchmarkConfigBase(
    ...     data_dir=Path("data"),
    ...     results_dir=Path("results"),
    ...     methods=["scdistill"],
    ... )
    >>> wrappers = {"scdistill": scDistillWrapper}
    >>> runner = BenchmarkRunner(config, wrappers)
    >>> results = runner.run(adata)
    """

    def __init__(
        self,
        config: BenchmarkConfigBase,
        wrappers: Dict[str, Type[BatchCorrectionWrapper]],
    ):
        self.config = config
        self.wrappers = wrappers
        self.results: List[Dict[str, Any]] = []
        self.logger: Optional[logging.Logger] = None

    def run(
        self,
        adata: AnnData,
        methods: Optional[List[str]] = None,
        use_cache: bool = True,
        run_de: bool = True,
        run_latent: bool = True,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Run benchmark on all specified methods.

        Parameters
        ----------
        adata : AnnData
            Input data with raw counts.
        methods : List[str], optional
            Methods to run. Default uses config.methods.
        use_cache : bool, default=True
            Use cached models if available.
        run_de : bool, default=True
            Run DE detection evaluation.
        run_latent : bool, default=True
            Run latent space evaluation (scib-metrics).
        verbose : bool, default=True
            Print progress to console.

        Returns
        -------
        pd.DataFrame
            Combined results for all methods.
        """
        set_random_seed(self.config.random_seed)

        # Setup logging
        if self.config.results_dir:
            self.logger = setup_logging(
                self.config.results_dir,
                name="benchmark",
                console=verbose,
            )
        else:
            self.logger = logging.getLogger("benchmark")
            if verbose:
                self.logger.addHandler(FlushingStreamHandler(sys.stdout))
                self.logger.setLevel(logging.INFO)

        log = self.logger

        # Configure library logging for real-time output
        configure_library_logging(log)

        if methods is None:
            methods = self.config.methods

        log.info("=" * 60)
        log.info("Batch Correction Benchmark")
        log.info("=" * 60)
        log.info(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log.info(f"Methods: {methods}")
        log.info(f"Data shape: {adata.shape}")
        log.info(f"Use cache: {use_cache}")

        # Load existing results if available
        existing_results = self._load_existing_results()
        if existing_results:
            log.info(f"Loaded existing results for: {list(existing_results.keys())}")

        self.results = []

        for i, method_name in enumerate(methods, 1):
            log.info(f"[{i}/{len(methods)}] Running {method_name}...")

            try:
                result = self._run_method(
                    adata=adata,
                    method_name=method_name,
                    use_cache=use_cache,
                    run_de=run_de,
                    run_latent=run_latent,
                )
                self.results.append(result)
            except Exception as e:
                log.error(f"ERROR in {method_name}: {e}", exc_info=True)
                self.results.append({"method": method_name, "error": str(e)})

        # Merge with existing results (new results override old ones)
        results_df = self._merge_results(existing_results, methods)

        if self.config.results_dir:
            self._save_results(results_df)

        self._print_summary(results_df)

        return results_df

    def _run_method(
        self,
        adata: AnnData,
        method_name: str,
        use_cache: bool,
        run_de: bool,
        run_latent: bool,
    ) -> Dict[str, Any]:
        """Run a single method and return results."""
        log = self.logger
        result = {"method": method_name}

        if method_name.lower() not in self.wrappers:
            raise ValueError(
                f"Unknown method: {method_name}. Available: {list(self.wrappers.keys())}"
            )
        wrapper_cls = self.wrappers[method_name.lower()]

        # DE-only mode: only recompute DE, skip training and metrics
        if self.config.de_only:
            return self._run_de_only(adata, method_name, wrapper_cls)

        # Create wrapper instance with method-specific options
        # Pass pca_method to any scDistill variant (scdistill, scdistill_harmony, etc.)
        if method_name.lower().startswith("scdistill"):
            wrapper_instance = wrapper_cls(pca_method=self.config.pca_method)
        else:
            wrapper_instance = wrapper_cls()
        adata_prep = prepare_adata(adata, method=method_name)

        cache_dir = self.config.get_model_cache_dir(method_name)
        cached = use_cache and cache_dir.exists()
        training_time = None

        if cached:
            try:
                log.info(f"  Loading cached model from {cache_dir}")
                wrapper_instance = wrapper_cls.load(cache_dir, adata=adata_prep)
                # Try to get previous training_time from existing results
                existing_results = self._load_existing_results()
                if method_name.lower() in existing_results:
                    training_time = existing_results[method_name.lower()].get("training_time")
                    log.info(f"  Loaded cached model (original training time: {training_time:.1f}s)")
            except Exception as e:
                log.warning(f"  Failed to load cache: {e}")
                cached = False

        if not cached:
            log.info(f"  Training new model...")
            train_start = time.time()
            wrapper_instance.train(
                adata_prep,
                batch_key=self.config.batch_key,
                labels_key=self.config.celltype_key if wrapper_instance.requires_labels else None,
                condition_key=self.config.condition_key,
            )
            training_time = time.time() - train_start
            log.info(f"  Training time: {training_time:.1f}s")

            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                wrapper_instance.save(cache_dir)
                log.info(f"  Saved model to {cache_dir}")
            except (NotImplementedError, Exception) as e:
                log.debug(f"  Could not save model: {e}")

        result["training_time"] = training_time

        adata_corrected = wrapper_instance.correct(adata_prep)

        embedding = wrapper_instance.get_embedding(adata_corrected)
        if embedding is None:
            sc.pp.pca(adata_corrected, n_comps=min(50, adata_corrected.n_vars - 1))
            embedding = adata_corrected.obsm["X_pca"]
            adata_corrected.obsm["X_emb"] = embedding
        result["_embedding"] = embedding

        # Create per-method output directory
        method_dir = self._get_method_dir(method_name)
        method_dir.mkdir(parents=True, exist_ok=True)

        # Save model to method directory
        model_dir = method_dir / "model"
        try:
            model_dir.mkdir(parents=True, exist_ok=True)
            wrapper_instance.save(model_dir)
            log.info(f"  Saved model to {model_dir}")
        except (NotImplementedError, Exception) as e:
            log.debug(f"  Could not save model to method dir: {e}")

        # Compute and save UMAP
        self._save_umap(adata_corrected, wrapper_instance, method_name, method_dir)

        # Latent space evaluation (scib-metrics) - only if enabled
        if run_latent and self.config.compute_metrics:
            log.info(f"  Evaluating latent space (scib-metrics)...")
            try:
                if "X_emb" not in adata_prep.obsm:
                    adata_prep.obsm["X_emb"] = embedding

                latent_metrics = evaluate_latent_space(
                    adata=adata_prep,
                    embedding_key="X_emb",
                    batch_key=self.config.batch_key,
                    label_key=self.config.celltype_key,
                    n_jobs=self.config.n_jobs,
                )
                result.update(latent_metrics)
            except Exception as e:
                log.warning(f"  Latent evaluation failed: {e}")

        # DE detection evaluation
        if run_de and wrapper_instance.has_native_de:
            log.info(f"  Evaluating DE detection...")
            try:
                gt_is_de, gt_lfc = get_ground_truth_de(adata)
                de_df = self._run_native_de(wrapper_instance, adata_prep, adata_corrected)

                if len(de_df) > 0:
                    # Use lfc_mean if available, otherwise fall back to lfc
                    lfc_col = "lfc_mean" if "lfc_mean" in de_df.columns else "lfc"
                    gene_to_de = dict(zip(de_df["gene"], de_df["is_de"]))
                    gene_to_lfc = dict(zip(de_df["gene"], de_df[lfc_col]))
                    pred_is_de = np.array([gene_to_de.get(g, False) for g in adata.var_names])
                    pred_lfc = np.array([gene_to_lfc.get(g, 0.0) for g in adata.var_names])

                    de_metrics = evaluate_de_detection(
                        pred_is_de=pred_is_de,
                        pred_lfc=pred_lfc,
                        gt_is_de=gt_is_de,
                        gt_lfc=gt_lfc,
                    )
                    result.update(de_metrics)

                    # Save raw DE results to CSV
                    de_output_path = method_dir / "de_results.csv"
                    de_df.to_csv(de_output_path, index=False)
                    log.info(f"  Saved DE results to {de_output_path}")

            except Exception as e:
                log.warning(f"  DE evaluation failed: {e}", exc_info=True)

        # Per-celltype DE detection (for real data without ground truth)
        if self.config.run_per_celltype_de and wrapper_instance.has_native_de:
            try:
                self._run_per_celltype_de(
                    wrapper=wrapper_instance,
                    adata=adata_prep,
                    adata_corrected=adata_corrected,
                    method_dir=method_dir,
                )
            except Exception as e:
                log.warning(f"  Per-celltype DE failed: {e}", exc_info=True)

        # Save per-method metrics
        self._save_method_metrics(result, method_dir)

        return result

    def _run_de_only(
        self,
        adata: AnnData,
        method_name: str,
        wrapper_cls: type,
    ) -> Dict[str, Any]:
        """Run DE-only mode: recompute DE without training or scib-metrics.

        This mode loads an existing model and recomputes DE results only.
        Existing scib-metrics are preserved in the results.

        Parameters
        ----------
        adata : AnnData
            Input data.
        method_name : str
            Method name.
        wrapper_cls : type
            Wrapper class for the method.

        Returns
        -------
        Dict[str, Any]
            Results with updated DE metrics.
        """
        log = self.logger
        log.info(f"  DE-only mode: recomputing DE for {method_name}")

        # Load existing results to preserve scib-metrics
        method_dir = self._get_method_dir(method_name)
        metrics_path = method_dir / "metrics" / "metrics.json"

        if not metrics_path.exists():
            raise FileNotFoundError(
                f"No existing metrics found at {metrics_path}. "
                "DE-only mode requires existing results."
            )

        with open(metrics_path) as f:
            existing_metrics = json.load(f)

        result = existing_metrics.get("metrics", {})
        result["method"] = method_name

        # Load model from method directory
        model_dir = method_dir / "model"
        if not model_dir.exists():
            raise FileNotFoundError(
                f"No model found at {model_dir}. "
                "DE-only mode requires existing model."
            )

        adata_prep = prepare_adata(adata, method=method_name)

        # Create wrapper instance and load model
        if method_name.lower().startswith("scdistill"):
            wrapper_instance = wrapper_cls(pca_method=self.config.pca_method)
        else:
            wrapper_instance = wrapper_cls()

        try:
            wrapper_instance = wrapper_cls.load(model_dir, adata=adata_prep)
            log.info(f"  Loaded model from {model_dir}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

        # Run DE evaluation
        if not wrapper_instance.has_native_de:
            log.warning(f"  {method_name} does not support native DE")
            return result

        log.info(f"  Running DE evaluation...")
        adata_corrected = None
        try:
            gt_is_de, gt_lfc = get_ground_truth_de(adata)
            adata_corrected = wrapper_instance.correct(adata_prep)
            de_df = self._run_native_de(wrapper_instance, adata_prep, adata_corrected)

            if len(de_df) > 0:
                lfc_col = "lfc_mean" if "lfc_mean" in de_df.columns else "lfc"
                gene_to_de = dict(zip(de_df["gene"], de_df["is_de"]))
                gene_to_lfc = dict(zip(de_df["gene"], de_df[lfc_col]))
                pred_is_de = np.array([gene_to_de.get(g, False) for g in adata.var_names])
                pred_lfc = np.array([gene_to_lfc.get(g, 0.0) for g in adata.var_names])

                de_metrics = evaluate_de_detection(
                    pred_is_de=pred_is_de,
                    pred_lfc=pred_lfc,
                    gt_is_de=gt_is_de,
                    gt_lfc=gt_lfc,
                )
                result.update(de_metrics)

                # Save DE results
                de_output_path = method_dir / "de_results.csv"
                de_df.to_csv(de_output_path, index=False)
                log.info(f"  Saved DE results to {de_output_path}")

        except Exception as e:
            log.warning(f"  DE evaluation failed: {e}", exc_info=True)

        # Run per-celltype DE if configured
        if getattr(self.config, "run_per_celltype_de", False):
            log.info(f"  Running per-celltype DE (de-only mode)...")
            try:
                if adata_corrected is None:
                    adata_corrected = wrapper_instance.correct(adata_prep)
                self._run_per_celltype_de(
                    wrapper_instance, adata_prep, adata_corrected, method_dir
                )
            except Exception as e:
                log.warning(f"  Per-celltype DE failed: {e}", exc_info=True)

        # Update metrics file (preserve existing, update DE metrics)
        self._save_method_metrics(result, method_dir)

        return result

    def _get_method_dir(self, method_name: str) -> Path:
        """Get output directory for a specific method."""
        if self.config.results_dir is None:
            raise ValueError("results_dir must be set")
        return self.config.results_dir / method_name

    def _load_existing_results(self) -> Dict[str, Dict[str, Any]]:
        """Load existing results from benchmark_results.json.

        Returns
        -------
        Dict[str, Dict]
            Dictionary mapping method names to their results.
        """
        if self.config.results_dir is None:
            return {}

        json_path = self.config.results_dir / "benchmark_results.json"
        if not json_path.exists():
            return {}

        try:
            with open(json_path, "r") as f:
                data = json.load(f)
            results = data.get("results", [])
            return {r["method"]: r for r in results if "method" in r}
        except Exception as e:
            self.logger.warning(f"Failed to load existing results: {e}")
            return {}

    def _merge_results(
        self,
        existing: Dict[str, Dict[str, Any]],
        run_methods: List[str],
    ) -> pd.DataFrame:
        """Merge new results with existing results.

        New results for run_methods override existing ones.
        Existing results for other methods are preserved.

        Parameters
        ----------
        existing : Dict[str, Dict]
            Existing results by method name.
        run_methods : List[str]
            Methods that were run in this session.

        Returns
        -------
        pd.DataFrame
            Combined results.
        """
        # Create dict of new results
        new_results = {r["method"]: r for r in self.results if "method" in r}

        # Start with existing results
        combined = dict(existing)

        # Override with new results for methods that were run
        for method in run_methods:
            method_lower = method.lower()
            if method_lower in new_results:
                combined[method_lower] = new_results[method_lower]
            elif method in new_results:
                combined[method] = new_results[method]

        # Convert to DataFrame
        return pd.DataFrame(list(combined.values()))

    def _save_umap(
        self,
        adata: AnnData,
        wrapper: BatchCorrectionWrapper,
        method_name: str,
        method_dir: Path,
    ) -> None:
        """Compute UMAP using wrapper method and save visualization.

        Handles multiple UMAP types:
        - scDistill: 'student' and 'teacher' UMAPs
        - scVI/scANVI: 'latent' UMAP
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        log = self.logger

        try:
            log.info(f"  Computing UMAP...")

            # Use wrapper's get_umap method (returns dict)
            umap_dict = wrapper.get_umap(adata)

            # Create figure directory
            fig_dir = method_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)

            # Plot each UMAP type
            for umap_name, umap_coords in umap_dict.items():
                adata.obsm["X_umap"] = umap_coords

                # Plot UMAP colored by batch and cell type
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                sc.pl.umap(
                    adata,
                    color=self.config.batch_key,
                    ax=axes[0],
                    show=False,
                    title=f"{method_name} ({umap_name}) - Batch",
                )

                # Use celltype_major_key if available (for harmonized labels)
                celltype_col = self.config.celltype_key
                if (self.config.run_per_celltype_de and
                    self.config.celltype_major_key in adata.obs.columns):
                    celltype_col = self.config.celltype_major_key

                sc.pl.umap(
                    adata,
                    color=celltype_col,
                    ax=axes[1],
                    show=False,
                    title=f"{method_name} ({umap_name}) - Cell Type",
                )

                plt.tight_layout()
                umap_path = fig_dir / f"{method_name.lower()}_{umap_name}.png"
                plt.savefig(umap_path, dpi=150, bbox_inches="tight")
                plt.close(fig)

                log.info(f"  Saved UMAP ({umap_name}) to {umap_path}")

                # Save UMAP coordinates to CSV
                umap_csv_path = fig_dir / f"{method_name.lower()}_{umap_name}.csv"
                umap_df = pd.DataFrame(
                    umap_coords,
                    columns=["UMAP1", "UMAP2"],
                    index=adata.obs_names,
                )
                umap_df[self.config.batch_key] = adata.obs[self.config.batch_key].values
                umap_df[self.config.celltype_key] = adata.obs[self.config.celltype_key].values
                # Also save harmonized cell type if available
                if (self.config.run_per_celltype_de and
                    self.config.celltype_major_key in adata.obs.columns):
                    umap_df[self.config.celltype_major_key] = adata.obs[self.config.celltype_major_key].values
                if self.config.condition_key and self.config.condition_key in adata.obs.columns:
                    umap_df[self.config.condition_key] = adata.obs[self.config.condition_key].values
                umap_df.to_csv(umap_csv_path)
                log.info(f"  Saved UMAP CSV to {umap_csv_path}")

        except Exception as e:
            log.warning(f"  UMAP visualization failed: {e}")

    def _save_method_metrics(
        self,
        result: Dict[str, Any],
        method_dir: Path,
    ) -> None:
        """Save metrics for a single method to its directory."""
        log = self.logger

        try:
            metrics_dir = method_dir / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)

            # Filter out private keys (starting with _)
            public_metrics = {
                k: v for k, v in result.items()
                if not k.startswith("_")
            }

            # Convert numpy types to native Python types
            for key, val in public_metrics.items():
                if isinstance(val, (np.integer, np.floating)):
                    public_metrics[key] = float(val)
                if isinstance(val, float) and np.isnan(val):
                    public_metrics[key] = None

            metrics_path = metrics_dir / "metrics.json"
            with open(metrics_path, "w") as f:
                json.dump({
                    "timestamp": datetime.now().isoformat(),
                    "method": result.get("method"),
                    "metrics": public_metrics,
                }, f, indent=2)

            log.info(f"  Saved metrics to {metrics_path}")

        except Exception as e:
            log.warning(f"  Failed to save method metrics: {e}")

    def _run_native_de(
        self,
        wrapper: BatchCorrectionWrapper,
        adata: AnnData,
        adata_corrected: AnnData = None,
    ) -> pd.DataFrame:
        """Run native DE method for a wrapper.

        Dispatches to appropriate DE method based on wrapper.de_method:
        - 'scdistill_bayesian': scDistill's Bayesian DE with MC Dropout
        - 'scvi_native': scVI/scANVI's model.differential_expression()
        - 'pseudobulk': Pseudobulk Wilcoxon with log1p-transformed corrected expression

        Returns
        -------
        pd.DataFrame
            DE results with columns: gene, lfc, is_de
        """
        log = self.logger
        conditions = adata.obs[self.config.condition_key].unique()
        if len(conditions) != 2:
            raise ValueError(f"Expected 2 conditions, got {len(conditions)}")

        # Order so the disease/treatment group is the LFC numerator
        # (LFC = log2(treatment / control); positive = up in disease/covid).
        # NOTE: a previous reverse-alphabetical sort put "healthy" before "covid"
        # for the COVID dataset, silently inverting every LFC sign. Identify the
        # treatment group explicitly instead.
        conds = sorted(str(c) for c in conditions)  # deterministic fallback order
        treat_tokens = ("covid", "disease", "case", "patient", "stim",
                        "treat", "old", "aged", "tumor", "tumour", "cancer")
        treatment = next(
            (c for c in conds if any(t in c.lower() for t in treat_tokens)), None
        )
        if treatment is not None:
            group1 = treatment
            group2 = next(c for c in conds if c != treatment)
        else:
            group1, group2 = conds[0], conds[1]

        # Get DE method type from wrapper
        de_method = getattr(wrapper, "de_method", "scdistill_bayesian")
        log.info(f"    DE method: {de_method}")

        if de_method == "scdistill_bayesian":
            return self._run_scdistill_bayesian_de(wrapper, adata, group1, group2)
        elif de_method == "scdistill_pseudobulk":
            return self._run_scdistill_pseudobulk_de(wrapper, adata, group1, group2)
        elif de_method == "scvi_native":
            return self._run_scvi_native_de(wrapper, adata, group1, group2)
        elif de_method == "scdisinfact_native":
            return self._run_scdisinfact_native_de(wrapper, adata, group1, group2)
        elif de_method == "pseudobulk":
            return self._run_pseudobulk_de(wrapper, adata, adata_corrected, group1, group2)
        else:
            raise ValueError(f"Unknown DE method: {de_method}")

    def _run_scdistill_bayesian_de(
        self,
        wrapper: BatchCorrectionWrapper,
        adata: AnnData,
        group1: str,
        group2: str,
        idx: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Run scDistill's Bayesian DE analysis with MC Dropout."""
        log = self.logger

        # Call scDistill's Bayesian DE analysis (default is Bayesian)
        # Pass idx for per-celltype DE (subset of cells)
        de_df = wrapper.model.differential_expression(
            groupby=self.config.condition_key,
            group1=group1,
            group2=group2,
            fdr_threshold=self.config.fdr_threshold,
            idx=idx,
        )

        # scDistill uses lfc_mean, already has is_de from FDR control
        delta = de_df["delta"].iloc[0] if "delta" in de_df.columns else None
        if delta:
            log.info(f"    scDistill delta (LFC threshold): {delta:.3f}")

        n_de = de_df["is_de"].sum()
        log.info(f"    DE genes detected: {n_de}")

        # Return full DE results with all columns
        # Add 'lfc' as alias for 'lfc_mean' for backward compatibility
        result_df = de_df.copy()
        result_df["lfc"] = result_df["lfc_mean"]

        # Reorder columns: gene first, then lfc, is_de, then rest
        cols = ["gene", "lfc", "is_de"]
        other_cols = [c for c in result_df.columns if c not in cols]
        result_df = result_df[cols + other_cols]

        return result_df

    def _run_scdistill_pseudobulk_de(
        self,
        wrapper: "BatchCorrectionWrapper",
        adata: AnnData,
        group1: str,
        group2: str,
        idx: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Run scDistill's pseudobulk DE using Distiller.differential_expression.

        idx : optional cell indices (into the full training adata) to restrict
        the analysis to, e.g. a single cell type for per-cell-type DE.
        """
        log = self.logger
        from scdistill.de import PseudobulkConfig

        # Get sample_key for pseudobulk aggregation
        sample_key = self.config.sample_key
        if sample_key not in adata.obs.columns:
            # Fallback to batch_key
            sample_key = self.config.batch_key
            log.warning(f"    sample_key not found, using batch_key: {sample_key}")

        # Call Distiller.differential_expression with PseudobulkConfig
        de_df = wrapper.model.differential_expression(
            groupby=self.config.condition_key,
            group1=group1,
            group2=group2,
            sample_key=sample_key,
            how=PseudobulkConfig(method='wilcoxon', min_cells_per_sample=5),
            fdr_threshold=self.config.fdr_threshold,
            idx=idx,
        )

        # Apply LFC threshold for benchmark evaluation
        lfc_threshold = self.config.lfc_threshold
        de_df["is_de"] = de_df["is_de"] & (de_df["lfc"].abs() >= lfc_threshold)

        n_de = de_df["is_de"].sum()
        log.info(f"    DE genes detected (Wilcoxon, |LFC|>={lfc_threshold}): {n_de}")

        # Return full DE results with all columns
        # Rename 'lfc' to 'lfc_mean' for consistency with other methods
        result_df = de_df.rename(columns={"lfc": "lfc_mean"})

        # Reorder columns: gene first, then key columns
        cols = ["gene", "lfc_mean", "lfc_std", "pval", "fdr", "is_de", "direction"]
        cols = [c for c in cols if c in result_df.columns]
        other_cols = [c for c in result_df.columns if c not in cols]
        result_df = result_df[cols + other_cols]

        return result_df

    def _run_scvi_native_de(
        self,
        wrapper: BatchCorrectionWrapper,
        adata: AnnData,
        group1: str,
        group2: str,
    ) -> pd.DataFrame:
        """Run scVI/scANVI's native differential_expression with mode='change'.

        mode='change' provides:
        - Proper LFC estimation with uncertainty
        - FDR control via posterior probability
        - More reliable DE detection than mode='vanilla'
        """
        log = self.logger
        fdr_target = 0.05

        # Call scVI/scANVI's native DE method with 'change' mode
        de_df = wrapper.model.differential_expression(
            adata,
            groupby=self.config.condition_key,
            group1=group1,
            group2=group2,
            mode='change',
            fdr_target=fdr_target,
            silent=True,
        )

        # mode='change' returns columns:
        # - lfc_mean, lfc_std: LFC estimates (log fold change)
        # - lfc_median: median LFC
        # - is_de_fdr_{fdr}: boolean DE call at given FDR level
        # - bayes_factor: log Bayes factor (positive = DE, negative = not DE)

        # Find is_de column
        is_de_col = f'is_de_fdr_{fdr_target}'
        if is_de_col not in de_df.columns:
            is_de_cols = [c for c in de_df.columns if 'is_de' in c]
            is_de_col = is_de_cols[0] if is_de_cols else None

        if is_de_col is None:
            log.warning("  No is_de column found in scVI DE output")
            is_de = np.zeros(len(de_df), dtype=bool)
        else:
            is_de = de_df[is_de_col].values

        # Get LFC - mode='change' provides lfc_mean directly
        if 'lfc_mean' in de_df.columns:
            lfc = de_df['lfc_mean'].values
        else:
            # Fallback: compute from scale values
            eps = 1e-8
            lfc = np.log2((de_df["scale1"].values + eps) / (de_df["scale2"].values + eps))

        # Get Bayes factor and proba_de for confidence metrics
        bayes_factor = de_df.get("bayes_factor", np.zeros(len(de_df)))
        if isinstance(bayes_factor, pd.Series):
            bayes_factor = bayes_factor.values

        # proba_de: posterior probability of DE (higher = more confident)
        # Use 1 - proba_de as pseudo-FDR for plotting
        proba_de = de_df.get("proba_de", np.full(len(de_df), 0.5))
        if isinstance(proba_de, pd.Series):
            proba_de = proba_de.values

        n_de = is_de.sum()
        log.info(f"    DE genes detected: {n_de} (FDR < {fdr_target})")

        result_df = pd.DataFrame({
            "gene": de_df.index.values,
            "lfc_mean": lfc,
            "bayes_factor": bayes_factor,
            "proba_de": proba_de,
            "is_de": is_de,
        })

        return result_df

    def _run_pseudobulk_de(
        self,
        wrapper: BatchCorrectionWrapper,
        adata: AnnData,
        adata_corrected: AnnData,
        group1: str,
        group2: str,
    ) -> pd.DataFrame:
        """Run pseudobulk DE with DESeq2 on expression data.

        For Raw baseline, uses original raw counts directly (no preprocessing).
        For other methods, uses corrected expression from wrapper.
        """
        log = self.logger

        # Check if this is Raw baseline (no model)
        is_raw = wrapper.method_name.lower() == "raw"

        # Get expression matrix
        X = wrapper.get_corrected_expression(adata_corrected)
        if X is None:
            # Fall back to original expression (for Raw baseline)
            X = adata.X
            if hasattr(X, "toarray"):
                X = X.toarray()
            X = np.asarray(X)
            log.info("    Using original expression for pseudobulk DE")

        # For Raw: use raw counts directly (no log transformation)
        # For other methods: check if log-transformed
        if is_raw:
            log.info("    Using raw counts directly (no preprocessing)")
            X_log = np.log2(X + 1)  # Still need log for pseudobulk aggregation
        elif X.max() > 50:
            log.info("    Applying log2 transformation...")
            X_log = np.log2(X + 1)
        else:
            X_log = X

        # Prepare indices
        condition_col = adata.obs[self.config.condition_key].astype(str)
        idx1 = (condition_col == group1).values
        idx2 = (condition_col == group2).values

        # Get sample labels
        sample_key = self.config.sample_key
        if sample_key in adata.obs.columns:
            sample_labels = adata.obs[sample_key].values
        elif self.config.batch_key in adata.obs.columns:
            sample_labels = adata.obs[self.config.batch_key].values
            log.warning(f"    sample_key '{sample_key}' not found, using batch_key")
        else:
            raise ValueError("Neither sample_key nor batch_key found in adata.obs")

        # Compute pseudobulk and run DESeq2
        de_df = self._run_pseudobulk_deseq2(
            X_log=X_log,
            idx1=idx1,
            idx2=idx2,
            sample_labels=sample_labels,
            gene_names=adata.var_names.values,
        )

        # Apply LFC threshold
        lfc_threshold = self.config.lfc_threshold
        de_df["is_de"] = de_df["is_de"] & (de_df["lfc_mean"].abs() >= lfc_threshold)

        n_de = de_df["is_de"].sum()
        log.info(f"    DE genes detected (DESeq2, |LFC|>={lfc_threshold}): {n_de}")

        return de_df

    def _run_pseudobulk_deseq2(
        self,
        X_log: np.ndarray,
        idx1: np.ndarray,
        idx2: np.ndarray,
        sample_labels: np.ndarray,
        gene_names: np.ndarray,
        min_cells_per_sample: int = 5,
    ) -> pd.DataFrame:
        """Run DESeq2 on pseudobulk data.

        Parameters
        ----------
        X_log : np.ndarray
            Log-transformed expression matrix (n_cells, n_genes).
        idx1, idx2 : np.ndarray
            Boolean masks for group 1 and group 2.
        sample_labels : np.ndarray
            Sample IDs for each cell.
        gene_names : np.ndarray
            Gene names.
        min_cells_per_sample : int
            Minimum cells per sample to include.

        Returns
        -------
        pd.DataFrame
            DE results with columns: gene, lfc_mean, fdr, is_de
        """
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
        import pandas as pd

        log = self.logger

        # Find samples with enough cells
        unique_samples = np.unique(sample_labels)
        samples_g1 = []
        samples_g2 = []

        for sample in unique_samples:
            sample_mask = sample_labels == sample
            n_g1 = np.sum(sample_mask & idx1)
            n_g2 = np.sum(sample_mask & idx2)
            if n_g1 >= min_cells_per_sample:
                samples_g1.append(sample)
            if n_g2 >= min_cells_per_sample:
                samples_g2.append(sample)

        log.info(f"    Group 1: {len(samples_g1)} samples, Group 2: {len(samples_g2)} samples")

        if len(samples_g1) < 2 or len(samples_g2) < 2:
            log.warning("    Insufficient samples for DESeq2 (<2 per group)")
            return pd.DataFrame({
                "gene": gene_names,
                "lfc_mean": np.zeros(len(gene_names)),
                "fdr": np.ones(len(gene_names)),
                "is_de": np.zeros(len(gene_names), dtype=bool),
            })

        # Compute pseudobulk (convert from log2 back to counts)
        def compute_pseudobulk(samples, group_mask):
            pseudobulk = []
            for sample in samples:
                mask = (sample_labels == sample) & group_mask
                if mask.sum() > 0:
                    # Convert from log2(CPM+1) back to counts (approximate)
                    counts = np.power(2, X_log[mask]) - 1
                    pseudobulk.append(counts.mean(axis=0))
            return np.array(pseudobulk)

        pb_g1 = compute_pseudobulk(samples_g1, idx1)
        pb_g2 = compute_pseudobulk(samples_g2, idx2)

        # Combine for DESeq2
        # pydeseq2 expects: counts (samples x genes), metadata (samples x features)
        counts = np.vstack([pb_g1, pb_g2])  # (n_samples, n_genes)
        counts = np.round(counts).astype(int)
        counts = np.maximum(counts, 0)

        # Create unique sample IDs (to avoid duplicates between groups)
        sample_ids = [f"g1_{s}" for s in samples_g1] + [f"g2_{s}" for s in samples_g2]
        conditions = ["group1"] * len(samples_g1) + ["group2"] * len(samples_g2)

        # Create count DataFrame (samples x genes) for pydeseq2
        counts_df = pd.DataFrame(
            counts,
            index=sample_ids,
            columns=gene_names,
        )

        # Create metadata (samples x features)
        metadata = pd.DataFrame({
            "condition": conditions,
        }, index=sample_ids)
        metadata["condition"] = metadata["condition"].astype("category")

        # Run DESeq2
        try:
            dds = DeseqDataSet(
                counts=counts_df,
                metadata=metadata,
                design_factors="condition",
                refit_cooks=True,
                quiet=True,
            )
            dds.deseq2()

            stats = DeseqStats(dds, contrast=["condition", "group1", "group2"], quiet=True)
            stats.summary()

            results = stats.results_df

            # Extract results
            lfc = results["log2FoldChange"].fillna(0).values
            pvals = results["padj"].fillna(1).values
            is_de = pvals < self.config.fdr_threshold

            return pd.DataFrame({
                "gene": gene_names,
                "lfc_mean": lfc,
                "fdr": pvals,
                "is_de": is_de,
            })

        except Exception as e:
            log.warning(f"    DESeq2 failed: {e}")
            return pd.DataFrame({
                "gene": gene_names,
                "lfc_mean": np.zeros(len(gene_names)),
                "fdr": np.ones(len(gene_names)),
                "is_de": np.zeros(len(gene_names), dtype=bool),
            })

    def _run_scdisinfact_native_de(
        self,
        wrapper: BatchCorrectionWrapper,
        adata: AnnData,
        group1: str,
        group2: str,
        idx: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Run scDisInFact native DE using gene_score + LFC threshold.

        DE detection combines two criteria:
        - gene_score > 95th percentile (condition-associated genes, model property)
        - |LFC| >= lfc_threshold (actual expression difference, comparison-specific)

        Parameters
        ----------
        idx : array of int, optional
            Cell indices into the full corrected expression matrix.
            Required when adata is a celltype subset of the full dataset.
        """
        log = self.logger

        # Get gene scores from scDisInFact
        gene_scores = wrapper.get_gene_scores()
        if gene_scores is None:
            log.warning("    Gene scores not available")
            gene_scores = np.zeros(len(adata.var_names))

        log.info(f"    Gene scores range: [{gene_scores.min():.4f}, {gene_scores.max():.4f}]")

        # Compute LFC from corrected expression
        corrected_path = wrapper.temp_dir / "corrected.npy" if wrapper.temp_dir else None
        if corrected_path and corrected_path.exists():
            corrected = np.load(corrected_path)

            # Subset corrected expression if cell indices provided
            if idx is not None:
                corrected = corrected[idx]

            condition_col = adata.obs[self.config.condition_key].astype(str)
            idx1 = (condition_col == group1).values
            idx2 = (condition_col == group2).values

            if corrected.max() > 50:
                corrected = np.log1p(corrected)

            mean1 = corrected[idx1].mean(axis=0)
            mean2 = corrected[idx2].mean(axis=0)
            eps = 1.0
            lfc = np.log2((mean1 + eps) / (mean2 + eps))
        else:
            log.warning("    No corrected expression found, using zeros for LFC")
            lfc = np.zeros(len(adata.var_names))

        # DE detection: gene_score > 95th percentile AND |LFC| >= threshold
        score_threshold = np.percentile(gene_scores, 95)
        lfc_threshold = self.config.lfc_threshold
        is_de = (gene_scores > score_threshold) & (np.abs(lfc) >= lfc_threshold)

        n_de = is_de.sum()
        log.info(f"    Gene score threshold (95th pct): {score_threshold:.4f}")
        log.info(f"    DE genes detected: {n_de} (gene_score > {score_threshold:.4f} & |LFC| >= {lfc_threshold})")

        result_df = pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc_mean": lfc,
            "gene_score": gene_scores,
            "is_de": is_de,
        })

        return result_df

    def _run_per_celltype_de(
        self,
        wrapper: "BatchCorrectionWrapper",
        adata: AnnData,
        adata_corrected: AnnData,
        method_dir: Path,
    ) -> Dict[str, pd.DataFrame]:
        """Run per-celltype DE analysis.

        For each major cell type, run DE between conditions (e.g., covid vs healthy).
        This provides cell type-specific DE genes which are more biologically meaningful.

        Parameters
        ----------
        wrapper : BatchCorrectionWrapper
            Trained model wrapper.
        adata : AnnData
            Original data with metadata.
        adata_corrected : AnnData
            Batch-corrected data.
        method_dir : Path
            Output directory for this method.

        Returns
        -------
        Dict[str, pd.DataFrame]
            Dictionary mapping cell type -> DE results DataFrame.
        """
        log = self.logger
        celltype_key = self.config.celltype_major_key
        condition_key = self.config.condition_key
        major_celltypes = self.config.major_celltypes
        min_cells = self.config.min_cells_per_celltype

        # Check if celltype_major column exists
        if celltype_key not in adata.obs.columns:
            log.warning(f"  Column '{celltype_key}' not found. Skipping per-celltype DE.")
            return {}

        # Get condition groups
        conditions = adata.obs[condition_key].unique()
        if len(conditions) != 2:
            log.warning(f"  Expected 2 conditions, found {len(conditions)}. Skipping per-celltype DE.")
            return {}
        # Order so the disease/treatment group is the LFC numerator
        # (LFC = log2(treatment / control); positive = up in disease/covid).
        # NOTE: a previous reverse-alphabetical sort put "healthy" before "covid"
        # for the COVID dataset, silently inverting every LFC sign. Identify the
        # treatment group explicitly instead.
        conds = sorted(str(c) for c in conditions)  # deterministic fallback order
        treat_tokens = ("covid", "disease", "case", "patient", "stim",
                        "treat", "old", "aged", "tumor", "tumour", "cancer")
        treatment = next(
            (c for c in conds if any(t in c.lower() for t in treat_tokens)), None
        )
        if treatment is not None:
            group1 = treatment
            group2 = next(c for c in conds if c != treatment)
        else:
            group1, group2 = conds[0], conds[1]

        log.info(f"  Running per-celltype DE ({group1} vs {group2})...")
        log.info(f"    Cell types: {major_celltypes}")

        # Create output directory for per-celltype DE
        de_dir = method_dir / "de_per_celltype"
        de_dir.mkdir(parents=True, exist_ok=True)

        de_results = {}
        summary_rows = []

        for celltype in major_celltypes:
            # Subset to this cell type
            mask = adata.obs[celltype_key] == celltype
            n_cells = mask.sum()

            if n_cells == 0:
                log.info(f"    [{celltype}] No cells found, skipping")
                continue

            # Check minimum cells per condition
            n_g1 = ((adata.obs[celltype_key] == celltype) & (adata.obs[condition_key] == group1)).sum()
            n_g2 = ((adata.obs[celltype_key] == celltype) & (adata.obs[condition_key] == group2)).sum()

            if n_g1 < min_cells or n_g2 < min_cells:
                log.info(f"    [{celltype}] Insufficient cells ({n_g1}/{n_g2}), skipping")
                continue

            log.info(f"    [{celltype}] {n_cells} cells ({n_g1} {group1}, {n_g2} {group2})")

            try:
                # Subset data
                adata_ct = adata[mask].copy()
                adata_corrected_ct = adata_corrected[mask].copy() if adata_corrected is not None else None

                # Get cell indices for this cell type (for scDistill)
                cell_idx = np.where(mask)[0]

                # Run DE for this cell type
                de_method = wrapper.de_method

                if de_method == "scdistill_bayesian":
                    # Pass cell indices to scDistill for proper subsetting
                    de_df = self._run_scdistill_bayesian_de(wrapper, adata_ct, group1, group2, idx=cell_idx)
                elif de_method == "scdistill_pseudobulk":
                    # Pass cell indices so sample-level Wilcoxon runs within this cell type
                    de_df = self._run_scdistill_pseudobulk_de(wrapper, adata_ct, group1, group2, idx=cell_idx)
                elif de_method == "scvi_native":
                    de_df = self._run_scvi_native_de(wrapper, adata_ct, group1, group2)
                elif de_method == "scdisinfact_native":
                    # Pass cell indices for proper subsetting of corrected.npy
                    de_df = self._run_scdisinfact_native_de(wrapper, adata_ct, group1, group2, idx=cell_idx)
                elif de_method == "pseudobulk":
                    de_df = self._run_pseudobulk_de(wrapper, adata_ct, adata_corrected_ct, group1, group2)
                else:
                    log.warning(f"    Unknown DE method: {de_method}")
                    continue

                if len(de_df) > 0:
                    # Count DE genes (use lfc_mean for consistency)
                    lfc_col = "lfc_mean" if "lfc_mean" in de_df.columns else "lfc"
                    n_de = de_df["is_de"].sum()
                    n_up = ((de_df["is_de"]) & (de_df[lfc_col] > 0)).sum()
                    n_down = ((de_df["is_de"]) & (de_df[lfc_col] < 0)).sum()

                    log.info(f"      DE genes: {n_de} (up: {n_up}, down: {n_down})")

                    # Add celltype column
                    de_df["celltype"] = celltype

                    # Save per-celltype DE results
                    output_path = de_dir / f"de_{celltype}.csv"
                    de_df.to_csv(output_path, index=False)

                    de_results[celltype] = de_df

                    # Summary row
                    summary_rows.append({
                        "celltype": celltype,
                        "n_cells": n_cells,
                        f"n_{group1}": n_g1,
                        f"n_{group2}": n_g2,
                        "n_de": n_de,
                        "n_up": n_up,
                        "n_down": n_down,
                    })

            except Exception as e:
                log.warning(f"    [{celltype}] DE failed: {e}")
                continue

        # Save summary
        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            summary_path = de_dir / "de_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            log.info(f"  Saved per-celltype DE summary to {summary_path}")

            # Also save combined DE results
            if de_results:
                combined_df = pd.concat(de_results.values(), ignore_index=True)
                combined_path = de_dir / "de_combined.csv"
                combined_df.to_csv(combined_path, index=False)
                log.info(f"  Saved combined per-celltype DE to {combined_path}")

        return de_results

    def _save_results(self, results_df: pd.DataFrame) -> None:
        """Save results to disk."""
        log = self.logger
        if self.config.results_dir is None:
            return

        results_dir = self.config.results_dir
        results_dir.mkdir(parents=True, exist_ok=True)

        summary_path = results_dir / "benchmark_summary.csv"
        public_cols = [c for c in results_df.columns if not c.startswith("_")]
        results_df[public_cols].to_csv(summary_path, index=False)
        log.info(f"Summary saved to {summary_path}")

        detailed = []
        for _, row in results_df.iterrows():
            entry = {k: v for k, v in row.items() if not k.startswith("_")}
            for key, val in entry.items():
                if isinstance(val, (np.integer, np.floating)):
                    entry[key] = float(val)
                if isinstance(val, float) and np.isnan(val):
                    entry[key] = None
            detailed.append(entry)

        json_path = results_dir / "benchmark_results.json"
        with open(json_path, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "config": self.config.to_dict(),
                "results": detailed,
            }, f, indent=2)

    def _print_summary(self, results_df: pd.DataFrame) -> None:
        """Print summary table."""
        log = self.logger
        log.info("=" * 60)
        log.info("BENCHMARK SUMMARY")
        log.info("=" * 60)

        key_cols = ["method"]
        for col in ["de_precision", "de_recall", "de_f1", "de_direction",
                    "batch_correction", "bio_conservation", "total",
                    "training_time"]:
            if col in results_df.columns:
                key_cols.append(col)

        if len(key_cols) > 1:
            display_df = results_df[key_cols].copy()
            for col in display_df.columns:
                if col != "method" and display_df[col].dtype in [np.float64, np.float32]:
                    display_df[col] = display_df[col].apply(
                        lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"
                    )
            log.info("\n" + display_df.to_string(index=False))
        else:
            log.info("\n" + results_df.to_string())


def run_benchmark_cli(
    config_cls: Type[BenchmarkConfigBase],
    wrappers: Dict[str, Type[BatchCorrectionWrapper]],
    data_loader: Optional[Callable[[BenchmarkConfigBase], AnnData]] = None,
) -> None:
    """CLI entry point for running benchmarks.

    Arguments
    ---------
    --input : str (required)
        Path to input h5ad file.
    --output-dir : str (required)
        Output base directory for results and logs.
    --methods : str
        Comma-separated list of methods to run.
    --force-rerun : flag
        Force retraining all models (ignore cache).

    Parameters
    ----------
    config_cls : Type[BenchmarkConfigBase]
        Configuration class to use.
    wrappers : Dict[str, Type[BatchCorrectionWrapper]]
        Dictionary mapping method names to wrapper classes.
    data_loader : Callable, optional
        Custom data loader function. If not provided, loads from --input.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run batch correction benchmark")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input h5ad file")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output base directory for results and logs")
    parser.add_argument("--methods", type=str, default=None,
                        help="Comma-separated list of methods to run")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Force retraining all models (ignore cache)")
    parser.add_argument("--pca-method", type=str, default="standard",
                        choices=["standard", "pearson_residuals"],
                        help="PCA method for scDistill (standard or pearson_residuals)")
    parser.add_argument("--per-celltype-de", action="store_true",
                        help="Run per-celltype DE detection (requires celltype_major column)")
    parser.add_argument("--celltype-major-key", type=str, default="celltype_major",
                        help="Column name for harmonized cell types")
    parser.add_argument("--no-metrics", action="store_true",
                        help="Skip scib-metrics computation (enabled by default)")
    parser.add_argument("--de-only", action="store_true",
                        help="Only recompute DE results (skip training and scib-metrics)")

    args = parser.parse_args()
    config = config_cls()

    # Set output directory
    config.results_dir = Path(args.output_dir)

    # Set PCA method for scDistill
    config.pca_method = args.pca_method

    # Set per-celltype DE options
    if args.per_celltype_de:
        config.run_per_celltype_de = True
    config.celltype_major_key = args.celltype_major_key

    # Set metrics computation (enabled by default)
    config.compute_metrics = not args.no_metrics

    # Set DE-only mode
    if args.de_only:
        config.de_only = True
        config.compute_metrics = False  # Skip metrics in de_only mode

    # Set data directory from input path
    input_path = Path(args.input)
    config.data_dir = input_path.parent

    if args.methods:
        methods = [m.strip().lower() for m in args.methods.split(",")]
    else:
        methods = config.methods

    # Load data
    if data_loader is not None:
        adata = data_loader(config)
    else:
        adata = sc.read_h5ad(input_path)

    runner = BenchmarkRunner(config, wrappers)
    runner.run(adata=adata, methods=methods, use_cache=not args.force_rerun)
