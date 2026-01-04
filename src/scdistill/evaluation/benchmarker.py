"""DistillBenchmarker for comprehensive evaluation.

This module provides the main benchmarking class that computes
batch correction, bio conservation, and covariate conservation metrics.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Union, Any
from anndata import AnnData
from dataclasses import dataclass

from .covariate import (
    CovariateConservation,
    compute_condition_asw,
    compute_variance_preservation,
    compute_deg_overlap,
    compute_effect_correlation,
)
from .metrics import compute_all_metrics, SCIB_AVAILABLE


@dataclass
class EmbeddingData:
    """Container for embedding data with metadata."""
    embedding: np.ndarray
    name: str
    is_teacher: bool = False
    teacher_name: Optional[str] = None  # For student, which teacher it learned from


class DistillBenchmarker:
    """Comprehensive benchmarker for scDistill evaluation.

    Computes three categories of metrics:
    1. Batch Correction: iLISI, KBET, Graph connectivity, PCR, Silhouette batch
    2. Bio Conservation: NMI, ARI, Silhouette label, cLISI, Isolated labels
    3. Covariate Conservation: Condition ASW, Variance Preservation, DEG overlap, Effect Correlation

    Parameters
    ----------
    adata : AnnData
        AnnData object with cells.
    batch_key : str
        Key in adata.obs for batch labels.
    label_key : str
        Key in adata.obs for cell type labels.
    condition_key : str, optional
        Key in adata.obs for condition labels (for covariate metrics).
    embedding_obsm_keys : list of str, optional
        Keys in adata.obsm containing embeddings to evaluate.
    embedding_dict : dict, optional
        Dictionary mapping names to embedding arrays.
    expression_original : np.ndarray, optional
        Original expression matrix for expression-level metrics.
    expression_dict : dict, optional
        Dictionary mapping names to corrected expression arrays.
    covariate_config : CovariateConservation, optional
        Configuration for covariate metrics.

    Examples
    --------
    >>> bm = DistillBenchmarker(
    ...     adata,
    ...     batch_key="batch",
    ...     label_key="cell_type",
    ...     condition_key="condition",
    ...     embedding_obsm_keys=["X_harmony", "X_scvi"],
    ... )
    >>> bm.benchmark()
    >>> df = bm.get_results()
    >>> bm.plot_results_table()
    """

    def __init__(
        self,
        adata: AnnData,
        batch_key: str,
        label_key: str,
        condition_key: Optional[str] = None,
        embedding_obsm_keys: Optional[List[str]] = None,
        embedding_dict: Optional[Dict[str, np.ndarray]] = None,
        expression_original: Optional[np.ndarray] = None,
        expression_dict: Optional[Dict[str, np.ndarray]] = None,
        covariate_config: Optional[CovariateConservation] = None,
    ):
        self.adata = adata
        self.batch_key = batch_key
        self.label_key = label_key
        self.condition_key = condition_key
        self.covariate_config = covariate_config or CovariateConservation()

        # Collect embeddings
        self.embeddings: Dict[str, np.ndarray] = {}

        if embedding_obsm_keys:
            for key in embedding_obsm_keys:
                if key in adata.obsm:
                    self.embeddings[key] = adata.obsm[key]
                else:
                    print(f"Warning: {key} not found in adata.obsm")

        if embedding_dict:
            self.embeddings.update(embedding_dict)

        # Expression data
        self.expression_original = expression_original
        self.expression_dict = expression_dict or {}

        # Results storage
        self._results: Optional[pd.DataFrame] = None
        self._detailed_results: Dict[str, Dict[str, Any]] = {}

    def benchmark(
        self,
        batch_metrics: bool = True,
        bio_metrics: bool = True,
        covariate_metrics: bool = True,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Run all benchmarks.

        Parameters
        ----------
        batch_metrics : bool, default=True
            Compute batch correction metrics.
        bio_metrics : bool, default=True
            Compute biological conservation metrics.
        covariate_metrics : bool, default=True
            Compute covariate conservation metrics.
        verbose : bool, default=True
            Print progress.

        Returns
        -------
        results : pd.DataFrame
            DataFrame with all metrics.
        """
        all_results = []

        for name, embedding in self.embeddings.items():
            if verbose:
                print(f"Evaluating: {name}", flush=True)

            result = {'method': name}

            # Store embedding temporarily
            temp_key = f"_temp_{name}"
            self.adata.obsm[temp_key] = embedding

            # Batch correction metrics
            if batch_metrics:
                if verbose:
                    print(f"  Computing batch metrics...", flush=True)
                batch_results = self._compute_batch_metrics(temp_key)
                result.update(batch_results)

            # Bio conservation metrics
            if bio_metrics:
                if verbose:
                    print(f"  Computing bio metrics...", flush=True)
                bio_results = self._compute_bio_metrics(temp_key)
                result.update(bio_results)

            # Covariate conservation metrics
            if covariate_metrics and self.condition_key:
                if verbose:
                    print(f"  Computing covariate metrics...", flush=True)
                cov_results = self._compute_covariate_metrics(name, embedding)
                result.update(cov_results)

            # Clean up
            del self.adata.obsm[temp_key]

            all_results.append(result)
            self._detailed_results[name] = result

            if verbose:
                print(f"  Done.", flush=True)

        self._results = pd.DataFrame(all_results)
        return self._results

    def _compute_batch_metrics(self, embedding_key: str) -> Dict[str, float]:
        """Compute batch correction metrics using scib-metrics."""
        results = {}

        if not SCIB_AVAILABLE:
            print("Warning: scib-metrics not available. Using sklearn fallback.")
            # Fallback: simple silhouette
            from sklearn.metrics import silhouette_score
            X = self.adata.obsm[embedding_key]
            labels = self.adata.obs[self.batch_key].values
            try:
                score = silhouette_score(X, labels)
                results['silhouette_batch'] = (1 - score) / 2  # Convert to 0-1, lower is better
            except Exception:
                results['silhouette_batch'] = np.nan
            return results

        from .metrics import (
            compute_silhouette_batch,
            compute_ilisi,
            compute_graph_connectivity,
        )

        try:
            results['silhouette_batch'] = compute_silhouette_batch(
                self.adata, self.batch_key, embedding_key
            )
        except Exception as e:
            print(f"    Warning: silhouette_batch failed: {e}")
            results['silhouette_batch'] = np.nan

        try:
            results['ilisi'] = compute_ilisi(
                self.adata, self.batch_key, embedding_key
            )
        except Exception as e:
            print(f"    Warning: ilisi failed: {e}")
            results['ilisi'] = np.nan

        try:
            results['graph_connectivity'] = compute_graph_connectivity(
                self.adata, self.label_key, embedding_key
            )
        except Exception as e:
            print(f"    Warning: graph_connectivity failed: {e}")
            results['graph_connectivity'] = np.nan

        return results

    def _compute_bio_metrics(self, embedding_key: str) -> Dict[str, float]:
        """Compute biological conservation metrics using scib-metrics."""
        results = {}

        if not SCIB_AVAILABLE:
            # Fallback: simple silhouette for labels
            from sklearn.metrics import silhouette_score
            X = self.adata.obsm[embedding_key]
            labels = self.adata.obs[self.label_key].values
            try:
                score = silhouette_score(X, labels)
                results['silhouette_label'] = (score + 1) / 2  # Convert to 0-1
            except Exception:
                results['silhouette_label'] = np.nan
            return results

        from .metrics import (
            compute_nmi_ari,
            compute_silhouette_label,
            compute_clisi,
        )

        try:
            nmi_ari = compute_nmi_ari(self.adata, self.label_key, embedding_key)
            results['nmi'] = nmi_ari['nmi']
            results['ari'] = nmi_ari['ari']
        except Exception as e:
            print(f"    Warning: nmi_ari failed: {e}")
            results['nmi'] = np.nan
            results['ari'] = np.nan

        try:
            results['silhouette_label'] = compute_silhouette_label(
                self.adata, self.label_key, embedding_key
            )
        except Exception as e:
            print(f"    Warning: silhouette_label failed: {e}")
            results['silhouette_label'] = np.nan

        try:
            results['clisi'] = compute_clisi(
                self.adata, self.label_key, embedding_key
            )
        except Exception as e:
            print(f"    Warning: clisi failed: {e}")
            results['clisi'] = np.nan

        return results

    def _compute_covariate_metrics(
        self,
        name: str,
        embedding: np.ndarray,
    ) -> Dict[str, float]:
        """Compute covariate conservation metrics."""
        results = {}
        condition_labels = self.adata.obs[self.condition_key].values

        # Embedding-level: Condition ASW
        if self.covariate_config.condition_asw:
            try:
                results['condition_asw'] = compute_condition_asw(
                    embedding, condition_labels
                )
            except Exception as e:
                print(f"    Warning: condition_asw failed: {e}")
                results['condition_asw'] = np.nan

        # Expression-level metrics (only if expression data available)
        X_corrected = self.expression_dict.get(name)
        if X_corrected is not None and self.expression_original is not None:
            # Variance preservation
            if self.covariate_config.variance_preservation:
                try:
                    results['variance_preservation'] = compute_variance_preservation(
                        self.expression_original, X_corrected, condition_labels
                    )
                except Exception as e:
                    print(f"    Warning: variance_preservation failed: {e}")
                    results['variance_preservation'] = np.nan

            # DEG overlap
            if self.covariate_config.deg_overlap:
                try:
                    deg_results = compute_deg_overlap(
                        self.expression_original, X_corrected, condition_labels
                    )
                    results['deg_f1'] = deg_results['f1']
                except Exception as e:
                    print(f"    Warning: deg_overlap failed: {e}")
                    results['deg_f1'] = np.nan

            # Effect correlation
            if self.covariate_config.effect_correlation:
                try:
                    effect_results = compute_effect_correlation(
                        self.expression_original, X_corrected, condition_labels
                    )
                    results['effect_correlation'] = effect_results['pearson_r']
                except Exception as e:
                    print(f"    Warning: effect_correlation failed: {e}")
                    results['effect_correlation'] = np.nan

        return results

    def get_results(self, category: Optional[str] = None) -> pd.DataFrame:
        """Get benchmark results.

        Parameters
        ----------
        category : str, optional
            Filter by category: 'batch', 'bio', or 'covariate'.

        Returns
        -------
        results : pd.DataFrame
            Results DataFrame.
        """
        if self._results is None:
            raise ValueError("Run benchmark() first.")

        if category is None:
            return self._results

        batch_cols = ['method', 'silhouette_batch', 'ilisi', 'kbet', 'graph_connectivity', 'pcr']
        bio_cols = ['method', 'nmi', 'ari', 'silhouette_label', 'clisi', 'isolated_labels']
        cov_cols = ['method', 'condition_asw', 'variance_preservation', 'deg_f1', 'effect_correlation']

        if category == 'batch':
            cols = [c for c in batch_cols if c in self._results.columns]
        elif category == 'bio':
            cols = [c for c in bio_cols if c in self._results.columns]
        elif category == 'covariate':
            cols = [c for c in cov_cols if c in self._results.columns]
        else:
            raise ValueError(f"Unknown category: {category}")

        return self._results[cols]

    def plot_results_table(
        self,
        save_path: Optional[str] = None,
        figsize: tuple = (14, 8),
    ):
        """Plot results as a formatted table.

        Parameters
        ----------
        save_path : str, optional
            Path to save figure.
        figsize : tuple, default=(14, 8)
            Figure size.
        """
        from .visualization import plot_results_table
        return plot_results_table(
            self._results,
            save_path=save_path,
            figsize=figsize,
        )

    def compare_teacher_student(
        self,
        teacher_names: List[str],
        student_names: List[str],
    ) -> pd.DataFrame:
        """Compare teacher vs student performance.

        Parameters
        ----------
        teacher_names : list of str
            Names of teacher embeddings.
        student_names : list of str
            Names of student embeddings.

        Returns
        -------
        comparison : pd.DataFrame
            Comparison table with differences.
        """
        if self._results is None:
            raise ValueError("Run benchmark() first.")

        comparisons = []
        for teacher, student in zip(teacher_names, student_names):
            teacher_row = self._results[self._results['method'] == teacher].iloc[0]
            student_row = self._results[self._results['method'] == student].iloc[0]

            comp = {'teacher': teacher, 'student': student}
            for col in self._results.columns:
                if col == 'method':
                    continue
                t_val = teacher_row[col]
                s_val = student_row[col]
                if pd.notna(t_val) and pd.notna(s_val):
                    comp[f'{col}_teacher'] = t_val
                    comp[f'{col}_student'] = s_val
                    comp[f'{col}_diff'] = s_val - t_val

            comparisons.append(comp)

        return pd.DataFrame(comparisons)

    def __repr__(self) -> str:
        n_embeddings = len(self.embeddings)
        status = "benchmarked" if self._results is not None else "not run"
        return f"DistillBenchmarker(n_embeddings={n_embeddings}, {status})"
