"""Evaluation module for scDistill.

This module provides comprehensive evaluation metrics for batch correction,
extending scib-metrics with Covariate Conservation metrics.

Three metric categories:
1. Batch Correction: iLISI, KBET, Graph connectivity, PCR, Silhouette batch
2. Bio Conservation: NMI, ARI, Silhouette label, cLISI, Isolated labels
3. Covariate Conservation: Condition ASW, Variance Preservation, DEG overlap, Effect Correlation

Example
-------
>>> from scdistill.evaluation import DistillBenchmarker, CovariateConservation
>>>
>>> bm = DistillBenchmarker(
...     adata,
...     batch_key="batch",
...     label_key="cell_type",
...     condition_key="condition",
...     embedding_obsm_keys=["Harmony_Teacher", "Harmony_Student"],
... )
>>> bm.benchmark()
>>> df = bm.get_results()
>>> bm.plot_results_table()
"""

from .covariate import (
    CovariateConservation,
    compute_condition_asw,
    compute_variance_preservation,
    compute_variance_preservation_per_celltype,
    compute_effect_correlation_per_celltype,
    compute_deg_overlap,
    compute_effect_correlation,
    compute_all_covariate_metrics,
    # Ground truth metrics
    compute_deg_f1_vs_ground_truth,
    compute_expression_correlation,
    compute_batch_removal_score,
    # Effect size preservation metrics (NEW)
    compute_effect_size_preservation,
    compute_marker_preservation,
    compute_effect_variance_by_magnitude,
)
from .simulation import (
    generate_simulation_data,
    load_simulation_data,
    regenerate_existing_scenario,
)
from .benchmarker import DistillBenchmarker
from .visualization import (
    plot_results_table,
    plot_teacher_student_comparison,
    create_summary_figure,
)
from .metrics import (
    compute_all_metrics,
    compute_silhouette_batch,
    compute_ilisi,
    compute_nmi_ari,
    compute_silhouette_label,
    # Additional scib-metrics
    compute_kbet,
    compute_graph_connectivity,
    compute_pcr,
    compute_clisi,
    compute_isolated_labels,
    SCIB_AVAILABLE,
)

__all__ = [
    # Covariate Conservation
    "CovariateConservation",
    "compute_condition_asw",
    "compute_variance_preservation",
    "compute_variance_preservation_per_celltype",
    "compute_effect_correlation_per_celltype",
    "compute_deg_overlap",
    "compute_effect_correlation",
    "compute_all_covariate_metrics",
    "compute_deg_f1_vs_ground_truth",
    "compute_expression_correlation",
    "compute_batch_removal_score",
    # Effect size preservation metrics (NEW)
    "compute_effect_size_preservation",
    "compute_marker_preservation",
    "compute_effect_variance_by_magnitude",
    # Simulation
    "generate_simulation_data",
    "load_simulation_data",
    "regenerate_existing_scenario",
    # Benchmarker
    "DistillBenchmarker",
    # Visualization
    "plot_results_table",
    "plot_teacher_student_comparison",
    "create_summary_figure",
    # scib-metrics wrappers
    "compute_all_metrics",
    "compute_silhouette_batch",
    "compute_ilisi",
    "compute_kbet",
    "compute_graph_connectivity",
    "compute_pcr",
    "compute_nmi_ari",
    "compute_silhouette_label",
    "compute_clisi",
    "compute_isolated_labels",
    "SCIB_AVAILABLE",
]
