"""Differential expression module for scDistill.

By default, the module empirically blends decoder-predicted and
condition-adjusted sample-level batch shifts, then sums expected counts
reconstructed from corrected CPM and observed cell library sizes. The sums
are rounded to integers and tested with DESeq2, which estimates median-ratio
size factors. ``mode="wilcoxon"`` instead uses the standard decoder correction
and averages corrected log2(CPM+1) expression within each biological sample,
then compares groups with the Wilcoxon rank-sum test. Both modes use
Benjamini-Hochberg FDR correction. A gene is called DE when
``fdr < fdr_threshold`` and ``|lfc| >= lfc_threshold`` (default 0.2).

Example
-------
>>> # Using Distiller's wrapper (recommended)
>>> de_results = model.differential_expression(
...     groupby="condition",
...     group1="treated",
...     group2="control",
...     sample_key="patient_id",
... )

>>> # Standard decoder correction and Wilcoxon test on sample means
>>> wilcoxon_results = model.differential_expression(
...     groupby="condition",
...     group1="treated",
...     group2="control",
...     sample_key="patient_id",
...     mode="wilcoxon",
... )

>>> # Direct API
>>> from scdistill.de import differential_expression, PseudobulkConfig
>>> results = differential_expression(
...     idx1=treated_idx,
...     idx2=control_idx,
...     gene_names=genes,
...     encoder=model.encoder,
...     decoder=model.decoder,
...     X_input=X_input,
...     sample_labels=samples,
...     how=PseudobulkConfig(),
... )
"""

from .differential_expression import (
    differential_expression,
    PseudobulkConfig,
)

__all__ = [
    'differential_expression',
    'PseudobulkConfig',
]
