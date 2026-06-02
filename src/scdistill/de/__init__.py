"""Differential Expression module for scDistill.

Provides a single consolidated DE method: **pseudobulk + DESeq2**. Cells are
aggregated into per-sample pseudobulk profiles using the trained
encoder/decoder, then DESeq2 (negative-binomial) testing is applied at the
sample level. A gene is called DE when ``fdr < fdr_threshold`` AND
``|lfc| >= lfc_threshold`` (default 0.2, matching the manuscript).

Example
-------
>>> # Using Distiller's wrapper (recommended)
>>> de_results = model.differential_expression(
...     groupby="condition",
...     group1="treated",
...     group2="control",
...     sample_key="patient_id",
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
