"""Differential Expression module for scDistill.

Provides two DE analysis methods:

1. **pseudobulk** (default): Sample-level pseudobulk DE analysis with proper
   statistical testing. Recommended for most use cases.

2. **bayesian**: Cell-level Bayesian DE (not recommended).

Example
-------
>>> from scdistill.de import differential_expression, PseudobulkConfig
>>>
>>> # Default pseudobulk analysis
>>> results = differential_expression(
...     X_corrected=X,
...     idx1=healthy_mask,
...     idx2=disease_mask,
...     gene_names=genes,
...     sample_labels=samples,
... )
>>>
>>> # With custom config
>>> results = differential_expression(
...     X_corrected=X,
...     idx1=healthy_mask,
...     idx2=disease_mask,
...     gene_names=genes,
...     sample_labels=samples,
...     how=PseudobulkConfig(method='deseq2'),
... )
"""

from .differential_expression import (
    differential_expression,
    PseudobulkConfig,
    BayesianConfig,
)

__all__ = [
    'differential_expression',
    'PseudobulkConfig',
    'BayesianConfig',
]
