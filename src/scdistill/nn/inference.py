"""Inference utilities for encoder/decoder models."""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn


def get_corrected_expression(
    encoder: nn.Module,
    decoder: nn.Module,
    X_input: np.ndarray,
    device: str = "cpu",
    batch_size: int = 2048,
    batch_labels: np.ndarray | None = None,
    sample_labels: np.ndarray | None = None,
    condition_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Get batch-corrected expression while preserving observed gene signal.

    The student decoder estimates the expression translation from each cell's
    observed batch to the mean prediction across batches. This translation is
    applied to the observed log-CPM values, preserving their gene-specific
    residuals, then each cell is closed back to the CPM simplex. The same
    full-dose translation is used for every design; condition and sample labels
    are required to validate the design metadata, not to select a correction
    dose.

    Parameters
    ----------
    encoder : nn.Module
        Trained encoder model.
    decoder : nn.Module
        Trained decoder model.
    X_input : np.ndarray or sparse matrix
        Normalized expression matrix for encoder input (n_cells, n_genes).
        Expected to be in log2(CPM+1) scale.
    device : str, default="cpu"
        Device for model inference.
    batch_size : int, default=2048
        Batch size for inference.
    batch_labels, sample_labels, condition_labels : np.ndarray
        Encoded batch, sample, and condition label for each cell. All are
        required to validate the experiment design metadata.
    Returns
    -------
    X_corrected : np.ndarray
        Batch-corrected expression in log2(CPM+1) scale (n_cells, n_genes).
    """
    observed_delta = get_decoder_translation(
        encoder=encoder,
        decoder=decoder,
        X_input=X_input,
        device=device,
        batch_size=batch_size,
        batch_labels=batch_labels,
        sample_labels=sample_labels,
        condition_labels=condition_labels,
    )
    # Close each mini-batch in place so the float64 temporaries stay small.
    for i in range(0, X_input.shape[0], batch_size):
        raw = _to_dense(X_input[i:i + batch_size]).astype(np.float32, copy=False)
        observed_delta[i:i + batch_size] = _close_log_cpm_simplex(
            raw + observed_delta[i:i + batch_size]
        )
    return observed_delta


def get_decoder_translation(
    encoder: nn.Module,
    decoder: nn.Module,
    X_input: np.ndarray,
    device: str = "cpu",
    batch_size: int = 2048,
    batch_labels: np.ndarray | None = None,
    sample_labels: np.ndarray | None = None,
    condition_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate neutral-minus-observed decoder shifts in log2(CPM+1) space."""
    n_cells, n_genes = X_input.shape
    if batch_labels is None or sample_labels is None or condition_labels is None:
        raise ValueError(
            "batch_labels, sample_labels, and condition_labels are required "
            "to validate the design metadata"
        )
    batch_labels = np.asarray(batch_labels, dtype=np.int64)
    if batch_labels.shape != (n_cells,):
        raise ValueError("batch_labels must have one entry per input cell")
    if np.any(batch_labels < 0):
        raise ValueError("batch_labels cannot contain negative codes")
    _validate_sample_metadata(batch_labels, sample_labels, condition_labels, n_cells)

    # Move models to device and set eval mode after validating the metadata.
    encoder.to(device)
    decoder.to(device)
    encoder.eval()
    decoder.eval()
    use_cuda = device != "cpu"

    n_batches = int(getattr(decoder, "n_batches", int(batch_labels.max()) + 1))
    if batch_labels.max() >= n_batches:
        raise ValueError("batch_labels contain a code outside the decoder's batch range")
    observed_delta = np.empty((n_cells, n_genes), dtype=np.float32)

    with torch.inference_mode():
        for i in range(0, n_cells, batch_size):
            end_idx = min(i + batch_size, n_cells)
            X_batch = _to_dense(X_input[i:end_idx])

            # Transfer to device (non_blocking for GPU)
            X_tensor = torch.from_numpy(np.asarray(X_batch, dtype=np.float32))
            X_tensor = X_tensor.to(device, non_blocking=use_cuda)

            z = encoder(X_tensor)
            observed = torch.as_tensor(
                batch_labels[i:end_idx], dtype=torch.long, device=device
            )
            actual_cpm = decoder.get_rho(z, batch=observed) * 1e6
            neutral_cpm = torch.zeros_like(actual_cpm)
            for batch in range(n_batches):
                override = torch.full(
                    (X_tensor.shape[0],), batch, dtype=torch.long, device=device
                )
                neutral_cpm += decoder.get_rho(z, batch=override) * (1e6 / n_batches)

            actual = torch.log2(actual_cpm + 1)
            neutral = torch.log2(neutral_cpm + 1)
            observed_delta[i:end_idx] = (neutral - actual).cpu().numpy()

    return observed_delta


def _validate_sample_metadata(
    batch_labels: np.ndarray,
    sample_labels: np.ndarray,
    condition_labels: np.ndarray,
    n_cells: int,
) -> None:
    """Validate label lengths and that each biological sample has one design."""
    sample_labels = np.asarray(sample_labels)
    condition_labels = np.asarray(condition_labels)
    if sample_labels.shape != (n_cells,) or condition_labels.shape != (n_cells,):
        raise ValueError("sample_labels and condition_labels must match input cells")

    designs = pd.DataFrame({
        "sample": sample_labels.astype(str),
        "batch": np.asarray(batch_labels),
        "condition": condition_labels.astype(str),
    }).drop_duplicates()
    if designs["sample"].duplicated().any():
        raise ValueError("each sample must map to exactly one batch and condition")


def _to_dense(X) -> np.ndarray:
    """Convert to dense array if sparse."""
    return X.toarray() if sp.issparse(X) else np.asarray(X)


def _close_log_cpm_simplex(expression: np.ndarray) -> np.ndarray:
    """Close log2(CPM+1) rows to a one-million-CPM simplex."""
    cpm = np.maximum(np.exp2(np.asarray(expression, dtype=np.float64)) - 1.0, 0.0)
    totals = cpm.sum(axis=1, keepdims=True)
    normalized = np.divide(
        cpm * 1e6,
        totals,
        out=np.zeros_like(cpm),
        where=totals > 0,
    )
    return np.log2(normalized + 1.0).astype(np.float32)
