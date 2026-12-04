"""Frozen AutoTF mixture used in the PBMC benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse
from scipy.special import ndtri, softmax

from .scoring import _build_smoothing_operator


# Benchmark lock, in order: Ridge, GeneralTF, own RNA, neighborhood RNA.
_EXPERT_WEIGHTS = softmax([-0.0951378808320565, -0.22556018111120327, 0.06372950959211296, 0.0])


def _normal_scores(channels: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Calibrate each channel against reference cells, retaining ties and tails."""
    flat = channels.reshape(len(channels), -1)
    scores = np.full(flat.shape, np.nan)
    for column in range(flat.shape[1]):
        values = flat[:, column]
        valid = np.isfinite(values)
        baseline = np.sort(values[reference & valid])
        if len(baseline) < 8:
            continue
        observed = values[valid]
        left = np.searchsorted(baseline, observed, side="left")
        right = np.searchsorted(baseline, observed, side="right")
        quantile = (0.5 * (left + right) + 0.5) / (len(baseline) + 1)
        span = max(
            float(np.quantile(baseline, 0.9) - np.quantile(baseline, 0.1)),
            float(np.std(baseline)),
            0.05,
        )
        tail = 0.015 * np.arcsinh((observed - np.median(baseline)) / span)
        scores[valid, column] = ndtri(quantile) + tail
    return np.clip(scores.reshape(channels.shape), -4, 4)


def auto_tf(
    ridge: np.ndarray,
    general: np.ndarray,
    normalized,
    genes: pd.Index,
    factors: pd.Index,
    fit_mask: np.ndarray,
    counts,
    graph=None,
    *,
    smooth_weight: float = 0.5,
    n_steps: int = 1,
    reference_groups=None,
) -> np.ndarray:
    """Return one AutoTF score per cell and factor on the supplied axes."""
    n_cells, n_genes = counts.shape
    detected = np.asarray(counts.getnnz(axis=1)).ravel()
    has_counts = detected > 0
    reference = fit_mask & has_counts
    quality_ok = (detected >= 100) if n_genes >= 5000 else has_counts
    if reference_groups is None:
        groups = [np.arange(n_cells)]
    else:
        codes = pd.factorize(reference_groups, sort=False, use_na_sentinel=False)[0]
        groups = [np.flatnonzero(codes == group) for group in np.unique(codes)]
    groups = [rows for rows in groups if reference[rows].sum() >= 12]

    smoothing = None
    if graph is not None and n_steps > 0 and smooth_weight > 0:
        graph_only = AnnData(
            X=sparse.csr_matrix((n_cells, 0)),
            obsp={"connectivities": sparse.csr_matrix(graph)},
        )
        smoothing = _build_smoothing_operator(graph_only, smooth_weight=smooth_weight)

    gene_indices = genes.get_indexer(factors)
    output = np.full((n_cells, len(factors)), np.nan)
    for start in range(0, len(factors), 64):
        block = slice(start, start + 64)
        indices = gene_indices[block]
        measured = indices >= 0
        direct = np.full((n_cells, len(indices)), np.nan)
        observed = normalized[:, indices[measured]]
        direct[:, measured] = observed.toarray() if sparse.issparse(observed) else observed
        neighbor = direct.copy()
        if smoothing is not None:
            for _ in range(n_steps):
                neighbor[:, measured] = smoothing @ neighbor[:, measured]

        raw = np.stack((ridge[:, block], general[:, block], direct, neighbor), axis=-1)
        for rows in groups:
            # The frozen model calibrated exchange tables written at this precision.
            block_values = np.char.mod("%.8g", raw[rows]).astype(float)
            z = _normal_scores(block_values, reference[rows])
            weights = _EXPERT_WEIGHTS * np.isfinite(z)
            weight_sum = weights.sum(axis=-1, keepdims=True)
            weights = np.divide(weights, weight_sum, out=np.zeros_like(weights), where=weight_sum > 0)
            score = np.sum(weights * np.nan_to_num(z, nan=0.0), axis=-1)
            has_target_score = np.isfinite(block_values[:, :, :2]).any(axis=-1)
            usable = quality_ok[rows, None] & has_target_score & (weight_sum[..., 0] > 0)
            output[rows, block] = np.where(usable, score, np.nan)
    return output
