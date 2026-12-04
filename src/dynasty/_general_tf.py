"""GeneralTF activity from signed targets and a raw-count reference."""

import numpy as np
import pandas as pd
from scipy import sparse


def _clean_net(net):
    edges = net.loc[:, ["source", "target", "weight"]].copy()
    edges["weight"] = pd.to_numeric(edges["weight"], errors="coerce")
    valid = (edges.source != edges.target) & np.isfinite(edges.weight) & (edges.weight != 0)
    weights = edges.loc[valid].groupby(
        ["source", "target"], observed=True, sort=True
    ).weight.agg(min_weight="min", max_weight="max", weight="mean")
    consistent = ~((weights.min_weight < 0) & (weights.max_weight > 0))
    return weights.loc[consistent, ["weight"]].reset_index()


def _residual(observed, expected):
    return np.clip(2 * (np.sqrt(observed + 3 / 8) - np.sqrt(expected + 3 / 8)), -3.0, 3.0)


def _balance_arms(weights):
    balanced = np.asarray(weights, dtype=float).copy()
    for arm in (balanced > 0, balanced < 0):
        if arm.any():
            balanced[arm] /= np.abs(balanced[arm]).sum()
    return balanced / np.abs(balanced).sum()


def _fit_regulon(reference, depth, fractions, target_ids, weights, degrees, own_id):
    observed = reference[:, target_ids].toarray()
    residual = _residual(observed, depth[:, None] * fractions[target_ids])
    center = residual.mean(axis=0)
    scale = np.maximum(residual.std(axis=0), 0.5)

    if own_id >= 0:
        own = reference[:, own_id].toarray().ravel()
        if np.count_nonzero(own) >= 20:
            values = (residual - center) / scale
            standardized = (values - values.mean(axis=0)) / np.maximum(values.std(axis=0), 1e-8)
            own_residual = _residual(own, depth * fractions[own_id])
            own_unit = (own_residual - own_residual.mean()) / max(float(own_residual.std()), 1e-8)
            signs = np.sign(weights)
            concordance = (standardized * own_unit[:, None]).mean(axis=0) * signs
            specificity = degrees ** -0.25
            anchored = signs * specificity * (0.01 + np.maximum(concordance, 0)) ** 1.5
            return center, scale, anchored / np.abs(anchored).sum()

    return center, scale, _balance_arms(weights)


def general_tf(counts, genes, factors, fit_mask, net, *, min_n=5):
    """Return GeneralTF scores in cell and factor order, leaving unavailable entries as NaN.

    The reference defines expected count fractions and the weights for each TF's
    detected targets. Regulons need at least five fitted targets and at least
    20 percent of their targets in the prior. Cells with zero observed counts
    for a regulon receive no estimate for that TF.
    """
    counts = sparse.csr_matrix(counts, copy=True)
    counts.eliminate_zeros()
    values = counts.data
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("GeneralTF requires finite, nonnegative integer RNA counts.")
    if (values > np.iinfo(np.int32).max).any():
        raise ValueError("RNA counts exceed the supported 32-bit integer range.")

    genes = pd.Index(genes, dtype=str)
    fit_mask = np.asarray(fit_mask)
    if counts.shape[1] != len(genes) or not genes.is_unique:
        raise ValueError("Provide unique RNA symbols in the count-column order.")
    if fit_mask.dtype != bool or fit_mask.shape != (counts.shape[0],):
        raise ValueError("Provide one boolean reference flag per cell.")
    fit_mask = fit_mask & (np.asarray(counts.sum(axis=1)).ravel() > 0)
    if fit_mask.sum() < 12:
        raise ValueError("GeneralTF requires at least 12 reference cells with positive counts.")

    counts = counts.astype(np.int32)
    counts.sort_indices()
    result = np.full((counts.shape[0], len(factors)), np.nan, dtype=float)
    reference = counts[fit_mask]
    eligible = reference.getnnz(axis=0) >= 3
    panel = genes[eligible]
    clean = _clean_net(net)
    regulon_sizes = clean.groupby("source", observed=True).target.size()
    measured = clean[clean.target.isin(panel)]
    prior = dict(tuple(measured.groupby("source", observed=True, sort=False)))
    minimum_targets = max(5, min_n)
    if not any(factor in prior and len(prior[factor]) >= minimum_targets for factor in factors):
        return result

    reference = reference[:, eligible].tocsr()
    reference_depth = np.asarray(reference.sum(axis=1)).ravel()
    if (reference_depth <= 0).any():
        raise ValueError("GeneralTF reference cells need positive counts on reference-detected genes.")
    fractions = np.asarray(reference.sum(axis=0)).ravel() / reference_depth.sum()
    query = counts[:, eligible].tocsr()
    query_depth = np.asarray(query.sum(axis=1)).ravel() / float(fractions.sum())
    degrees = clean.groupby("target", observed=True).source.nunique()

    for col, factor in enumerate(factors):
        targets = prior.get(factor)
        if targets is None or len(targets) < minimum_targets or len(targets) < 0.2 * regulon_sizes[factor]:
            continue
        target_ids = panel.get_indexer(targets.target)
        center, scale, coefficients = _fit_regulon(
            reference,
            reference_depth,
            fractions,
            target_ids,
            targets.weight.to_numpy(dtype=float),
            degrees.loc[targets.target].to_numpy(dtype=float),
            panel.get_indexer([factor])[0],
        )
        target_fractions = fractions[target_ids]
        for start in range(0, len(query_depth), 512):
            rows = slice(start, start + 512)
            observed = query[rows, :][:, target_ids].toarray()
            residual = _residual(observed, query_depth[rows, None] * target_fractions)
            score = ((residual - center) / scale) @ coefficients
            result[rows, col] = np.where(observed.any(axis=1), score, np.nan)

    return result
