from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from scipy import stats


def _build_smoothing_operator(
    adata: AnnData,
    connectivities_key: str = "connectivities",
    smooth_weight: float = 0.5,
) -> sp.csr_matrix:
    W = adata.obsp[connectivities_key].tocsr().astype(np.float32)
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    inv_deg = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    P_rw = sp.diags(inv_deg) @ W
    I = sp.eye(adata.n_obs, format="csr", dtype=np.float32)
    return (1.0 - smooth_weight) * I + smooth_weight * P_rw


def _smooth_matrix(
    X: sp.spmatrix | np.ndarray,
    P: sp.csr_matrix,
    n_steps: int = 1,
) -> sp.spmatrix | np.ndarray:
    res = X
    for _ in range(n_steps):
        res = P @ res
    return res


def _col_mean_std(X: sp.spmatrix | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sp.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel().astype(np.float64)
        mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel().astype(np.float64)
        var = np.maximum(mean_sq - mean * mean, 0.0)
        return mean, np.sqrt(var)
    X64 = np.asarray(X, dtype=np.float64)
    return X64.mean(axis=0), X64.std(axis=0)


def _compute_edge_weights(
    net_f: pd.DataFrame,
    X_ref: sp.spmatrix | np.ndarray,
    genes: pd.Index,
    source: str,
    target: str,
    weight: str,
    use_cv_weight: bool,
    use_corr_weight: bool,
    corr_floor: float,
) -> np.ndarray:
    eff_w = net_f[weight].to_numpy(dtype=np.float64)
    if not (use_cv_weight or use_corr_weight):
        return eff_w

    n_obs = X_ref.shape[0]
    mean_g, std_g = _col_mean_std(X_ref)

    if use_cv_weight:
        cv = np.divide(std_g, mean_g + 1e-6)
        med_cv = float(np.median(cv[cv > 0])) if np.any(cv > 0) else 1.0
        w_cv = cv / (cv + med_cv)
        eff_w = eff_w * w_cv[genes.get_indexer(net_f[target])]

    if use_corr_weight and n_obs >= 4:
        uniq_tfs = pd.Index(net_f[source].unique())
        present_tfs = uniq_tfs[uniq_tfs.isin(genes)]
        uniq_targets = pd.Index(net_f[target].unique())

        if len(present_tfs) > 0:
            tf_gidx = genes.get_indexer(present_tfs)
            tgt_gidx = genes.get_indexer(uniq_targets)

            X_tf = X_ref[:, tf_gidx]
            X_tgt = X_ref[:, tgt_gidx]
            if sp.issparse(X_tf):
                cov = (X_tf.T @ X_tgt).toarray().astype(np.float64) / n_obs
            else:
                cov = (X_tf.T @ X_tgt).astype(np.float64) / n_obs

            cov -= np.outer(mean_g[tf_gidx], mean_g[tgt_gidx])
            denom = np.outer(std_g[tf_gidx], std_g[tgt_gidx])
            corr_mat = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)

            tf_pos = present_tfs.get_indexer(net_f[source])
            tgt_pos = uniq_targets.get_indexer(net_f[target])
            has_tf = tf_pos >= 0

            r_edge = np.zeros(len(net_f), dtype=np.float64)
            r_edge[has_tf] = corr_mat[tf_pos[has_tf], tgt_pos[has_tf]]

            concordance = np.sign(net_f[weight].to_numpy(dtype=np.float64)) * r_edge
            w_corr = np.ones(len(net_f), dtype=np.float64)
            active_tf = has_tf & (
                std_g[genes.get_indexer(net_f[source].where(has_tf, genes[0]))] > 0
            )
            w_corr[active_tf] = corr_floor + (1.0 - corr_floor) * np.clip(
                concordance[active_tf], 0.0, 1.0
            )
            eff_w = eff_w * w_corr

    return eff_w


def _fit_ridge(
    net_f: pd.DataFrame,
    genes: pd.Index,
    source: str,
    target: str,
    ridge_alpha: float,
) -> tuple[pd.Index, np.ndarray, np.ndarray, np.ndarray, float]:
    W_df = (
        net_f.pivot_table(
            index=target, columns=source, values="eff_weight", aggfunc="mean", fill_value=0.0
        )
        .reindex(genes, fill_value=0.0)
    )
    tfs = W_df.columns
    W = W_df.to_numpy(dtype=np.float64)

    W_c = W - W.mean(axis=0, keepdims=True)
    W_norm = np.linalg.norm(W_c, axis=0)
    valid_cols = W_norm > 0
    W_c = W_c[:, valid_cols] / W_norm[None, valid_cols]
    tfs = tfs[valid_cols]

    n_tfs = len(tfs)
    gram = W_c.T @ W_c
    gram[np.diag_indices(n_tfs)] += ridge_alpha
    M = np.linalg.solve(gram, W_c.T)

    se_factor = np.sqrt(np.sum(M * M, axis=1))
    eff_params = float(np.sum(M.T * W_c))
    df_eff = max(len(genes) - 1.0 - eff_params, 1.0)
    return tfs, W_c, M, se_factor, df_eff


def _score_bulk_complete(
    df: pd.DataFrame,
    net: pd.DataFrame,
    expr_mat: pd.DataFrame | None,
    source: str,
    target: str,
    weight: str,
    use_cv_weight: bool,
    use_corr_weight: bool,
    corr_floor: float,
    ridge_alpha: float,
    tf_stat_weight: float,
    tf_stat_percentile: float,
    min_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    genes = df.columns
    Y = df.to_numpy(dtype=np.float64)
    n_contrasts = Y.shape[0]

    net_f = net[net[target].isin(genes)].copy()
    counts = net_f.groupby(source)[target].nunique()
    net_f = net_f[net_f[source].isin(counts[counts >= min_n].index)].copy()

    if expr_mat is not None and (use_cv_weight or use_corr_weight):
        E_df = expr_mat.loc[:, ~expr_mat.columns.duplicated()].reindex(columns=genes)
        E = np.nan_to_num(E_df.to_numpy(dtype=np.float64), nan=0.0)
        net_f["eff_weight"] = _compute_edge_weights(
            net_f, E, genes, source, target, weight, use_cv_weight, use_corr_weight, corr_floor
        )
    else:
        net_f["eff_weight"] = net_f[weight].to_numpy(dtype=np.float64)

    tfs, W_c, M, se_factor, df_eff = _fit_ridge(net_f, genes, source, target, ridge_alpha)

    Y_c = Y - Y.mean(axis=1, keepdims=True)
    B = Y_c @ M.T
    resid = Y_c - B @ W_c.T
    sigma = np.sqrt(np.sum(resid * resid, axis=1, keepdims=True) / df_eff)
    denom = sigma * se_factor[None, :]
    tvals = np.divide(B, denom, out=np.zeros_like(B), where=denom > 0)
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=df_eff)

    tf_bonus = np.zeros((n_contrasts, len(tfs)), dtype=np.float64)
    present_mask = tfs.isin(genes)
    if np.any(present_mask) and tf_stat_weight > 0.0:
        tf_idx = genes.get_indexer(tfs[present_mask])
        scale = np.percentile(np.abs(Y), tf_stat_percentile, axis=1, keepdims=True)
        tf_norm = np.divide(Y[:, tf_idx], scale, out=np.zeros((n_contrasts, len(tf_idx))), where=scale > 0)
        tf_bonus[:, present_mask] = tf_stat_weight * np.clip(tf_norm, -1.0, 1.0)

    return (
        pd.DataFrame(tvals + tf_bonus, index=df.index, columns=tfs),
        pd.DataFrame(pvals, index=df.index, columns=tfs),
    )


def score_sc(
    adata: AnnData,
    net: pd.DataFrame,
    source: str = "source",
    target: str = "target",
    weight: str = "weight",
    layer: str | None = None,
    connectivities_key: str = "connectivities",
    smooth_weight: float = 0.5,
    n_steps: int = 1,
    min_pct_cells: float = 0.01,
    use_cv_weight: bool = True,
    use_corr_weight: bool = True,
    corr_floor: float = 0.05,
    ridge_alpha: float = 0.5,
    tf_expr_weight: float = 1.5,
    tf_expr_percentile: float = 99.0,
    batch_size: int = 2048,
    min_n: int = 5,
    key_added: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Infer transcription factor activity in single-cell RNA-seq data.

    Applies optional kNN smoothing, CV- and correlation-based edge weighting,
    multivariate Ridge regression, and a soft additive TF expression bonus.

    Parameters
    ----------
    adata : AnnData
        Annotated single-cell expression matrix (cells x genes).
    net : pd.DataFrame
        Prior regulatory network with ``source``, ``target``, and ``weight`` columns.
    layer : str | None, default None
        Layer in ``adata.layers`` to use. If ``None``, uses ``adata.X``.
    connectivities_key : str, default "connectivities"
        Key in ``adata.obsp`` storing the kNN connectivity graph.
    smooth_weight : float, default 0.5
        Random-walk smoothing weight. Set to ``0.0`` to disable smoothing.
    n_steps : int, default 1
        Number of graph diffusion steps. Set to ``0`` to disable smoothing.
    min_pct_cells : float, default 0.01
        Minimum fraction of cells expressing a target gene to keep it in ``net``.
    ridge_alpha : float, default 0.5
        L2 regularization strength for Ridge regression.
    tf_expr_weight : float, default 1.5
        Weight of the soft additive TF expression bonus.
    min_n : int, default 5
        Minimum number of expressed targets required per TF.
    key_added : str | None, default None
        If provided, stores results in ``adata.obsm[f"{key_added}_est"]`` and
        ``adata.obsm[f"{key_added}_pval"]``.

    Returns
    -------
    est_df : pd.DataFrame
        TF activity estimates (cells x TFs).
    pval_df : pd.DataFrame
        Two-sided t-test p-values (cells x TFs).

    Examples
    --------
    >>> import scanpy as sc
    >>> import decoupler as dc
    >>> net = dc.op.collectri(organism="human")
    >>> est, pvals = score_sc(adata, net, layer=None, key_added="tf")
    >>> adata.obsm["tf_est"].head()
    """
    X = adata.layers[layer] if layer is not None else adata.X
    if sp.issparse(X):
        X = X.tocsr().astype(np.float32)
        pct_expr = np.asarray((X > 0).mean(axis=0)).ravel()
    else:
        X = np.asarray(X, dtype=np.float32)
        pct_expr = (X > 0).mean(axis=0)

    n_cells = X.shape[0]
    genes = pd.Index(adata.var_names)

    use_smoothing = (n_steps > 0) and (smooth_weight > 0.0) and (connectivities_key in adata.obsp)
    P = _build_smoothing_operator(adata, connectivities_key, smooth_weight) if use_smoothing else None
    X_smooth = _smooth_matrix(X, P, n_steps=n_steps) if use_smoothing else X

    expressed_genes = genes[pct_expr >= min_pct_cells]
    net_f = net[net[target].isin(expressed_genes)].copy()
    counts = net_f.groupby(source)[target].nunique()
    net_f = net_f[net_f[source].isin(counts[counts >= min_n].index)].copy()

    net_f["eff_weight"] = _compute_edge_weights(
        net_f, X_smooth, genes, source, target, weight, use_cv_weight, use_corr_weight, corr_floor
    )

    tfs, W_c, M, se_factor, df_eff = _fit_ridge(net_f, genes, source, target, ridge_alpha)
    M_T = M.T.astype(np.float32)
    W_c_T = W_c.T.astype(np.float32)
    se_f32 = se_factor.astype(np.float32)

    tvals = np.empty((n_cells, len(tfs)), dtype=np.float32)
    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        Y = X_smooth[start:end]
        if sp.issparse(Y):
            Y = Y.toarray()
        Y_c = Y - Y.mean(axis=1, keepdims=True)
        B = Y_c @ M_T
        resid = Y_c - B @ W_c_T
        sigma = np.sqrt(np.sum(resid * resid, axis=1, keepdims=True) / df_eff)
        denom = sigma * se_f32[None, :]
        tvals[start:end] = np.divide(B, denom, out=np.zeros_like(B, dtype=np.float32), where=denom > 0)

    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=df_eff)

    tf_bonus = np.zeros((n_cells, len(tfs)), dtype=np.float32)
    present_mask = tfs.isin(genes)
    if np.any(present_mask) and tf_expr_weight > 0.0:
        tf_idx = genes.get_indexer(tfs[present_mask])
        tf_expr = X_smooth[:, tf_idx]
        if sp.issparse(tf_expr):
            tf_expr = tf_expr.toarray()
        tf_expr = np.clip(tf_expr, 0.0, None)
        scale = np.percentile(tf_expr, tf_expr_percentile, axis=0, keepdims=True)
        tf_norm = np.divide(tf_expr, scale, out=np.zeros_like(tf_expr, dtype=np.float32), where=scale > 0)
        tf_bonus[:, present_mask] = tf_expr_weight * np.clip(tf_norm, 0.0, 1.0)

    est_df = pd.DataFrame(tvals + tf_bonus, index=adata.obs_names, columns=tfs)
    pval_df = pd.DataFrame(pvals, index=adata.obs_names, columns=tfs)

    if key_added is not None:
        adata.obsm[f"{key_added}_est"] = est_df
        adata.obsm[f"{key_added}_pval"] = pval_df

    return est_df, pval_df


def score_bulk(
    data: pd.DataFrame,
    net: pd.DataFrame,
    expr_mat: pd.DataFrame | None = None,
    source: str = "source",
    target: str = "target",
    weight: str = "weight",
    use_cv_weight: bool = True,
    use_corr_weight: bool = True,
    corr_floor: float = 0.05,
    ridge_alpha: float = 0.5,
    tf_stat_weight: float = 0.5,
    tf_stat_percentile: float = 99.0,
    min_n: int = 5,
    min_genes: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Infer transcription factor activity in bulk RNA-seq contrasts.

    Automatically handles missing values (NaN) by grouping contrasts with
    identical measured gene masks.

    Parameters
    ----------
    data : pd.DataFrame
        Contrast statistics matrix (contrasts x genes), e.g., log2FC or Wald stat.
    net : pd.DataFrame
        Prior regulatory network with ``source``, ``target``, and ``weight`` columns.
    expr_mat : pd.DataFrame | None, default None
        Optional sample-level expression matrix (samples x genes) for computing
        CV and TF-target correlation weights.
    ridge_alpha : float, default 0.5
        L2 regularization strength for Ridge regression.
    tf_stat_weight : float, default 0.5
        Weight of the signed additive bonus from the TF's own contrast statistic.
    min_n : int, default 5
        Minimum number of target genes required per TF.
    min_genes : int, default 1000
        Minimum number of non-NaN genes required per contrast.

    Returns
    -------
    est_df : pd.DataFrame
        TF activity estimates (contrasts x TFs).
    pval_df : pd.DataFrame
        Two-sided t-test p-values (contrasts x TFs).

    Examples
    --------
    >>> import decoupler as dc
    >>> adata = dc.ds.knocktf()
    >>> net = dc.op.collectri(organism="human")
    >>> est, pvals = score_bulk(
    ...     adata.to_df(),
    ...     net,
    ...     use_cv_weight=False,
    ...     use_corr_weight=False,
    ...     tf_stat_weight=0.5,
    ... )
    >>> est.head()
    """
    data = data.loc[:, ~data.columns.duplicated()]
    common_kwargs = dict(
        net=net,
        expr_mat=expr_mat,
        source=source,
        target=target,
        weight=weight,
        use_cv_weight=use_cv_weight,
        use_corr_weight=use_corr_weight,
        corr_floor=corr_floor,
        ridge_alpha=ridge_alpha,
        tf_stat_weight=tf_stat_weight,
        tf_stat_percentile=tf_stat_percentile,
        min_n=min_n,
    )

    if not data.isna().any().any():
        return _score_bulk_complete(data, **common_kwargs)

    mask = data.notna().to_numpy()
    keys = pd.Series([hash(row.tobytes()) for row in mask], index=data.index)

    est_parts, p_parts = [], []
    for _, idx in keys.groupby(keys).groups.items():
        sub = data.loc[idx]
        cols = sub.columns[sub.iloc[0].notna().to_numpy()]
        if len(cols) < min_genes:
            continue
        e, p = _score_bulk_complete(sub[cols], **common_kwargs)
        est_parts.append(e)
        p_parts.append(p)

    if not est_parts:
        raise ValueError(f"All contrasts were filtered out (min_genes={min_genes}).")

    est = pd.concat(est_parts, axis=0, join="outer").reindex(data.index)
    pv = pd.concat(p_parts, axis=0, join="outer").reindex(data.index)
    return est, pv