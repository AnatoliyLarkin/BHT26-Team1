"""Single-cell method selection for DYNASTY."""
from collections.abc import Sequence
from hashlib import sha256

from anndata import AnnData
import numpy as np
import pandas as pd
from scipy import sparse

from . import scoring
from ._auto_tf import auto_tf
from ._general_tf import general_tf

_METHODS = {"ridge": "Ridge", "generaltf": "GeneralTF", "autotf": "AutoTF"}


def _select(methods):
    names = ["Ridge"] if methods is None else [methods] if isinstance(methods, str) else list(methods)
    try:
        selected = [_METHODS[name.strip().casefold()] for name in names]
    except (AttributeError, KeyError) as error:
        raise ValueError("methods must contain Ridge, GeneralTF or AutoTF.") from error
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("methods must contain at least one method without duplicates.")
    return selected


def _network(net, source, target, weight):
    frame = net.loc[:, [source, target, weight]].copy()
    frame.columns = ["source", "target", "weight"]
    if frame[["source", "target"]].isna().any().any():
        raise ValueError("Each network edge needs a regulator and a target.")
    frame["source"] = frame["source"].astype(str)
    frame["target"] = frame["target"].astype(str)
    frame["weight"] = pd.to_numeric(frame["weight"], errors="raise")
    if not np.isfinite(frame["weight"]).all():
        raise ValueError("Network weights must be finite.")
    return frame


def _matrix(values):
    if hasattr(values, "to_memory"):
        values = values.to_memory()
    matrix = sparse.csr_matrix(values, dtype=np.float32, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def _counts(adata, layer):
    if layer is None and "counts" in adata.layers:
        layer = "counts"
    matrix = _matrix(adata.X if layer is None else adata.layers[layer])
    if not (
        np.isfinite(matrix.data).all()
        and (matrix.data >= 0).all()
        and np.allclose(matrix.data, np.rint(matrix.data), rtol=0, atol=1e-5)
    ):
        raise ValueError("Use raw, nonnegative integer UMI counts in X or pass counts_layer.")
    return matrix


def _reference(index, counts, mask):
    positive = counts.getnnz(axis=1) > 0
    if mask is None:
        candidates = sorted(np.flatnonzero(positive), key=lambda i: sha256(str(index[i]).encode()).digest())
        size = min(max(12, len(candidates) * 3 // 5), max(12, len(candidates) - 1))
        fit = np.zeros(len(index), dtype=bool)
        fit[candidates[:size]] = True
    else:
        if isinstance(mask, pd.Series):
            if not mask.index.is_unique:
                raise ValueError("reference_mask cell IDs must be unique.")
            mask = mask.reindex(index)
            if pd.api.types.is_bool_dtype(mask) and not mask.isna().any():
                mask = mask.to_numpy(dtype=bool)
        fit = np.asarray(mask)
        if fit.shape != (len(index),) or fit.dtype != bool:
            raise ValueError("reference_mask must have a boolean value for each input cell.")
        fit = fit & positive
    if fit.sum() < 12:
        raise ValueError("GeneralTF and AutoTF need at least 12 reference cells with RNA.")
    return fit


def _normalized(adata, counts, layer):
    if layer is not None or ("counts" in adata.layers and "log1p" in adata.uns):
        stored = _matrix(adata.X if layer is None else adata.layers[layer])
        if not np.isfinite(stored.data).all() or (stored.data < 0).any():
            raise ValueError("AutoTF expects finite, nonnegative log-normalized expression.")
        if np.any(np.abs(stored.data - np.rint(stored.data)) > 1e-5):
            if layer is None and (base := adata.uns.get("log1p", {}).get("base")) is not None:
                stored.data *= np.log(float(base))
            return stored
    depth = np.asarray(counts.sum(axis=1), dtype=float).ravel()
    inverse = np.divide(10000.0, depth, out=np.zeros_like(depth), where=depth > 0)
    normalized = sparse.diags(inverse.astype(np.float32)) @ counts
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


def _rna_graph(normalized):
    try:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.neighbors import NearestNeighbors
    except ImportError as error:
        raise ImportError(
            "Install dynasty-tf[alternatives] to build RNA neighborhoods, or supply a connectivity graph."
        ) from error

    n = normalized.shape[0]
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    var = np.maximum(np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean**2, 0)
    dispersion = var / (0.1 + mean)
    variable = np.flatnonzero(dispersion > 0)
    if n < 2 or len(variable) < 2:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    variable = variable[np.argsort(dispersion[variable], kind="stable")[-1800:]]
    dim = min(28, n - 1, len(variable) - 1)
    pcs = TruncatedSVD(n_components=dim, random_state=421).fit_transform(normalized[:, variable])
    distances, neighbors = NearestNeighbors(n_neighbors=min(16, n)).fit(pcs).kneighbors(pcs)
    rows = np.repeat(np.arange(n), neighbors.shape[1])
    cols = neighbors.ravel()
    keep = rows != cols
    radii = np.maximum(distances[:, -1], 1e-8)
    values = np.exp(-distances.ravel()[keep] / radii[rows[keep]]).astype(np.float32)
    graph = sparse.csr_matrix((values, (rows[keep], cols[keep])), shape=(n, n))
    return graph.maximum(graph.T).tocsr()


def _auto_ridge(adata, net, normalized, graph, factors, options):
    present = np.asarray((normalized > 0).getnnz(axis=0)).ravel() / adata.n_obs
    edges = net[net["target"].isin(adata.var_names[present >= options["min_pct_cells"]])]
    supported = edges.groupby("source")["target"].nunique().ge(options["min_n"])
    if not supported.any():
        return np.full((adata.n_obs, len(factors)), np.nan)

    data = AnnData(normalized, obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    if graph is not None:
        data.obsp[options["connectivities_key"]] = graph
    model_options = {**options, "source": "source", "target": "target", "weight": "weight", "layer": None}
    estimates, _ = scoring.score_sc(data, net, **model_options)
    return estimates.reindex(columns=factors).to_numpy(dtype=float)


def _alternative(adata, net, selected, options, counts_layer, general_net, reference_mask, tfs):
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Alternative methods require unique cell and gene IDs.")

    counts = _counts(adata, counts_layer)
    fit = _reference(adata.obs_names, counts, reference_mask)
    network = _network(net, options["source"], options["target"], options["weight"])
    prior = network if general_net is None else _network(general_net, "source", "target", "weight")
    if tfs is None:
        available = set(prior["source"])
        if "AutoTF" in selected:
            available.update(network["source"])
        factors = pd.Index(sorted(available), dtype=str)
    else:
        factors = tfs

    general = general_tf(counts, adata.var_names, factors, fit, prior, min_n=options["min_n"])
    matrices = {"GeneralTF": general}
    if "AutoTF" in selected:
        normalized = _normalized(adata, counts, options["layer"])
        graph = None
        if options["n_steps"] > 0 and options["smooth_weight"] > 0:
            key = options["connectivities_key"]
            graph = _matrix(adata.obsp[key]) if key in adata.obsp else _rna_graph(normalized)
            if not np.isfinite(graph.data).all() or (graph.data < 0).any():
                raise ValueError("The RNA connectivity graph must be finite and nonnegative.")
        ridge = _auto_ridge(adata, network, normalized, graph, factors, options)
        matrices["AutoTF"] = auto_tf(
            ridge, general, normalized, adata.var_names, factors, fit, counts, graph,
            smooth_weight=options["smooth_weight"], n_steps=options["n_steps"],
        )

    results = {}
    for method in selected:
        estimate = pd.DataFrame(matrices[method], index=adata.obs_names, columns=factors)
        if tfs is None:
            estimate = estimate.dropna(axis=1, how="all")
        pvalue = pd.DataFrame(np.nan, index=estimate.index, columns=estimate.columns)
        results[method] = estimate, pvalue
    return results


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
    *,
    methods: str | Sequence[str] | None = None,
    counts_layer: str | None = None,
    general_net: pd.DataFrame | None = None,
    reference_mask: Sequence[bool] | pd.Series | None = None,
    tfs: Sequence[str] | str | None = None,
):
    """Estimate single-cell TF activity with Ridge, GeneralTF or AutoTF.

    A single method returns `(estimate, pvalue)`. Multiple methods return a
    dict of these pairs keyed by method name. GeneralTF and AutoTF have NaN
    p-values. With no methods argument, run DYNASTY Ridge.
    """
    selected = _select(methods)
    options = dict(
        source=source, target=target, weight=weight, layer=layer,
        connectivities_key=connectivities_key, smooth_weight=smooth_weight, n_steps=n_steps,
        min_pct_cells=min_pct_cells, use_cv_weight=use_cv_weight, use_corr_weight=use_corr_weight,
        corr_floor=corr_floor, ridge_alpha=ridge_alpha, tf_expr_weight=tf_expr_weight,
        tf_expr_percentile=tf_expr_percentile, batch_size=batch_size, min_n=min_n,
    )
    if selected == ["Ridge"] and tfs is None:
        return scoring.score_sc(adata, net, key_added=key_added, **options)

    factors = None
    if tfs is not None:
        factors = pd.Index([tfs] if isinstance(tfs, str) else list(tfs), dtype=str)
        if factors.empty or not factors.is_unique or not factors.str.strip().str.len().all():
            raise ValueError("tfs must contain nonempty, unique factor names.")
    results = {}
    if "Ridge" in selected:
        table, pvalues = scoring.score_sc(adata, net, **options)
        if factors is not None:
            table = table.reindex(columns=factors)
            pvalues = pvalues.reindex(columns=factors)
        results["Ridge"] = table, pvalues
    alternate = [method for method in selected if method != "Ridge"]
    if alternate:
        results.update(_alternative(adata, net, alternate, options, counts_layer, general_net, reference_mask, factors))

    ordered = {method: results[method] for method in selected}
    if key_added is not None:
        for method, (estimate, pvalues) in ordered.items():
            prefix = key_added if len(selected) == 1 else f"{key_added}_{method}"
            adata.obsm[f"{prefix}_est"] = estimate
            adata.obsm[f"{prefix}_pval"] = pvalues
    return next(iter(ordered.values())) if len(ordered) == 1 else ordered
