# DYNASTY

**DY**namic vs co**N**stitutive **A**ctivity Scoring of Transcription factors and pathwa**Y**s

DYNASTY estimates transcription-factor (TF) activity from prior regulator–target networks and gene-expression measurements. It provides two main entry points:

- `score_sc`: activity scoring for single-cell RNA-seq data in an `AnnData` object.
- `score_bulk`: activity scoring for bulk RNA-seq contrast statistics.

Both functions return an activity-estimate matrix and a corresponding two-sided p-value matrix. Optional plotting helpers are provided separately.

> **Research implementation.** DYNASTY packages the supplied scoring implementation. Scores are model-derived estimates based on a supplied regulatory network; they should not be interpreted as direct measurements of TF biochemical activity.

## Installation

Python 3.10–3.13 is supported.

```bash
pip install .
```

For plotting:

```bash
pip install ".[plots]"
```

For the notebook tutorial:

```bash
pip install ".[tutorial]"
jupyter notebook examples/tutorial.ipynb
```

## Inputs and outputs

### Regulatory network

Both scoring functions accept a `pandas.DataFrame` with at least three columns:

| Column | Meaning |
|---|---|
| `source` | Regulator / transcription-factor name |
| `target` | Regulated target-gene name |
| `weight` | Signed edge weight describing the regulator-to-target relationship |

Column names can be changed with the `source`, `target`, and `weight` arguments. Positive and negative weights encode the sign of the prior regulatory relationship.

### Single-cell input: `score_sc`

`score_sc(adata, net, ...)` expects an `anndata.AnnData` object with cells in rows and genes in columns. It uses `adata.X` by default, or a named layer when `layer` is supplied. Gene identifiers must match the network target and regulator identifiers.

The function can use a neighborhood connectivity matrix in `adata.obsp[connectivities_key]` to smooth expression across cells. If that graph is present and smoothing is enabled, it constructs a row-normalized random-walk operator with a self-expression component and applies it for `n_steps`.

The scoring workflow is:

1. Determine the fraction of cells in which each gene is expressed and retain network targets meeting `min_pct_cells`.
2. Retain regulators with at least `min_n` retained targets.
3. Optionally adjust network edge weights using target-gene coefficient of variation (`use_cv_weight`) and regulator–target expression correlation (`use_corr_weight`). `corr_floor` sets the lower bound for the correlation-derived multiplier.
4. Fit the shared, centered regulatory design using ridge regularization (`ridge_alpha`).
5. For each cell, center its expression profile across genes, estimate regulator coefficients, calculate residual-based standard errors and t-statistics, and convert the absolute t-statistics to two-sided t-distribution p-values.
6. Optionally add a non-negative, percentile-scaled TF-expression contribution controlled by `tf_expr_weight` and `tf_expr_percentile`.

**Returns:** `(est_df, pval_df)`, both DataFrames indexed by cells and with TFs as columns. `est_df` contains the t-statistic-derived score plus the optional TF-expression contribution; `pval_df` contains the two-sided p-values calculated from the t-statistics before that additive contribution. If `key_added` is supplied, the two DataFrames are also stored in `adata.obsm` under `<key_added>_est` and `<key_added>_pval`.

Important parameters:

| Parameter | Default | Description |
|---|---:|---|
| `layer` | `None` | Expression layer; `None` selects `adata.X`. |
| `connectivities_key` | `connectivities` | Connectivity matrix key in `adata.obsp`. |
| `smooth_weight` | `0.5` | Weight of neighbor diffusion in the smoothing operator. |
| `n_steps` | `1` | Number of smoothing steps; zero disables smoothing. |
| `min_pct_cells` | `0.01` | Minimum fraction of cells expressing a target gene. |
| `use_cv_weight` | `True` | Apply target-gene variability weighting. |
| `use_corr_weight` | `True` | Apply regulator–target correlation weighting. |
| `corr_floor` | `0.05` | Minimum correlation multiplier. |
| `ridge_alpha` | `0.5` | Ridge regularization strength. |
| `tf_expr_weight` | `1.5` | Weight of the additive TF-expression contribution. |
| `tf_expr_percentile` | `99.0` | Percentile used to scale TF expression. |
| `batch_size` | `2048` | Number of cells processed per batch. |
| `min_n` | `5` | Minimum retained target genes per regulator. |
| `key_added` | `None` | Optional prefix for storing outputs in `adata.obsm`. |

### Alternative single-cell methods

Select one of `"Ridge"`, `"GeneralTF"` or `"AutoTF"` with `methods` in
`score_sc`. The default is Ridge. The original positional parameters are
available for existing calls.

```python
from dynasty import score_sc

results = score_sc(
    adata,
    net,
    weight="w_base",
    counts_layer="counts",
    methods=["GeneralTF", "AutoTF"],
)
general_scores, _ = results["GeneralTF"]
auto_scores, _ = results["AutoTF"]
```

A single method returns `(estimate, pvalue)`. Multiple methods return a
dictionary of these pairs, ordered as requested. Estimates are DataFrames with
cells in input order and transcription factors as columns. GeneralTF and AutoTF
return missing values in the p-value matrix. With `key_added="tf"`, single
results use `adata.obsm["tf_est"]` and `adata.obsm["tf_pval"]`. Multiple
results include the method name, for example `adata.obsm["tf_AutoTF_est"]`.

GeneralTF estimates activity from signed target-gene residuals against a
reference subset. AutoTF combines calibrated Ridge and GeneralTF scores with
expression of the regulator and its neighbors. The standard AutoTF uses the
frozen mixture weights from the PBMC benchmark. The usable channels can vary
by cell and factor. Unsupported scores are missing.

- Use raw integer UMI counts for alternatives. With no `counts_layer` supplied,
  they look for `adata.layers["counts"]`, then use `adata.X`.
- Supply `general_net` with `source`, `target` and `weight` columns when
  GeneralTF uses a separate signed network. It uses `net` by default.
- Supply `reference_mask` as a boolean array in cell order or a boolean Series
  indexed by cell ID to reproduce a particular reference. The default chooses
  a deterministic reference from the cells with recorded RNA. A reference
  needs at least 12 cells with RNA.
- Pass `tfs` to select columns and set their order. Named factors with
  insufficient data retain missing estimates. With no selection, alternative
  matrices omit columns that lack an estimate in every cell.
- For AutoTF, a log-normalized matrix can be selected with `layer`. It can
  also use Scanpy's log-normalized `adata.X` alongside a counts layer.
  Otherwise it computes `log1p` of counts per 10,000. With smoothing enabled
  and no supplied connectivity graph, install `pip install ".[alternatives]"`
  to construct RNA neighbors.

To reproduce the PBMC Ultima benchmark, use the same raw counts, saved
normalized expression and connectivity graph, the original reference mask,
and the same two networks. The team's network and `w_base` are used for Ridge,
and the signed CollecTRI prior is passed as `general_net`. Set `batch_size=256`
to match the benchmark run.

### Bulk input: `score_bulk`

`score_bulk(data, net, ...)` expects a `pandas.DataFrame` of contrast statistics, with contrasts in rows and genes in columns. Values can be log fold changes, Wald statistics, or another signed gene-level contrast statistic. An optional `expr_mat` DataFrame (samples × genes) can be supplied to calculate expression-derived edge weights.

The bulk workflow:

1. Removes duplicated gene columns from the contrast matrix.
2. Selects network targets represented in the contrast matrix and retains regulators with at least `min_n` targets.
3. Optionally calculates CV- and correlation-based edge weights from `expr_mat`.
4. Fits the centered ridge regulatory model and estimates regulator coefficients for each contrast.
5. Calculates residual-based t-statistics and two-sided t-distribution p-values.
6. Optionally adds a signed, percentile-scaled TF statistic contribution controlled by `tf_stat_weight` and `tf_stat_percentile`.

Missing values are handled by grouping contrasts that share the same non-missing gene mask. Groups with fewer than `min_genes` measured genes are omitted; if all groups are omitted, the function raises a `ValueError`.

**Returns:** `(est_df, pval_df)`, indexed by contrasts with TFs as columns. As in the single-cell function, p-values correspond to the model t-statistics before the additive TF-statistic contribution.

Important parameters:

| Parameter | Default | Description |
|---|---:|---|
| `expr_mat` | `None` | Optional sample-level expression matrix for edge weighting. |
| `use_cv_weight` | `True` | Apply target-gene variability weighting when expression is supplied. |
| `use_corr_weight` | `True` | Apply regulator–target correlation weighting when expression is supplied. |
| `corr_floor` | `0.05` | Minimum correlation multiplier. |
| `ridge_alpha` | `0.5` | Ridge regularization strength. |
| `tf_stat_weight` | `0.5` | Weight of the signed additive TF-statistic contribution. |
| `tf_stat_percentile` | `99.0` | Percentile used to scale the TF statistic. |
| `min_n` | `5` | Minimum target genes per regulator. |
| `min_genes` | `1000` | Minimum measured genes per contrast when missing values occur. |

## Optional plotting

Plotting functions accept the activity DataFrames returned by the scoring API:

```python
from dynasty import plot_activity_heatmap

fig, ax = plot_activity_heatmap(estimates)
```

For single-cell embedding visualization, `plot_activity_embedding` reads coordinates from `adata.obsm["X_umap"]` by default:

```python
from dynasty import plot_activity_embedding

fig, ax = plot_activity_embedding(adata, estimates, factor="IRF4")
```

Matplotlib is an optional dependency and can be installed with `pip install ".[plots]"`.

## Minimal examples

### Single-cell

```python
import scanpy as sc
import pandas as pd
from dynasty import score_sc

adata = sc.read_h5ad("cells.h5ad")
network = pd.read_csv("regulatory_network.csv")

estimates, pvalues = score_sc(
    adata,
    network,
    source="source",
    target="target",
    weight="weight",
    key_added="dynasty",
)
```

### Bulk

```python
import pandas as pd
from dynasty import score_bulk

contrasts = pd.read_csv("contrast_statistics.csv", index_col=0)
network = pd.read_csv("regulatory_network.csv")
expression = pd.read_csv("sample_expression.csv", index_col=0)

estimates, pvalues = score_bulk(
    contrasts,
    network,
    expr_mat=expression,
)
```

## Tutorial

See [`examples/tutorial.ipynb`](examples/tutorial.ipynb) for a self-contained synthetic-data walkthrough of both scoring functions and optional plots. It does not require the private/local datasets referenced by the original research notebook.

## API

- [`dynasty.score_sc`](src/dynasty/scoring.py): single-cell scoring.
- [`dynasty.score_bulk`](src/dynasty/scoring.py): bulk contrast scoring.
- [`dynasty.plot_activity_heatmap`](src/dynasty/plotting.py): score-matrix heatmap.
- [`dynasty.plot_activity_embedding`](src/dynasty/plotting.py): score overlay on an AnnData embedding.

## Authors
- Chechekhin Vadim
- Chechekhina Elizaveta
- Larkin Anatolii
- Chernyavskaya Ekaterina
- Ishtuganova Valeria
- Shchepotin Roman
- Panfilov Stepan

Done at BHT26

## License

MIT. See [LICENSE](LICENSE).
