"""Optional plotting helpers for DYNASTY activity estimates."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_activity_heatmap(
    estimates: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (12, 7),
    cmap: str = "coolwarm",
    center: float = 0.0,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot an activity-estimate matrix as a heatmap.

    Parameters
    ----------
    estimates : pandas.DataFrame
        Rows are cells or contrasts and columns are transcription factors.
    figsize : tuple of float, default (12, 7)
        Figure size, used when ``ax`` is not supplied.
    cmap : str, default "coolwarm"
        Matplotlib colormap name.
    center : float, default 0.0
        Value mapped to the midpoint of the colormap.
    ax : matplotlib.axes.Axes or None
        Existing axes to draw on.

    Returns
    -------
    figure, axes
        Matplotlib figure and axes containing the heatmap.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    image = ax.imshow(estimates.to_numpy(), aspect="auto", interpolation="nearest", cmap=cmap)
    image.set_clim(
        min(center, float(estimates.to_numpy().min())),
        max(center, float(estimates.to_numpy().max())),
    )
    ax.set_xlabel("Transcription factors")
    ax.set_ylabel("Observations")
    ax.set_xticks(range(len(estimates.columns)))
    ax.set_xticklabels(estimates.columns, rotation=90)
    fig.colorbar(image, ax=ax, label="Activity estimate")
    fig.tight_layout()
    return fig, ax


def plot_activity_embedding(
    adata,
    estimates: pd.DataFrame,
    factor: str,
    *,
    basis: str = "umap",
    ax: plt.Axes | None = None,
    cmap: str = "coolwarm",
    size: float = 8.0,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot one transcription-factor score on an AnnData embedding.

    The embedding is read from ``adata.obsm[f"X_{basis}"]`` and observations
    are aligned to ``estimates`` by their index.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data containing the requested embedding.
    estimates : pandas.DataFrame
        Activity estimates returned by :func:`dynasty.score_sc`.
    factor : str
        Transcription-factor column to display.
    basis : str, default "umap"
        Embedding name; for UMAP, the coordinates are stored in ``X_umap``.
    ax : matplotlib.axes.Axes or None
        Existing axes to draw on.
    cmap : str, default "coolwarm"
        Matplotlib colormap name.
    size : float, default 8.0
        Scatter point size.

    Returns
    -------
    figure, axes
        Matplotlib figure and axes containing the embedding plot.
    """
    key = f"X_{basis}"
    coordinates = adata.obsm[key]
    values = estimates.reindex(adata.obs_names)[factor]
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    points = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=values, s=size, cmap=cmap)
    ax.set_xlabel(f"{basis.upper()} 1")
    ax.set_ylabel(f"{basis.upper()} 2")
    ax.set_title(f"{factor} activity")
    fig.colorbar(points, ax=ax, label="Activity estimate")
    fig.tight_layout()
    return fig, ax
