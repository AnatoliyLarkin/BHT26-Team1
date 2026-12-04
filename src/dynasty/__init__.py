"""DYNASTY: transcription-factor activity scoring for single-cell and bulk RNA-seq."""

from .alternatives import score_sc
from .scoring import score_bulk
from .plotting import plot_activity_heatmap, plot_activity_embedding

__all__ = [
    "score_sc",
    "score_bulk",
    "plot_activity_heatmap",
    "plot_activity_embedding",
]

__version__ = "0.1.0"
