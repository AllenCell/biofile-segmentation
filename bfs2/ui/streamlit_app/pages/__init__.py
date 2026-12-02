"""
Page modules for BFS2 Streamlit UI.

Each page corresponds to a tab in the main application.
"""

from .classification import render_classification_page
from .features import render_features_page
from .load_data import render_load_data_page
from .pipeline import render_pipeline_page
from .plugins import render_plugins_page
from .postprocessing import render_postprocessing_page
from .preprocessing import render_preprocessing_page
from .profiling import render_profiling_page
from .segment import render_segment_page
from .track import render_track_page
from .visualize import render_visualize_page

__all__ = [
    "render_load_data_page",
    "render_preprocessing_page",
    "render_segment_page",
    "render_features_page",
    "render_classification_page",
    "render_profiling_page",
    "render_track_page",
    "render_plugins_page",
    "render_postprocessing_page",
    "render_visualize_page",
    "render_pipeline_page",
]
