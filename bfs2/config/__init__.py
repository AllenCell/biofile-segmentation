"""BFS 2.0 configuration system."""

from .default_configs import (
    get_config_40x_widefield_h2b,
    get_config_dual_channel,
    get_config_fast_2d,
    get_config_high_quality,
    get_config_lattice_isotropic_h2b,
)
from .parameter_manager import ParameterManager
from .parameter_schema import (
    AttenuationParameters,
    BFS2Configuration,
    BlackReferenceParameters,
    BleachParameters,
    DenoiseParameters,
    FeatureExtractionParameters,
    InputParameters,
    SegmentationParameters,
    TrackingParameters,
    VisualizationParameters,
)

__all__ = [
    "BFS2Configuration",
    "InputParameters",
    "DenoiseParameters",
    "BlackReferenceParameters",
    "AttenuationParameters",
    "BleachParameters",
    "SegmentationParameters",
    "TrackingParameters",
    "FeatureExtractionParameters",
    "VisualizationParameters",
    "ParameterManager",
    "get_config_40x_widefield_h2b",
    "get_config_fast_2d",
    "get_config_dual_channel",
    "get_config_high_quality",
    "get_config_lattice_isotropic_h2b",
]
