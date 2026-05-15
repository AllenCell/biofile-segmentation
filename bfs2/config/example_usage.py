"""
example_usage.py - How to use the parameter system
"""
from bfs2.config import (
    ParameterManager,
    get_config_40x_widefield_h2b,
    get_config_dual_channel,
)


def example_1_create_and_save():
    """Create config from scratch and save to CSV."""

    # Start from preset
    config = get_config_40x_widefield_h2b()

    # Customize
    config.input.input_path = "/data/experiment.nd2"
    config.input.scene = 2
    config.input.channels = [0, 1]

    config.segmentation.nuclei_seg_model = "/models/my_h2b_model.pth"
    config.segmentation.diameter = 30.0

    config.tracking.search_radius = 50.0

    # Validate
    if config.validate():
        # Save to CSV
        manager = ParameterManager(config)
        manager.save_csv("processing_parameters.csv")
    else:
        print("Configuration has errors!")


def example_2_load_and_modify():
    """Load existing config, modify, and re-save."""

    # Load from previous run
    config = ParameterManager.load_csv("processing_parameters.csv")

    # Modify for new experiment
    config.input.input_path = "/data/new_experiment.nd2"
    config.input.scene = 1

    # Keep all other parameters the same
    # Save with new timestamp
    manager = ParameterManager(config)
    manager.save_csv("processing_parameters_run2.csv")


def example_3_dual_channel_workflow():
    """Complete dual-channel workflow setup."""

    config = get_config_dual_channel()

    # Set paths
    config.input.input_path = "/data/dual_channel.nd2"
    config.input.channels = [0, 1]
    config.input.channel_names = ["H2B-GFP", "CAAX-mCherry"]

    # Models
    config.segmentation.nuclei_seg_model = "/models/h2b_model.pth"
    config.segmentation.cyto_seg_model = "/models/cyto_model.pth"

    # Features from both channels
    config.features.measure_channels = [0, 1]
    config.features.gpu_metrics = ["voxels", "int_mean", "centroid"]

    # Save
    manager = ParameterManager(config)
    manager.save_csv("dual_channel_params.csv")

    print("Configuration saved! Parameters include:")
    print(f"  - Input: {config.input.input_path}")
    print(f"  - Channels: {config.input.channels}")
    print(f"  - Nuclear model: {config.segmentation.nuclei_seg_model}")
    print(f"  - Cyto model: {config.segmentation.cyto_seg_model}")
    print(f"  - Features: {config.features.gpu_metrics}")


if __name__ == "__main__":
    example_1_create_and_save()
    example_2_load_and_modify()
    example_3_dual_channel_workflow()
