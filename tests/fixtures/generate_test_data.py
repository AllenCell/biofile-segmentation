"""Generate synthetic test data for BFS2 testing.

This module provides functions to generate realistic synthetic microscopy
data for testing purposes. Generated data is small (<5MB) to keep in repo.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from scipy import ndimage


def create_realistic_nucleus(
    shape: tuple[int, int, int], center: tuple[int, int, int], radius: int = 10, intensity: int = 800
) -> np.ndarray:
    """Create realistic 3D nucleus with gradient.

    Parameters
    ----------
    shape : tuple
        Shape of output volume (Z, Y, X)
    center : tuple
        Center position (z, y, x)
    radius : int
        Nucleus radius in pixels
    intensity : int
        Peak intensity value

    Returns
    -------
    np.ndarray
        3D volume with spherical nucleus
    """
    volume = np.zeros(shape, dtype=np.uint16)

    # Create meshgrid for distance calculation
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cz, cy, cx = center

    # Calculate distance from center
    distance = np.sqrt(((z - cz) / 0.5) ** 2 + (y - cy) ** 2 + (x - cx) ** 2)

    # Create sphere with gaussian falloff
    nucleus_mask = distance <= radius
    falloff = np.exp(-((distance / radius) ** 2))

    volume[nucleus_mask] = (intensity * falloff[nucleus_mask]).astype(np.uint16)

    # Add some noise
    noise = np.random.normal(0, 20, shape).astype(np.int16)
    volume = np.clip(volume.astype(np.int32) + noise, 0, 65535).astype(np.uint16)

    return volume


def _axis_bounds(size: int, margin: int = 30) -> tuple[int, int]:
    """Return a valid ``(low, high)`` sampling interval for one axis.

    Keeps nuclei ``margin`` voxels off the edge when the axis is long enough,
    and degrades to a centered interval on short axes (the Z extent of these
    fixtures is 10-20) so ``low < high`` always holds.
    """
    if size <= 2:
        return 0, max(1, size)
    m = min(margin, (size - 1) // 2)
    return m, size - m


def create_synthetic_stack(
    shape: tuple[int, int, int] = (20, 256, 256), n_nuclei: int = 3, background: int = 100, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic 3D stack with labeled nuclei.

    Parameters
    ----------
    shape : tuple
        Output shape (Z, Y, X)
    n_nuclei : int
        Number of nuclei to generate
    background : int
        Background intensity level
    seed : int
        Random seed for reproducibility

    Returns
    -------
    tuple
        (image, labels) - image is intensity, labels is segmentation mask
    """
    np.random.seed(seed)

    # Initialize volumes
    image = np.ones(shape, dtype=np.uint16) * background
    labels = np.zeros(shape, dtype=np.uint16)

    # Add gradient background
    z_gradient = np.linspace(1.0, 0.7, shape[0])[:, None, None]
    image = (image * z_gradient).astype(np.uint16)

    # Generate nuclei at random positions
    for i in range(n_nuclei):
        # Random center avoiding edges. The margin is per-axis: a fixed 30 is
        # wider than the whole Z extent of every fixture here (Z is 10-20), so
        # shape[0] - 30 went negative and randint(30, -10) raised "low >= high".
        center = tuple(np.random.randint(lo, hi) for lo, hi in map(_axis_bounds, shape))

        # Random radius (8-15 pixels)
        radius = np.random.randint(8, 15)

        # Create nucleus
        nucleus = create_realistic_nucleus(shape, center, radius, intensity=800)
        image = np.clip(image.astype(np.int32) + nucleus, 0, 65535).astype(np.uint16)

        # Add to labels
        z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
        cz, cy, cx = center
        distance = np.sqrt(((z - cz) / 0.5) ** 2 + (y - cy) ** 2 + (x - cx) ** 2)
        labels[distance <= radius] = i + 1

    # Add Poisson noise
    noise_scale = 0.05
    noise = np.random.poisson(image * noise_scale).astype(np.uint16)
    image = np.clip(image.astype(np.int32) + noise, 0, 65535).astype(np.uint16)

    return image, labels


def create_moving_nucleus_series(
    n_timepoints: int = 5, shape: tuple[int, int, int] = (20, 256, 256), velocity: float = 5.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate time series with moving nuclei.

    Parameters
    ----------
    n_timepoints : int
        Number of timepoints
    shape : tuple
        Volume shape (Z, Y, X)
    velocity : float
        Movement velocity in pixels per frame
    seed : int
        Random seed

    Returns
    -------
    tuple
        (images, labels) - both (T, Z, Y, X)
    """
    np.random.seed(seed)

    images = []
    labels = []

    # Initialize 2 nuclei with positions and velocities
    nuclei = [
        {"pos": np.array([shape[0] // 2, 50.0, 50.0]), "vel": np.array([0, 1, 2]) * velocity, "id": 1},
        {"pos": np.array([shape[0] // 2, 150.0, 150.0]), "vel": np.array([0, -1, 1]) * velocity, "id": 2},
    ]

    for _t in range(n_timepoints):
        # Create frame
        image = np.ones(shape, dtype=np.uint16) * 100
        label = np.zeros(shape, dtype=np.uint16)

        # Update and render each nucleus
        for nuc in nuclei:
            # Update position
            nuc["pos"] += nuc["vel"]

            # Bounce off walls
            for dim in range(3):
                lo, hi = _axis_bounds(shape[dim])
                if nuc["pos"][dim] < lo or nuc["pos"][dim] > hi:
                    nuc["vel"][dim] *= -1
                    nuc["pos"][dim] = np.clip(nuc["pos"][dim], lo, hi)

            # Render nucleus
            center = tuple(nuc["pos"].astype(int))
            nucleus = create_realistic_nucleus(shape, center, radius=12, intensity=800)
            image = np.clip(image.astype(np.int32) + nucleus, 0, 65535).astype(np.uint16)

            # Add to labels
            z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
            distance = np.sqrt(((z - center[0]) / 0.5) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2)
            label[distance <= 12] = nuc["id"]

        images.append(image)
        labels.append(label)

    return np.array(images, dtype=np.uint16), np.array(labels, dtype=np.uint16)


def create_test_datasets(output_dir: Path):
    """Generate all test datasets and save to directory.

    Parameters
    ----------
    output_dir : Path
        Directory to save test data
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating test datasets...")

    # 1. Single 3D stack
    print("  - Creating single 3D stack...")
    image, labels = create_synthetic_stack(shape=(20, 256, 256), n_nuclei=3)
    tifffile.imwrite(output_dir / "simple_3d_stack.tif", image)
    tifffile.imwrite(output_dir / "simple_3d_stack_labels.tif", labels)
    print(f"    Saved: {image.nbytes / 1024:.1f} KB")

    # 2. Small 3D stack for quick tests
    print("  - Creating small 3D stack...")
    image_small, labels_small = create_synthetic_stack(shape=(10, 128, 128), n_nuclei=2)
    tifffile.imwrite(output_dir / "small_3d_stack.tif", image_small)
    tifffile.imwrite(output_dir / "small_3d_stack_labels.tif", labels_small)
    print(f"    Saved: {image_small.nbytes / 1024:.1f} KB")

    # 3. Time series (5 timepoints)
    print("  - Creating time series...")
    images, labels = create_moving_nucleus_series(n_timepoints=5, shape=(15, 200, 200))
    for t in range(len(images)):
        tifffile.imwrite(output_dir / f"time_series_T{t:03d}.tif", images[t])
        tifffile.imwrite(output_dir / f"time_series_T{t:03d}_labels.tif", labels[t])
    total_size = sum(img.nbytes for img in images) / 1024
    print(f"    Saved: {total_size:.1f} KB ({len(images)} timepoints)")

    # 4. Multi-channel 3D stack
    print("  - Creating multi-channel stack...")
    image_c0, labels_c0 = create_synthetic_stack(shape=(15, 200, 200), n_nuclei=3, seed=42)
    image_c1, _ = create_synthetic_stack(shape=(15, 200, 200), n_nuclei=3, seed=43)
    multichannel = np.stack([image_c0, image_c1], axis=1)  # (Z, C, Y, X)
    tifffile.imwrite(output_dir / "multichannel_stack.tif", multichannel)
    tifffile.imwrite(output_dir / "multichannel_stack_labels.tif", labels_c0)
    print(f"    Saved: {multichannel.nbytes / 1024:.1f} KB (2 channels)")

    print(f"\nTotal test data: {get_directory_size(output_dir) / (1024**2):.2f} MB")
    print(f"Saved to: {output_dir.absolute()}")


def get_directory_size(directory: Path) -> int:
    """Calculate total size of directory in bytes.

    Parameters
    ----------
    directory : Path
        Directory to measure

    Returns
    -------
    int
        Total size in bytes
    """
    return sum(f.stat().st_size for f in directory.glob("**/*") if f.is_file())


if __name__ == "__main__":
    # Generate test data
    test_data_dir = Path(__file__).parent.parent / "data" / "synthetic"
    create_test_datasets(test_data_dir)

    print("\nTo regenerate test data, run:")
    print("  python tests/fixtures/generate_test_data.py")
