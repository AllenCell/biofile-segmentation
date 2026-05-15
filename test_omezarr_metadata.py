"""
Test script to verify OME-Zarr files have metadata.

This script tests if remote OME-Zarr files (on S3) contain the required metadata
for BFS2 processing, specifically voxel sizes and dimension information.

Usage:
    python test_omezarr_metadata.py

Requirements (install first if needed):
    pip install bioio bioio-ome-zarr s3fs
"""

import sys
from pathlib import Path


def test_omezarr_metadata(url: str) -> dict:
    """
    Test if an OME-Zarr file contains metadata.

    Args:
        url: URL or path to OME-Zarr file

    Returns:
        Dictionary with metadata or error information
    """
    try:
        from bioio import BioImage
    except ImportError:
        return {
            "url": url,
            "success": False,
            "error": "bioio not installed. Run: pip install bioio bioio-ome-zarr s3fs"
        }

    result = {
        "url": url,
        "success": False,
        "error": None,
        "metadata": {}
    }

    try:
        # For S3 URLs, use anonymous access
        is_url = url.startswith(('http://', 'https://', 's3://'))

        print(f"\nTesting: {url}")
        print(f"Is URL: {is_url}")

        if is_url:
            # For HTTPS URLs, don't pass fs_kwargs (public access doesn't need it)
            # For s3:// URLs, would need fs_kwargs=dict(anon=True)
            if url.startswith('s3://'):
                print("Opening with S3 filesystem (anonymous access)...")
                img = BioImage(url, fs_kwargs=dict(anon=True))
            else:
                print("Opening with HTTP filesystem (public URL)...")
                img = BioImage(url)
        else:
            print("Opening local file...")
            img = BioImage(url)

        # Extract metadata
        result["success"] = True
        result["metadata"] = {
            "shape": img.shape,
            "dims": img.dims.order,
            "physical_pixel_sizes": {
                "X": img.physical_pixel_sizes.X,
                "Y": img.physical_pixel_sizes.Y,
                "Z": img.physical_pixel_sizes.Z,
            },
            "channel_names": img.channel_names,
            "scenes": img.scenes,
            "dtype": str(img.dtype),
        }

        # Calculate anisotropy if Z present
        if img.physical_pixel_sizes.Z and img.physical_pixel_sizes.X:
            result["metadata"]["anisotropy_ratio"] = (
                img.physical_pixel_sizes.Z / img.physical_pixel_sizes.X
            )

        print("\nMETADATA FOUND:")
        print(f"  Shape: {img.shape}")
        print(f"  Dimensions: {img.dims.order}")
        print(f"  Pixel sizes (µm):")
        print(f"    X: {img.physical_pixel_sizes.X}")
        print(f"    Y: {img.physical_pixel_sizes.Y}")
        print(f"    Z: {img.physical_pixel_sizes.Z}")
        if "anisotropy_ratio" in result["metadata"]:
            print(f"  Anisotropy (Z/X): {result['metadata']['anisotropy_ratio']:.4f}")
        print(f"  Channels: {img.channel_names}")
        print(f"  Data type: {img.dtype}")

        # Check for required metadata
        missing = []
        if not img.physical_pixel_sizes.X:
            missing.append("X pixel size")
        if not img.physical_pixel_sizes.Y:
            missing.append("Y pixel size")
        if not img.physical_pixel_sizes.Z:
            missing.append("Z pixel size")

        if missing:
            print(f"\nWARNING: Missing metadata: {', '.join(missing)}")
            result["warnings"] = missing
        else:
            print("\nSUCCESS: All required metadata present!")

    except Exception as e:
        result["error"] = str(e)
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()

    return result


def main():
    """Run tests on example URLs."""

    # Test URLs from the user's CSV file
    test_urls = [
        "https://allencell.s3.amazonaws.com/aics/emt_timelapse_dataset/data/3500006256_19_raw_converted.ome.zarr",
        "https://allencell.s3.amazonaws.com/aics/emt_timelapse_dataset/data/3500005828_43_raw_converted.ome.zarr",
    ]

    print("="*80)
    print("OME-Zarr Metadata Test Script")
    print("="*80)

    results = []
    for url in test_urls:
        result = test_omezarr_metadata(url)
        results.append(result)
        print("-"*80)

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful

    print(f"Total tested: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if failed > 0:
        print("\nFailed URLs:")
        for r in results:
            if not r["success"]:
                print(f"  {r['url']}")
                print(f"    Error: {r['error']}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
