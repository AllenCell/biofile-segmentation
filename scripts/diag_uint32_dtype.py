"""Diagnose why zarr 3.1.6 rejects tifffile's uint32 dtype on Windows.

Run from a shell with tifffile, numpy, and zarr installed:
    python scripts/diag_uint32_dtype.py <path_to_uint32_mask.tif>

If no path is given, defaults to the known failing S5 C0 mask.
"""

import os
import sys
import tempfile

import numpy as np
import tifffile
import zarr

DEFAULT = (
    r"F:\Project_3.13_WinInstaller_allscenes_gui\segmented"
    r"\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
    r"\3500008161_20251118_Nikon1_25.23_40.6_S5"
    r"\3500008161_20251118_Nikon1_25.23_40.6_S5_C0_T0001_cp_masks.tif"
)

path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
print(f"Input:        {path}")
print(f"zarr version: {zarr.__version__}")
print(f"numpy version:{np.__version__}")
print()

with tifffile.TiffFile(path) as tf:
    dt = tf.series[0].dtype

print("=== tifffile dtype ===")
print(f"  repr:                    {dt!r}")
print(f"  type(dt):                {type(dt)}")
print(f"  np.dtypes.UInt32DType:   {np.dtypes.UInt32DType}")
print(f"  type(dt) is UInt32DType: {type(dt) is np.dtypes.UInt32DType}")
print(f"  dt == np.uint32:         {dt == np.uint32}")
print(f"  dt.byteorder:            {dt.byteorder!r}")
print()

d = tempfile.mkdtemp()
root = zarr.open_group(os.path.join(d, "t.zarr"), mode="w", zarr_format=2)

print("=== zarr.create_array tests ===")
try:
    root.create_array("from_tifffile", shape=(2,), chunks=(2,), dtype=dt)
    print("  tifffile dtype:         OK")
except Exception as e:
    print(f"  tifffile dtype:         FAILED -> {type(e).__name__}: {e}")

try:
    root.create_array("fresh_np", shape=(2,), chunks=(2,), dtype=np.dtype(np.uint32))
    print("  np.dtype(np.uint32):    OK")
except Exception as e:
    print(f"  np.dtype(np.uint32):    FAILED -> {type(e).__name__}: {e}")

try:
    root.create_array("string_spec", shape=(2,), chunks=(2,), dtype="uint32")
    print("  dtype='uint32' string:  OK")
except Exception as e:
    print(f"  dtype='uint32' string:  FAILED -> {type(e).__name__}: {e}")
