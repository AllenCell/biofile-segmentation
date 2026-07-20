# PR 1C — IO correctness

**Owner agent:** Phase1-1C. **Branch:** `fix/code-review-main-remediation`.
**Scope (edit ONLY these source areas):** `bfs2/io/`.
**Annotate this file only.** Mark `[x]` done / `[~]` in-progress / `[-]` deferred. Fill Status + Evidence + Test on completion.

| Done | ID | Fix | Location | Status | Commit/Evidence | Test |
|------|----|-----|----------|--------|-----------------|------|
| [x] | I7 | Swap `safe_glob` args (wrong arg order) | metadata_extractor.py:312-313 | Fixed | `metadata_extractor.extract_metadata` legacy dir branch: `safe_glob(path, "*.nd2")` → `safe_glob("*.nd2", path)` (and `*.czi`), matching the correct fast-path call at :284. Directory-of-ND2/CZI inputs now resolve to the first file instead of silently failing to find any. | `test_io_remediation_1c.py::TestI7SafeGlobArgOrder` (2 tests) — PASS |
| [x] | I6 | Raise / propagate `None` instead of silent 1.0um voxel default | metadata_extractor.py:445-447 | Fixed | `metadata_extractor._extract_metadata_remote_nd2`: removed `... or 1.0` defaults; now raises `ValueError` listing missing axes when X/Y/Z voxel size is absent (matches the BioImage path `_extract_voxel_sizes` fail-fast behavior). | `test_io_remediation_1c.py::TestI6RemoteNd2VoxelHandling` (3 tests) — PASS |
| [x] | I16 | Re-raise instead of returning dummy `(1,1,1,512,512)` shape | metadata_extractor.py:602-610 | Fixed | `metadata_extractor._extract_dimensions`: exception handler now raises `ValueError("Could not extract image dimensions: ...")` instead of returning the placeholder `(1,1,1,512,512)` shape. | `test_io_remediation_1c.py::TestI16ExtractDimensionsReRaises` (2 tests) — PASS |
| [x] | I17 | Parse CZI Y voxel size separately (not reuse X) | czi_reader.py:147-155 | Fixed | `czi_reader`: extracted XML parse into `_parse_czi_pixel_sizes(xml)` returning `(x, y, z)`; now parses Zeiss `Distance Id="Y"` independently (falls back to X only when Y absent). Added `CZIReader.pixel_size_y` attribute + cache entry; `pixel_size_xy` kept as X for back-compat. | `test_io_remediation_1c.py::TestI17CziYPixelSize` (2 tests) — PASS |
| [x] | I5 | Parse voxel sizes once (dedupe ND2 metadata reopen) | metadata_extractor.py:421-444 | Fixed | `RemoteND2Reader` now parses voxel sizes during init (`voxel_size_x/y/z_um`): XY from `dCalibration` in `_parse_metadata`, Z from `dZStep`/`dZLow`/`dZHigh` in `_parse_experiment_loops`; cached + restored on cache hit. `_extract_metadata_remote_nd2` reads these from the reader and no longer calls `get_nd2_metadata_remote(url)` (eliminates the second file open + reparse). | `test_io_remediation_1c.py::TestI5ReaderParsesVoxelSizes` (3 tests) + `TestI6RemoteNd2VoxelHandling::test_present_voxel_sizes_used_without_reopen` — PASS |

## Notes / decisions

- All findings were real and fixed. No deferrals.
- **Scope:** edits confined to `bfs2/io/` — `metadata_extractor.py`, `czi_reader.py`, `remote_file_utils.py`.
- **I5/I6 interaction:** the dedupe (I5) and the fail-fast (I6) share the same call site (`_extract_metadata_remote_nd2`). Voxel sizes now come from `RemoteND2Reader` attributes and the missing-axis `ValueError` is raised there, so both are covered by one rewrite.
- **I17:** kept `pixel_size_xy` as the X value (still consumed only internally; no external reader reads it for sizing) and added a distinct `pixel_size_y`. Cache load uses `.get("pixel_size_y", pixel_size_xy)` so any pre-existing cache entry stays valid.
- **Test environment:** `nd2` was missing and installed via `uv pip install --python .venv\Scripts\python.exe nd2`. `pylibCZIrw` cannot be installed here (needs CMake + compiled `_pylibCZIrw`; no free-threaded wheel), so the I17 tests stub a minimal fake `_pylibCZIrw` module to import `czi_reader` — the `_parse_czi_pixel_sizes` helper itself only uses `xml.etree`.
- **Test command:** `.venv\Scripts\python.exe -m pytest tests/test_io_remediation_1c.py -v` → 12 passed.
- **Regression check:** `.venv\Scripts\python.exe -m pytest tests/test_io.py tests/test_io_nd2_channel_metadata.py -q` → 122 passed, 6 pre-existing failures unrelated to these changes (missing `pyarrow` for feature_schema/feature_writer).
- **Cross-cutting risk:** I6/I16 now raise where the code previously returned silently. Callers in other subsystems (preprocessing, UI) that relied on the 1.0 µm / dummy-shape fallback will now surface a `ValueError` instead of producing corrupt results — this is intentional (fail-fast) and matches the already-hardened BioImage/TIFF-folder paths, but downstream callers should ensure explicit voxel/dimension overrides exist where remote ND2 metadata is incomplete.
