# Phase 3 / 3E — Postprocessing remote OME-Zarr (carried from Phase 2 IO)

**Owner agent:** Phase3-3E. **Branch:** `fix/code-review-main-remediation`. **Scope (edit ONLY):** `bfs2/postprocessing/`.
**Annotate ONLY this file.** `[x]`/`[~]`/`[-]`. Fill Status + Evidence + Test.

| Done | ID | Fix | Status | Commit/Evidence | Test |
|------|----|-----|--------|-----------------|------|
| [x] | I23 | OME-Zarr conversion not fsspec-aware -> use `bfs2.io.remote_file_utils.get_bioimage_kwargs` for remote source | Fixed | `bioimage_to_dask` now opens via `BioImage(path, **get_bioimage_kwargs(path))` (private routing flags like `_nd2_remote` stripped); matches the established pattern in `metadata_extractor.py`/`raw_extraction.py`. Local paths unchanged (kwargs == {}). | `tests/test_postprocessing/test_omezarr_remote_phase3.py` (3 I23 tests) — PASS |
| [x] | I26 | Remote-aware source existence check (no local-FS assumption) | Fixed | Added `_source_exists()`: local -> `safe_path_exists`, remote (`is_url_path`) -> fsspec `get_fs_token_paths(...).exists()` with `fs_kwargs` from `get_bioimage_kwargs`; optimistic `True` on probe error. Replaced bare `Path(path_str).exists()` in `_load_czi_acquisition_metadata` (1844) and `_load_nd2_acquisition_metadata` (1867). | `tests/test_postprocessing/test_omezarr_remote_phase3.py` (6 I26 tests) — PASS |

## Notes / decisions
- Carried from Phase 2 / 2D: live in `bfs2/postprocessing/omezarr_converter.py`. `get_bioimage_kwargs` already supplies what I23 needs.
- Both findings confirmed real on inspection. I23 was the bare `BioImage(path)` in `bioimage_to_dask` (called from `convert_single_file` for `.nd2`/`.czi`). I26 was local-only `Path.exists()` in the two `_load_*_acquisition_metadata` helpers (the finding doc points here, not the output store).
- I23 fix drops underscore-prefixed routing flags before passing kwargs to `BioImage`, because `get_bioimage_kwargs` returns `{"_nd2_remote": True}` for remote ND2 (a routing flag, not a constructor kwarg). Remote ND2 via this BioImage path remains a pre-existing limitation handled elsewhere (`RemoteND2Reader`); no regression for local/CZI.
- I26 existence helper returns `True` when a remote probe raises (network/credential error) so the caller still attempts extraction and surfaces the real error, rather than masking it as "missing".
- Scope respected: only `bfs2/postprocessing/omezarr_converter.py` edited; `bfs2/io/` imported but untouched. New imports: `get_bioimage_kwargs`, `is_url_path`, `safe_path_exists`.
- Tests run (repo root): `.venv\Scripts\python.exe -m pytest tests/test_postprocessing/test_omezarr_remote_phase3.py -q` -> 9 passed; `.venv\Scripts\python.exe -m pytest tests/test_postprocessing/test_omezarr_converter.py -q` -> 87 passed (no regressions).
