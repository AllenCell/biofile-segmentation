# Feature-extraction lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## CuPy Memory Pools (CRITICAL - GPU OOM)
- **Never call `cp.cuda.set_allocator(MyPool().malloc)` and then free `cp.get_default_memory_pool()` elsewhere.** After `set_allocator`, allocations go through your private pool but `get_default_memory_pool()` returns a *different* object — so every `get_default_memory_pool().free_all_blocks()` cleanup frees the wrong (empty) pool and the real VRAM is never reclaimed. This caused per-timepoint `OutOfMemoryError` in the CP features phase on large/lattice volumes: the fast-GPU-features step grabbed VRAM into the private pool, the "Freed GPU memory pools" pre-CP cleanup was a silent no-op, and CP starved (PR #379, v2.19.x).
- **Keep the whole process on CuPy's default pool.** `_init_cupy` binds `_CP_MEM = cp.get_default_memory_pool()` (no `set_allocator`) so all existing `free_all_blocks()` calls actually work. **File**: `bfs2/features/measurement_pipeline.py`
- **Free full-volume GPU temporaries before `free_all_blocks()`.** A still-referenced array (e.g. `mask_gpu` from relabeling) is "in use", so `free_all_blocks()` can't reclaim it. `del` the relabel temporaries once the CPU result is built, *then* free. **File**: `bfs2/features/cp_measure_wrapper.py`
- **Free blocks are stream-bound.** A block freed on one stream/worker-thread is not reusable by another, so a per-timepoint `cp.asarray` can OOM even when `pool=N GB, used=0`. Call `free_all_blocks()` (no stream arg) right before the large transfer to return blocks to the driver.
- GPU-only lines can't run on CI (no GPU) → mark them `# pragma: no cover` or `codecov/patch` fails.

## Opt-in-by-Emptiness Params — empty at EVERY layer, pinned together (CP force-enable)
`batch_processor` auto-enables CellProfiler when `shape_basic`/`shape_advanced`/`percentiles` are non-empty (`needs_cp_sizeshape = bool(...)`), so `feat_cp_enabled=False` is only real if those default EMPTY everywhere. Fixing the registry (#686) was NOT enough — three more layers independently re-injected the old non-empty strings until #697: the `FeatureRequest` dataclass defaults, `params_adapter`'s CSV-read defaults (it substitutes its own default for a blank cell), and `api.py`'s `getattr(request, ..., fallback)` fallbacks. When emptiness gates behavior, align registry + dataclass + adapter + api fallbacks and pin them in one test (`test_registry_and_request_cp_optin_defaults_agree`) — a single-layer fix silently leaves every other entry point force-enabling.
