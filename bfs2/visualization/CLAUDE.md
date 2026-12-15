# Visualization (napari / Qt) lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## Napari Layer Loading (Visualization) — Lazy Dask, not eager (CRITICAL - OOM)
This only surfaces by launching napari on a real (large/multi-overlay) dataset; unit tests use tiny arrays and won't catch the OOM. **File**: `bfs2/visualization/widgets.py`.
- **Load additional layers lazily, like the primary path.** The primary image/mask layers stream via `create_lazy_stack` (Dask — one timepoint read on demand), but the *additional-layer* loaders `_load_additional_tif_image` / `_load_additional_tif_mask` originally read every timepoint eagerly with `tifffile.imread` + `np.stack`. A plugin emitting several overlay kinds (spheroid_fluidization: streamlines/flow_arrows/vorticity) then loaded *all* kinds' full time-series into RAM at once → napari hung on launch and ate all system memory. Always use `create_lazy_stack([str(f) for f in files])` for additional TIF layers too (PR #415).
- **Pass `cache=True` to `add_image`/`add_labels` for Dask arrays.** Required for correct 3D-mode support and to avoid re-reading chunks on every slice — the primary path's `add_*_layer` in `napari_viewer.py` already does this; the additional-layer calls must match (PR #417).
- **Never materialize a lazy stack to compute stats/contrast.** Percentiles over `stack[stack>0]`, or an `np.asarray(stack)` fallback, load ALL timepoints and reintroduce the OOM. Sample one timepoint (`stack[stack.shape[0]//2]`, fall back to `stack[0]` — never the whole stack). **File**: `_add_overlay_image_layer` (PR #417).

## Napari Annotator — debugging fixes that ship by copy-into-venv (CRITICAL)
These fixes are tested by copying files into an installed `.venv`
(`...\BFS\.venv\Lib\site-packages\bfs2`), so **a pasted log may come from a build without the fix** —
and a missing new debug line is indistinguishable from "the guard ran and didn't fire". PR #651 burned
three round trips on theories the log could never have confirmed.
- **Print a build marker.** `ANNOTATION_WIDGET_BUILD` is logged right after `Created annotation interface
  with N classes`. Check it in the next log before diagnosing anything; if it's absent, the old file is loaded.
- **Reproduce instead of reading logs.** Qt/magicgui/napari all import locally under
  `QT_QPA_PLATFORM=offscreen`. Five lines disproved "the table repopulate emits the phantom selection":
  a magicgui `Table.value` assignment emits a selection event with **zero** rows, while the log showed one.
- **Scene load fires `selected_label` on EVERY Labels layer.** The secondary (nuclei) layer reports its
  default `1`, which is unannotated, so the canvas→table handler reads it as "user clicked an unannotated
  cell" and clears the table selection *and* resets the colormap. Guard those `clearSelection()` calls with
  `_row_selection_is_protected(state)`, which checks `_pending_row_selection` — armed at scene-switch
  request time. `_protected_row` alone is armed too late (after `_select_summary_row`), which is why the
  bug was intermittent.
- **Assert Z more than once.** The load path resets the camera and dims *after* the first navigation, so a
  single `set_current_step` is silently reverted. The retry chain re-asserts until a genuine user selection
  clears the protection, and reads `viewer.dims.current_step` back so a reverted write logs
  `Z navigation did not stick` instead of looking like it never happened.
- **The annotations file decides which classes exist.** The template is chosen in a different tab; letting
  `--template_file`/`--classes` replace the class list puts every saved label outside it, and annotated
  cells render default grey with nothing in the log. `extend_template_with_annotation_classes` lets a
  template only ADD. **File**: `bfs2/scripts/launch_annotator.py`.

## Qt Table Setup — a `try/except` around widget config hides a dead setup block (CRITICAL)
Never `native.setModel(...)` on a magicgui `Table`. Its native widget is a **QTableWidget**, whose
`setModel()` is a private method that **raises** (`TypeError: QTableWidget.setModel() is a private
method`) — so a `QSortFilterProxyModel` cannot be installed there. Sort the dataframe instead and
rebuild the table, like the annotation summary table does.
- **The damage is everything *after* the raise.** The View Predictions setup block wrapped the whole
  configuration in one `try/except` logging at DEBUG, with `setModel` on line 4 of 8. The
  `setSelectionMode(ExtendedSelection)` / `setSelectionBehavior(SelectRows)` /
  `_apply_selected_row_highlight()` lines below it never ran, so the table sat at Qt's defaults:
  single-**cell** selection (looks like "I can only select one row"), no selected-row highlight, and
  a corner select-all with no rows to select. Three separate-looking UI bugs, one skipped line.
- **Order the calls by consequence** inside any best-effort config block: selection/behaviour first,
  cosmetics last. And prefer a testable helper (`configure_predictions_table`) over an inline block
  — a unit test can then assert `selectionMode()`/`selectionBehavior()`/the delegate, which is the
  only way this class of failure is visible without launching napari.
- **Do not blame the handler.** Two earlier "fixes" went into the selection handler, which was
  correct all along. Verify the widget's *runtime state* (`native.selectionMode()`) before editing
  logic. `QAbstractItemView.ExtendedSelection` unscoped is **not** the culprit — it resolves fine on
  both PyQt6 and PySide6 (class-level access); scoped form is still preferred for the enum guard test.

## napari's builtin reader ignores OME `PhysicalSize` — correct metadata still shows scale 1
`read_data_with_plugins([p])` on an `.ome.tif` returns `(data,)` — a **one-element** tuple with no
metadata dict — so napari defaults every axis to scale 1. The only reader registered for `.ome.tif` in
the standard env is `napari.get_reader`; `bioio` being installed does not register a napari plugin,
and `napari-ome-zarr` only handles zarr. So "napari shows 1 for xyz" is **not** evidence that the
embedded voxel size is missing — check with `read_tiff_voxel_sizes()` before touching the file. Route
users to BFS's own viewer (it sets `scale` from the voxel params), to OME-Zarr, or to setting scale by
hand.
- The viewer has its own hardcoded `voxel_size=(0.50, 0.16, 0.16)` in `ViewerState.__init__` and
  `napari_viewer.py`; it is only reached when a caller omits the argument, but it is the same silent-
  default class.

## napari under WSL renders on the CPU unless Mesa is told to use the GPU
Under WSLg, Mesa does not pick its `d3d12` driver on its own: it tries zink (`MESA: error: ZINK:
failed to choose pdev`, `egl: failed to create dri2 screen`) and falls back to **llvmpipe**, software
OpenGL. napari still opens, but a full-size volume crawls or looks frozen, and the log shows only those
warnings. `GALLIUM_DRIVER=d3d12` gives the GPU (`D3D12 (NVIDIA …)` renderer).
`prefer_wsl_gpu_opengl()` (`bfs2/utils/wsl.py`) sets it when the process is on WSL, `/dev/dxg`
exists (GPU passthrough), Mesa can load `d3d12_dri.so` (from `LIBGL_DRIVERS_PATH` when that is set,
which is then the only place Mesa looks, else from the standard DRI directories), and the user has
not set a driver. Never set it
without the driver check: Mesa does not fall back from a `GALLIUM_DRIVER` it cannot load, so the viewer
would not start at all. It runs when `bfs2/visualization/__init__.py`
is imported, which every napari launcher does before it creates a viewer. A new launcher that opens
napari without importing `bfs2.visualization` first must call it itself. Check the renderer with
`GL.glGetString(GL.GL_RENDERER)` after creating a `QOpenGLContext`, not by watching the window open.
