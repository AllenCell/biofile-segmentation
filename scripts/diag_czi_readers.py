r"""Diagnose which CZI reader path is breaking metadata extraction.

Opens the file with three independent readers and dumps dims/scenes/sizes.
The three readers correspond to the three code paths BFS uses:

  1. aicspylibczi.CziFile    — bfs2/ui/streamlit_app/pages/load_data.py fast path (~458)
  2. bioio.BioImage          — bfs2/io/metadata_extractor.py + load_data.py fallback
  3. pylibCZIrw (direct)     — bfs2/io/czi_reader.py used in preprocessing

Usage (bfs2 conda env):
    python scripts/diag_czi_readers.py <path_to_czi>

Also tries a WSL-mount translation of UNC paths (``\\server\share\...`` →
``/mnt/server/share/...``) so you can tell whether a failure is
path-translation or reader behavior.

Windows cmd example (use DOUBLE quotes, not single — cmd doesn't strip single quotes):
    python diag_czi_readers.py "\\server\share\path\file.czi"
"""

import os
import sys
import traceback
from pathlib import Path

# Optional env-var fallback so you can run the script repeatedly against the
# same file during a debugging session without retyping the full path. No
# embedded default — the script deliberately does not ship with any internal
# share path baked in.
ENV_DEFAULT_VAR = "BFS2_DIAG_CZI_PATH"


def unc_to_wsl(path: str) -> str | None:
    """Translate a UNC path ``\\\\server\\share\\...`` to ``/mnt/server/share/...`` if it exists."""
    if not path.startswith("\\\\"):
        return None
    parts = path.replace("\\", "/").lstrip("/").split("/")
    if len(parts) < 2:
        return None
    candidate = "/mnt/" + "/".join(parts)
    return candidate if Path(candidate).exists() else None


def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(f"=== {title}")
    print("=" * 70)


def try_aicspylibczi(path: str) -> None:
    banner(f"aicspylibczi  |  {path}")
    try:
        from aicspylibczi import CziFile
    except ImportError as e:
        print(f"  IMPORT FAILED: {e}")
        return
    try:
        czi = CziFile(path)
        print(f"  dims string:     {czi.dims!r}")
        print(f"  is_mosaic:       {czi.is_mosaic()}")
        ds = czi.get_dims_shape()
        print(f"  get_dims_shape(): {len(ds)} entry(ies)")
        for i, d in enumerate(ds[:3]):
            print(f"    [{i}] {d}")
        if len(ds) > 3:
            print(f"    ... and {len(ds) - 3} more")
        size = czi.size
        print(f"  size:            {size}")
    except Exception:
        print("  RAISED:")
        traceback.print_exc()


def try_bioio(path: str) -> None:
    banner(f"bioio.BioImage  |  {path}")
    try:
        from bioio import BioImage
    except ImportError as e:
        print(f"  IMPORT FAILED: {e}")
        return
    try:
        bio = BioImage(path)
        print(f"  current_scene:   {bio.current_scene!r}")
        print(f"  dims:            {bio.dims}")
        print(f"  shape:           {bio.shape}")
        try:
            scenes = list(bio.scenes)
        except Exception as e:
            print(f"  bio.scenes iteration FAILED: {type(e).__name__}: {e}")
            scenes = []
        print(f"  len(scenes):     {len(scenes)}")
        if scenes:
            print(f"  scenes[:5]:      {scenes[:5]}")
            print(f"  scenes[-3:]:     {scenes[-3:]}")
        try:
            dd = bio.dask_data
            print(f"  dask_data.shape: {dd.shape}")
            dd_dims = getattr(dd, "dims", None)
            dd_sizes = getattr(dd, "sizes", None)
            if dd_dims is not None:
                print(f"  dask_data.dims:  {dd_dims}")
            if dd_sizes is not None:
                print(f"  dask_data.sizes: {dict(dd_sizes)}")
            if dd_dims is None and dd_sizes is None:
                print("  dask_data has no dims/sizes (plain dask.Array, not xarray)")
        except Exception as e:
            print(f"  dask_data FAILED: {type(e).__name__}: {e}")

        # Probe a few scenes to see whether dims differ per scene.
        for idx in [1, min(40, len(scenes) - 1), len(scenes) - 1] if len(scenes) > 1 else []:
            if idx <= 0:
                continue
            try:
                bio.set_scene(idx)
                print(f"  set_scene({idx}) -> dims={bio.dims} shape={bio.shape}")
            except Exception as e:
                print(f"  set_scene({idx}) FAILED: {type(e).__name__}: {e}")
    except Exception:
        print("  RAISED:")
        traceback.print_exc()


def try_pylibczirw(path: str) -> None:
    banner(f"pylibCZIrw (direct)  |  {path}")
    try:
        from pylibCZIrw import czi as _czi
    except ImportError as e:
        print(f"  IMPORT FAILED: {e}")
        return
    try:
        with _czi.open_czi(path) as r:
            try:
                from _pylibCZIrw import DimensionIndex as DI  # noqa: F401

                get = r.GetDimensionSize
                print(f"  DI.S: {get(DI.S)}")
                print(f"  DI.T: {get(DI.T)}")
                print(f"  DI.C: {get(DI.C)}")
                print(f"  DI.Z: {get(DI.Z)}")
            except Exception as e:
                # Fallback: total_bounding_box attribute
                print(f"  DimensionIndex probe failed ({e}); trying total_bounding_box")
                tbb = r.total_bounding_box
                print(f"  total_bounding_box: {tbb}")
            try:
                print(f"  scenes_bounding_rectangle count: {len(r.scenes_bounding_rectangle)}")
            except Exception as e:
                print(f"  scenes_bounding_rectangle: {e}")
    except Exception:
        print("  RAISED:")
        traceback.print_exc()


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1].strip():
        path = sys.argv[1]
    else:
        path = os.environ.get(ENV_DEFAULT_VAR, "").strip()
    if not path:
        print(
            f"Usage: python {Path(sys.argv[0]).name} <path_to_czi>\n"
            f"  Or set {ENV_DEFAULT_VAR}=<path> in the environment."
        )
        return 2
    # Windows cmd.exe does not strip single quotes — if the user quoted the
    # path with ' or ", they leak into argv and every reader fails on a bogus
    # "CWD/'\\\\server\\..." path. Strip matched surrounding quotes defensively.
    if len(path) >= 2 and path[0] == path[-1] and path[0] in ("'", '"'):
        path = path[1:-1]
    print(f"Input:  {path}")
    print(f"Exists: {Path(path).exists()}")

    for reader in (try_aicspylibczi, try_bioio, try_pylibczirw):
        reader(path)

    translated = unc_to_wsl(path)
    if translated and translated != path:
        print()
        print("#" * 70)
        print(f"# Retrying with WSL-translated path: {translated}")
        print("#" * 70)
        for reader in (try_aicspylibczi, try_bioio, try_pylibczirw):
            reader(translated)
    elif path.startswith("\\\\"):
        print()
        print("NOTE: UNC path given but no matching /mnt/<server>/... WSL mount found.")
        print("      Create one with `sudo mkdir -p /mnt/<server> && sudo mount -t drvfs '\\\\<server>' /mnt/<server>`")
        print("      or run this script from Windows directly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
