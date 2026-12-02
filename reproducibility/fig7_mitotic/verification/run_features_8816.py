"""Rerun 8816 feature extraction with the exact 3D GPU ConvexArea/Solidity/FilledArea (BFS #893).

Mirrors the GUI's run_features_action: one run_features call per input source, using the
original runs' parameter CSVs (Oct 28: denoised, nuclei + cell; Oct 31: three stages, nuclei).
Feature workers are spawned processes, so this must run as a file with PYTHONPATH set to the
BFS worktree (stdin scripts cannot be re-imported by spawn):

    set PYTHONPATH=C:\\dev\\BFS2_feat_8816_rerun
    set BFS_CHECKOUT=C:\\dev\\BFS2_feat_8816_rerun   (the default; the script refuses any other bfs2)
    set RUN_ROOT=D:\\8816_features_rerun_20261106   (the default)
    python run_features_8816.py <denoised|three> [output_subdir] [scene,scene,...]
"""

import os
import sys
import time
from pathlib import Path

# the run root holding preprocessed/, segmented/ and configs/ (junctions to the data drives)
ROOT = Path(os.environ.get("RUN_ROOT", r"D:\8816_features_rerun_20261106"))
CONFIGS = {
    "denoised": ROOT / "configs" / "params_denoised_nuclei_cell.csv",
    "three": ROOT / "configs" / "params_three_stages_nuclei.csv",
}


def main() -> None:
    import bfs2

    checkout = os.environ.get("BFS_CHECKOUT", r"C:\dev\BFS2_feat_8816_rerun")
    if not Path(bfs2.__file__).resolve().is_relative_to(Path(checkout).resolve()):
        raise SystemExit(f"bfs2 imported from {bfs2.__file__}, not from BFS_CHECKOUT={checkout}")

    from bfs2.adapters.params_adapter import params_to_feature_request
    from bfs2.api import run_features
    from bfs2.config.params_io import deserialize_mask_sets, load_params_csv

    config = sys.argv[1]
    out = ROOT / sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else ROOT
    scenes = sys.argv[3].split(",") if len(sys.argv) > 3 else None

    params = load_params_csv(CONFIGS[config])
    params["project_root"] = str(ROOT)
    sources = [s.strip() for s in params["feat_input_source"].split("|") if s.strip()]
    compartments = [
        {"dir": d, "pattern": p, "label": lab} for d, p, lab in deserialize_mask_sets(params["feat_mask_sets"])
    ]
    channels = [c for c in params["feat_selected_channels"].split(",") if c]
    print(f"bfs2 {bfs2.__file__}\nconfig {config}: sources {sources}\ncompartments {compartments}\nchannels {channels}")
    print(f"output {out}, scenes {scenes or 'all'}", flush=True)

    for src in sources:
        t0 = time.time()
        request = params_to_feature_request(
            params,
            ROOT / compartments[0]["dir"],
            ROOT / src,
            out,
            channels,
            use_gpu_flag=True,
            input_source=src,
            compartments=compartments,
            selected_scene_keys=scenes,
        )
        result = run_features(request, output_callback=lambda m: print(m, flush=True))
        print(
            f"== {src}: success={result.success} objects={result.num_objects} features={result.num_features} "
            f"path={getattr(result, 'features_path', None)} {time.time() - t0:.0f}s error={result.error_message}",
            flush=True,
        )
        if not result.success:
            sys.exit(1)


if __name__ == "__main__":
    main()
