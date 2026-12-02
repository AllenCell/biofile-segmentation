"""Build step 3's FeatureRequests from the two pinned CSVs with one BFS tree, and print them as JSON.

The driver (run_features_8816.py) builds one request per input source with params_to_feature_request
and hands it to bfs2.api.run_features. This script makes the same requests and stops there: nothing is
measured and no GPU is used. Run it once per BFS tree and diff the two outputs to show that a tree
builds the requests the published tables were made from.

    python -I -B request_parity.py <bfs_tree> <run_root>   > requests_<tree>.json

<bfs_tree>  a BFS checkout (or `git archive <commit> bfs2` unpacked); bfs2 must import from it
<run_root>  the driver's RUN_ROOT layout: preprocessed/<stage> and segmented/<mask folder> (links are
            enough) and configs/params_{denoised_nuclei_cell,three_stages_nuclei}.csv (from paper_params/)

Paths are printed relative to <run_root>; analysis_id and run_id are dropped (each request draws new ones).
"""

import dataclasses
import json
import os
import sys
from pathlib import Path

tree, root = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(tree))

import bfs2  # noqa: E402

if not Path(bfs2.__file__).resolve().is_relative_to(tree):
    raise SystemExit(f"bfs2 imported from {bfs2.__file__}, not from {tree}")

from bfs2.adapters.params_adapter import params_to_feature_request  # noqa: E402
from bfs2.config.params_io import deserialize_mask_sets, load_params_csv  # noqa: E402
from bfs2.features.cp_measure_wrapper import HAS_CP_MEASURE  # noqa: E402

CONFIGS = {"denoised": "params_denoised_nuclei_cell.csv", "three": "params_three_stages_nuclei.csv"}


def plain(value):
    # not resolve(): the run root's stage folders are links, and the request keeps the link path
    if isinstance(value, (Path, str)) and os.path.isabs(value) and Path(os.path.abspath(value)).is_relative_to(root):
        return "<run_root>/" + Path(os.path.abspath(value)).relative_to(root).as_posix()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


out = {"bfs2": str(Path(bfs2.__file__).resolve().relative_to(tree)), "version": getattr(bfs2, "__version__", "")}
out["HAS_CP_MEASURE"] = HAS_CP_MEASURE
for config, name in CONFIGS.items():
    params = load_params_csv(root / "configs" / name)
    params["project_root"] = str(root)
    sources = [s.strip() for s in params["feat_input_source"].split("|") if s.strip()]
    compartments = [
        {"dir": d, "pattern": p, "label": lab} for d, p, lab in deserialize_mask_sets(params["feat_mask_sets"])
    ]
    channels = [c for c in params["feat_selected_channels"].split(",") if c]
    for src in sources:
        request = params_to_feature_request(
            params,
            root / compartments[0]["dir"],
            root / src,
            root / "out",
            channels,
            use_gpu_flag=True,
            input_source=src,
            compartments=compartments,
            selected_scene_keys=None,
        )
        fields = {f.name: plain(getattr(request, f.name)) for f in dataclasses.fields(request)}
        fields.pop("analysis_id", None)
        fields.pop("run_id", None)
        out[f"{config}:{src}"] = fields
print(json.dumps(out, indent=1, sort_keys=True, default=str))
