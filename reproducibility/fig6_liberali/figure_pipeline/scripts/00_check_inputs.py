import sys, json, hashlib, subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core import *

# v8: the four fine-tuned arms. BFS arms: one bfs batch run each from the raw OME-Zarr (preprocess, segment), then
# tracking under monrun.py (regen/tools/finish_arms.sh); HOCT arms: the BFS arm's own images and masks.
checks = []
manifest = []
for arm in ARMS:
    d = arm_dir(arm)
    r = json.loads((d / "resources.json").read_text())
    assert r["returncode"] == 0 and not r.get("killed"), f"{arm} failed"
    if arm.startswith("bfs"):
        assert "exit=0" in (d / "started_preprocess_segment.txt").read_text(), f"{arm} preprocess/segment failed"
        assert "Batch Complete" in (d / "run_track.log").read_text(errors="replace"), f"{arm} tracking incomplete"
        assert (d / "DONE_track").exists()
        paths = sorted(trk_dir(arm).glob("*_tracked.tif"))
        frames = [int(p.name.split("_T")[1][:4]) for p in paths]
        c = pd.read_csv(d / "configs/processing_parameters.csv").fillna("")
        value = lambda k: c.loc[c.Parameter == k, "Value"].astype(str).str.lower().tolist()
        assert value("track_lineage_override_csv") == [""] and value("track_division_birth_order") == ["true"]
        assert value("track_merge_split_backward") == ["true"] and value("seg_mitotic_correction") == ["true"]
        assert value("denoise_enabled") == (["true"] if arm == "bfs_dn" else ["false"])
        ims = [image_path(arm_input(arm), t) for t in range(1, 601)]
        assert all(p.exists() for p in ims)
    else:
        assert (d / "DONE_hoct").exists()
        paths = sorted((d / "RES").glob("mask*.tif"))
        frames = [int(p.stem[4:]) + 1 for p in paths]
        ims = sorted((d / "stage/images").glob("*.tif"))
        for i, m in enumerate(sorted((d / "stage/masks").glob("*.tif"))):
            assert m.resolve() == seg_path(arm_input(arm), i + 1).resolve(), (arm, m)
        for i, im in enumerate(ims):
            assert im.resolve() == image_path(arm_input(arm), i + 1).resolve(), (arm, im)
    assert frames == list(range(1, 601)), f"coverage {arm}: {len(frames)}"
    assert len(ims) == 600, (arm, len(ims))
    checks.extend(
        [
            dict(check="run_success", item=arm, value=1),
            dict(check="mask_frames", item=arm, value=len(frames)),
            dict(check="input_provenance", item=arm, value=len(ims)),
        ]
    )
for inp in ["raw", "dn"]:
    for t in range(1, 601):
        assert seg_path(inp, t).exists()
for p in (
    [arm_dir(a) / "configs/processing_parameters.csv" for a in ARMS[:2]]
    + [arm_dir(a) / "paths_csv/file_list.csv" for a in ARMS[:2]]
    + [arm_dir(a) / "resources.json" for a in ARMS]
    + [trk_dir(a) / "tracking_data.json" for a in ARMS[:2]]
    + [arm_dir(a) / "RES/res_track.txt" for a in ARMS[2:]]
    + [REGEN / "code_base_tracking.txt", arm_dir("bfs_dn") / "models/SHA256SUMS", GOLD_DIVISIONS, FOUNDER_REVIEW]
    + [
        TRUTH / "lineage.csv",
        TRUTH / "viewer_project/features/features.parquet",
        TRUTH / "lineage_override.csv",
        TRUTH / "object_id_to_track_id.csv",
    ]
):
    manifest.append(
        dict(
            path=str(p),
            size=p.stat().st_size,
            mtime_ns=p.stat().st_mtime_ns,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        )
    )
write(pd.DataFrame(checks), "input_checks.csv")
write(pd.DataFrame(manifest), "source_manifest.csv")
print(pd.DataFrame(checks).to_string(index=False))
