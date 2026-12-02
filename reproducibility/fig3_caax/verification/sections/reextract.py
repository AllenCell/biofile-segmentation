"""Re-extract every committed Figure 3 / montage / S4 section from the archived volumes.

Nothing is written. The check imports the figure repository's own stagers
(`scripts/stage_figure3_orthogonal.py` and `scripts/stage_alternative_model_sections.py`),
repeats their work in memory against the read-only archive, and compares every array,
coordinate, eligible-label list, display limit and hash with what the repository commits:

  data/figure3_matched_review/{high,low}_sections.npz + metadata.json   (Fig 3E/F, montage, S4 page 1)
  data/figure3_matched_review/<model>_{high,low}_sections.npz
    + alternative_models.json                                            (S4 pages 2-4)

usage (CPU only, from anywhere):
  CUDA_VISIBLE_DEVICES= <figrepo>/.venv/bin/python -I reextract.py <figrepo> [<BFS_final_figures_20260921 folder>]
(default: the VAST copy of F:\\BFS_final_figures_20260921)
Exit 0 only if everything matches.
"""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

FIGREPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_settings  # noqa: E402

ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else repro_settings.to_vast("F:\\BFS_final_figures_20260921")
sys.path.insert(0, str(FIGREPO / "scripts"))

import pandas as pd  # noqa: E402
from render_figure2_orthogonal_preview import digest, read_sections  # noqa: E402
from score_matched_benchmark import keep_ids, read  # noqa: E402
from stage_figure3_orthogonal import select, source_and_labels  # noqa: E402

DATA = FIGREPO / "data/figure3_matched_review"
failures = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        failures.append(what)


def compare_npz(path, arrays):
    with np.load(path) as saved:
        check(sorted(saved.files) == sorted(arrays), f"{path.name}: key set ({len(arrays)} arrays)")
        bad = [
            k
            for k in arrays
            if k not in saved.files or saved[k].dtype != arrays[k].dtype or not np.array_equal(saved[k], arrays[k])
        ]
        check(not bad, f"{path.name}: every array equal in dtype and value (mismatches: {bad[:5]})")
    # The stagers write with np.savez_compressed in this same key order; numpy stamps zip
    # entries 1980-01-01, so re-serialising in memory tests the committed file's bytes too.
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    same = hashlib.sha256(buffer.getvalue()).hexdigest() == digest(path)
    check(same, f"{path.name}: re-serialised bytes equal the committed file")


t0 = time.time()
print("figure repo", FIGREPO, "archive", ROOT)
study_path = ROOT / "study.json"
meta = json.loads((DATA / "metadata.json").read_text())
check(
    digest(study_path) == meta["study_sha256"],
    f"study.json sha256 == metadata study_sha256 {meta['study_sha256'][:16]}",
)
study = json.loads(study_path.read_text())

# --- Figure 3E/F, the enlarged montage and S4 page 1 (CPSAM) -----------------------------------
for power, rid in [("high", "F3-H-S00"), ("low", "F3-L-S00")]:
    saved = meta["powers"][power]
    info = saved["metadata"]
    npz = DATA / saved["asset"]
    check(digest(npz) == saved["asset_sha256"], f"{npz.name} sha256 == metadata asset_sha256")
    record = next(r for r in study["figure3"]["records"] if r["id"] == rid)
    # source_and_labels re-hashes every image and mask and asserts the scoring receipts.
    sources, labels = source_and_labels(ROOT, record)
    for key, source in sources.items():
        rec = info["sources"][key]
        check(
            source["path"] == rec["path"] and source["sha256"] == rec["sha256"],
            f"{rid} {key}: path and sha256 {source['sha256'][:16]} equal metadata",
        )
        if "eligible_labels" in source:
            check(
                source["eligible_labels"] == rec["eligible_labels"],
                f"{rid} {key}: eligible labels ({len(rec['eligible_labels'])})",
            )
    crop, sections = select(record, labels)
    check(crop == info["xy_crop_y0_y1_x0_x1"], f"{rid}: XY crop {crop} recomputed")
    check(sections == info["sections"], f"{rid}: 4 section specs (z/y/x, labels, windows) recomputed")
    views = {}
    for key, source in sources.items():
        if key in labels:
            a = labels[key]
            views[key] = []
            for s in sections:
                z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
                z, y, x = s["z"], s["y"], s["x"]
                views[key].append(dict(xy=a[z].copy(), xz=a[z0:z1, y, x0:x1].copy(), yz=a[z0:z1, y0:y1, x].copy()))
        else:
            views[key] = read_sections(Path(source["path"]), sections, record["shape_zyx"])
    arrays = {f"{k}_{i}_{v}": a for k, ss in views.items() for i, s in enumerate(ss) for v, a in s.items()}
    compare_npz(npz, arrays)
    limits = {k: np.percentile(np.stack([s["xy"] for s in views[k]]), [1, 99.7]).tolist() for k in ("raw", "restored")}
    check(limits == info["image_limits"], f"{rid}: display limits {limits} recomputed exactly")
    del labels, views, arrays
    print(f"  {rid} done at {time.time() - t0:.0f} s", flush=True)

# --- S4 pages 2-4 (CPSAM v2, cpdino, cpdino-ViT-B) ---------------------------------------------
manifest = json.loads((DATA / "alternative_models.json").read_text())
table = FIGREPO / manifest["score_table"]
check(digest(table) == manifest["score_table_sha256"], f"{manifest['score_table']} sha256 == alternative_models.json")
scores = pd.read_csv(table)
for model, per_power in manifest["models"].items():
    for power, saved in per_power.items():
        info = meta["powers"][power]["metadata"]
        npz = DATA / saved["asset"]
        check(digest(npz) == saved["asset_sha256"], f"{npz.name} sha256 == alternative_models.json")
        data = {}
        for condition in ("raw", "restored"):
            row = scores[
                (scores["stack"] == info["scene"]) & (scores.model == model) & (scores.input == condition)
            ].iloc[0]
            path = Path(row.prediction_path)
            src = saved["sources"][condition + "_pred"]
            check(
                src["path"] == str(path) and src["sha256"] == row.prediction_sha256 and digest(path) == src["sha256"],
                f"{model} {power} {condition}: mask {src['sha256'][:16]} on disk == stack_scores == manifest",
            )
            sec = read_sections(path, info["sections"], info["shape_zyx"])
            eligible = keep_ids(read(path))
            for i, section in enumerate(sec):
                for plane, a in section.items():
                    data[f"{condition}_pred_{i}_{plane}"] = np.where(np.isin(a, eligible), a, 0)
        compare_npz(npz, data)
print(f"elapsed {time.time() - t0:.0f} s")
print("ALL MATCH" if not failures else f"{len(failures)} FAILURES")
sys.exit(1 if failures else 0)
