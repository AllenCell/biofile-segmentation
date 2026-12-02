"""Compare the S11 (Liberali organoid, formerly Figure 6) arms regenerated on BFS main with the published arms, and
list what in the figure would change.

    python compare.py                       # both parts, after jobs/s11.jobs has finished
    python compare.py --part direct         # part 1 only (minutes)
    python compare.py --part direct --regen <published regen dir> --frames 1-30   # self-test: all identical

Run with any Python that has numpy, pandas and tifffile (the figure build's is the default for part 2); no BFS
import, no GPU. Reads the published arms (sweeps/finetune/regen), the published v9 build and the guide read-only;
writes only under --out (default s11/compare_out).

Part 1, direct (per BFS arm, frame by frame):
  * provenance: every job receipt names BFS df2b8ce56 and a bfs2.__file__ in its tree, every segmentation chunk
    loaded the same v5 plan (the engine job's sha256) and read inputs whose sha256 equal the published record;
  * segmentation masks (segmented/<input>_3d_flows, what the figure scores): published masks are first checked
    against the guide's expected sha256; then pixel identity, object counts (all, and >= 100 um3 as the figure
    gates them), objects matched at IoU > 0.5, foreground Dice, voxels that changed owner, and the ROI box;
  * BFS tracking (tracking_data.json): tracks, detections, divisions, per-frame tracked objects;
  * HOCT (RES): tracks, divisions.
Part 2, figure: the published v9 figure pipeline (code, vendor/ and timing samples copied to <out>/v9) with
config.py pointed at the regenerated arms (ROOT stays the project, so every gold input is the published one; panel
g keeps the published idle-GPU tracking timings), run end to end with run_all.py --in-place. Then every scored CSV
is diffed with the published build's, the README headline table is printed published vs regenerated, the changed
values are mapped to panels, and manuscript_text.py's Results/Methods/legend text is diffed.
Outputs: <out>/summary.md, direct_seg_<arm>.csv, direct_windows.csv, figure_csv_diff.csv, manuscript_text.diff,
<out>/v9/figure/fig.pdf (the regenerated figure).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402  (the guide's settings; repro_settings.resolve: a recorded path's archive copy)

REPO = Path(__file__).resolve().parents[3]  # the BFS checkout this file is in
S11 = Path(__file__).resolve().parent
PROJ = "/mnt/d/BFS2_Projects/Project_Liberali_Organoid"
PUB = repro_settings.resolve(f"{PROJ}/sweeps/finetune/regen")  # the published arms, where the archive files them
V9 = repro_settings.resolve(f"{PROJ}/figure_preprocessing_ablation/v9")  # not archived: read where it was
GUIDE = REPO / "reproducibility/fig6_liberali"
FIG_PY = repro_settings.env_python("BFS2_TRT11")  # the v9 build's interpreter (config.PYTHON)
HEAD = "df2b8ce56281106ed1968f6f6c7e757db0f6409c"
TREE = str(REPO)
SCENE = "fused.ome_S0"
VOXEL_UM3 = 2.0 * 0.26 * 0.26
MIN_VOL_UM3 = 100.0  # config.MIN_VOL_UM3: the figure ignores smaller predicted objects
ARMS = {
    "raw": dict(
        project="fig6_ft_raw",
        hoct="hoct_ft_raw",
        seg="FixedOffsetCorrected_Crop_3d_flows",
        masks="ft_masks_raw_T0001-0600.sha256",
        fig="bfs_raw",
        hfig="hoct_raw",
    ),
    "dn": dict(
        project="fig6_ft_dn",
        hoct="hoct_ft_dn",
        seg="FixedOffsetCorrected_Denoised_Crop_3d_flows",
        masks="ft_masks_denoised_T0001-0600.sha256",
        fig="bfs_dn",
        hfig="hoct_dn",
    ),
}
WINDOWS = [(1, 100), (101, 200), (201, 300), (301, 400), (401, 500), (501, 600)]
# Which scored CSV feeds which panel (v9 lib/plotting_revision.py and lib/plotting.py).
PANELS = {
    "example_manifest.csv": "b",
    "example_outlines.csv": "b",
    "example_contrast.csv": "b",
    "goldmask_per_frame.csv": "c",
    "goldmask_summary.csv": "c",
    "gold_ctc.csv": "c",
    "gold_division_windows.csv": "d",
    "gold_founders.csv": "d",
    "founder_reviewed.csv": "d",
    "trees.csv": "e",
    "gold_trees_display.csv": "e",
    "founder_anchors.csv": "e",
    "gold_founder_anchors.csv": "e",
    "progenitor_roots.csv": "e",
    "gold_division_calls.csv": "e",
    "stability.csv": "f",
    "stability_short_windows.csv": "f",
    "cost.csv": "g",
    "gold_divisions.csv": "legend/Results text",
    "gold_lineage_summary.csv": "legend/Results text",
    "comparison.csv": "supplementary comparison table",
    "founder_accuracy_evaluable.csv": "supplementary founders",
}
# Columns that only name where a build or an input lives (cost.csv's source is the build's own timing folder).
PATH_COLUMNS = {"source", "path", "source_output_dir", "file"}
# Files that differ between any two builds (paths, hashes of inputs, code manifest, timing source).
BOOKKEEPING = {
    "source_manifest.csv",
    "code_manifest.csv",
    "gold_inputs.csv",
    "gold_mask_inputs.csv",
    "input_checks.csv",
    "runtime_versions.csv",
    "source_code_versions.csv",
    "acceptance_checks.csv",
    "timing_checks.csv",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def frames_arg(s):
    lo, hi = (int(x) for x in s.split("-"))
    return list(range(lo, hi + 1))


# ------------------------------------------------------------------------------------------------------ provenance
def provenance(regen):
    """What every job receipt says: tree, bfs2 file, plan, inputs. Problems are listed, never fatal."""
    out, problems = {}, []
    eng = regen / "engine/receipt.json"
    plan = None
    if eng.exists():
        e = json.loads(eng.read_text())
        plan = e["plan_sha256"]
        out["engine"] = {
            k: e.get(k)
            for k in (
                "plan",
                "plan_sha256",
                "plan_bytes",
                "built_by_this_job",
                "build_seconds",
                "engine_io_dtype",
                "weights_sha256",
                "tree_head",
            )
        }
        out["engine"]["tensorrt"] = e["versions"].get("tensorrt")
        out["engine"]["torch"] = e["versions"].get("torch")
    else:
        problems.append("no engine receipt")
    for arm, a in ARMS.items():
        rs = sorted((regen / "seg_chunks" / arm).glob("*/receipt.json"))
        rows = []
        for p in rs:
            r = json.loads(p.read_text())
            bad_inputs = [f["file"] for f in r["inputs"]["files"] if f["sha256"] != f["expected_sha256"]]
            row = dict(
                chunk=p.parent.name,
                head_ok=r["tree_head"] == HEAD,
                bfs2_ok=r["bfs2_file"].startswith(TREE + "/bfs2/"),
                plan_ok=r["engine_after"]["plan_sha256"] == plan == r["engine_before"]["plan_sha256"],
                inputs=len(r["inputs"]["files"]),
                inputs_bad=len(bad_inputs),
                inputs_after_bad=len(r["inputs_after_run"]["mismatched"]),
                log_missing=r["log_checks"]["missing"],
                log_forbidden=r["log_checks"]["forbidden_present"],
                seconds=(r.get("resources") or {}).get("seconds"),
                peak_gpu_gb=(r.get("resources") or {}).get("peak_gpu_gb"),
            )
            rows.append(row)
            if (
                not (row["head_ok"] and row["bfs2_ok"] and row["plan_ok"])
                or row["inputs_bad"]
                or row["inputs_after_bad"]
                or row["log_missing"]
                or row["log_forbidden"]
            ):
                problems.append(f"{arm} {p.parent.name}: {row}")
        out[f"seg_{arm}"] = rows
        n_inputs = sum(r["inputs"] for r in rows)
        if n_inputs != 1200:
            problems.append(f"{arm}: chunk receipts cover {n_inputs} inputs, not 1200")
        p = regen / a["project"] / "receipt_track.json"
        if p.exists():
            r = json.loads(p.read_text())
            out[f"track_{arm}"] = dict(
                head_ok=r["tree_head"] == HEAD,
                bfs2_ok=r["bfs2_file"].startswith(TREE),
                returncode=r["returncode"],
                summary=r.get("summary"),
                inputs_checked=(r.get("inputs") or {}).get("checked"),
                inputs_bad=len((r.get("inputs") or {}).get("mismatched", [])),
            )
        else:
            problems.append(f"{arm}: no tracking receipt")
        p = regen / a["hoct"] / "receipt.json"
        if p.exists():
            r = json.loads(p.read_text())
            out[f"hoct_{arm}"] = dict(
                returncode=r["returncode"], scip_fallback_lines=r["scip_fallback_lines"], res_masks=r["res_masks"]
            )
        else:
            problems.append(f"{arm}: no HOCT receipt")
    return out, problems


# ------------------------------------------------------------------------------------------------- segmentation
def label_sizes(m):
    ids, counts = np.unique(m[m > 0], return_counts=True)
    return dict(zip(ids.tolist(), counts.tolist()))


def roi_box(seg_dir, t):
    p = seg_dir / "PreprocessCrops" / f"{SCENE}_C0_T{t:04d}_nuclei_3d_flows_masks_metadata.json"
    return json.loads(p.read_text()).get("roi") if p.exists() else None


def compare_frame(pub_dir, new_dir, t, expected):
    name = f"{SCENE}_C0_T{t:04d}_cp_masks.tif"
    pp, pn = pub_dir / name, new_dir / name
    row = dict(t=t, published_sha_ok=None, present=pn.exists())
    rel = f"{pub_dir.parent.name}/{SCENE}/{name}"
    row["published_sha_ok"] = digest(pp) == expected.get(rel)
    if not pn.exists():
        return row
    a, b = tifffile.imread(pp), tifffile.imread(pn)
    assert a.shape == b.shape, (t, a.shape, b.shape)
    sa, sb = label_sizes(a), label_sizes(b)
    big = MIN_VOL_UM3 / VOXEL_UM3
    both = (a > 0) & (b > 0)
    keys, n = np.unique(a[both].astype(np.int64) * (1 << 32) + b[both].astype(np.int64), return_counts=True)
    ia, ib = keys >> 32, keys & 0xFFFFFFFF
    iou = n / (np.array([sa[k] for k in ia.tolist()]) + np.array([sb[k] for k in ib.tolist()]) - n) if len(n) else n
    matched = iou > 0.5  # IoU > 0.5 pairs are one-to-one
    owner_same = int(n[matched].sum())
    fa, fb = int((a > 0).sum()), int((b > 0).sum())
    row.update(
        identical=bool(np.array_equal(a, b)),
        n_pub=len(sa),
        n_new=len(sb),
        n_pub_ge100=sum(v >= big for v in sa.values()),
        n_new_ge100=sum(v >= big for v in sb.values()),
        matched=int(matched.sum()),
        only_pub=len(sa) - int(matched.sum()),
        only_new=len(sb) - int(matched.sum()),
        mean_iou_matched=float(iou[matched].mean()) if matched.any() else np.nan,
        fg_dice=2 * int(both.sum()) / (fa + fb) if fa + fb else 1.0,
        voxels_changed_owner=fa + fb - int(both.sum()) - owner_same,  # in one mask only, or not in a matched pair
        roi_pub=roi_box(pub_dir, t),
        roi_new=roi_box(new_dir, t),
    )
    row["roi_same"] = row["roi_pub"] == row["roi_new"]
    return row


def direct(regen, frames, out):
    lines, windows = [], []
    for arm, a in ARMS.items():
        expected = {}
        for line in (GUIDE / "expected" / a["masks"]).read_text().splitlines():
            sha, rel = line.split(maxsplit=1)
            expected[rel] = sha
        pub_dir = PUB / a["project"] / "segmented" / a["seg"] / SCENE
        new_dir = regen / a["project"] / "segmented" / a["seg"] / SCENE
        with ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(lambda t: compare_frame(pub_dir, new_dir, t, expected), frames))
        df = pd.DataFrame(rows)
        df.to_csv(out / f"direct_seg_{arm}.csv", index=False)
        if not df.published_sha_ok.all():
            lines.append(
                f"- **{arm}: {int((~df.published_sha_ok).sum())} published masks differ from the guide's "
                f"expected sha256** (the baseline is not the published data)"
            )
        have = df[df.present]
        if have.empty:
            lines.append(f"- {arm}: no regenerated masks yet under {new_dir}")
            continue
        for lo, hi in WINDOWS + [(min(frames), max(frames))]:
            q = have[have.t.between(lo, hi)]
            if q.empty:
                continue
            windows.append(
                dict(
                    arm=arm,
                    first=lo,
                    last=hi,
                    frames=len(q),
                    identical=int(q.identical.sum()),
                    n_pub=int(q.n_pub.sum()),
                    n_new=int(q.n_new.sum()),
                    n_pub_ge100=int(q.n_pub_ge100.sum()),
                    n_new_ge100=int(q.n_new_ge100.sum()),
                    frames_count_changed=int((q.n_pub_ge100 != q.n_new_ge100).sum()),
                    matched=int(q.matched.sum()),
                    only_pub=int(q.only_pub.sum()),
                    only_new=int(q.only_new.sum()),
                    mean_fg_dice=float(q.fg_dice.mean()),
                    voxels_changed_owner=int(q.voxels_changed_owner.sum()),
                    roi_boxes_changed=int((~q.roi_same).sum()),
                )
            )
        ch = have[have.n_pub_ge100 != have.n_new_ge100]
        lines.append(
            f"- {arm}: {len(have)}/{len(df)} frames regenerated, {int(have.identical.sum())} pixel-identical; "
            f"objects >= 100 um3 {int(have.n_pub_ge100.sum())} -> {int(have.n_new_ge100.sum())}; "
            f"{int(have.only_pub.sum())} published objects and {int(have.only_new.sum())} new objects have no "
            f"IoU > 0.5 partner; mean foreground Dice {have.fg_dice.mean():.4f}; ROI box changed on "
            f"{int((~have.roi_same).sum())} frames; count changed on {len(ch)} frames"
            + (
                f" (largest: {', '.join(f'T{r.t} {r.n_pub_ge100}->{r.n_new_ge100}' for r in ch.assign(d=(ch.n_new_ge100 - ch.n_pub_ge100).abs()).nlargest(8, 'd').itertuples())})"
                if len(ch)
                else ""
            )
        )
    if windows:
        pd.DataFrame(windows).to_csv(out / "direct_windows.csv", index=False)
    return lines, windows


def bfs_tracks(path):
    tracks = json.loads(Path(path).read_text())["tracks"]
    kids, per_t = {}, {}
    for ds in tracks.values():
        p = int(sorted(ds, key=lambda d: d["timepoint"])[0].get("parent_id") or 0)
        if p:
            kids[p] = kids.get(p, 0) + 1
        for d in ds:
            per_t[int(d["timepoint"])] = per_t.get(int(d["timepoint"]), 0) + 1
    return (
        dict(
            tracks=len(tracks),
            detections=sum(len(v) for v in tracks.values()),
            divisions=sum(v >= 2 for v in kids.values()),
        ),
        per_t,
        tracks,
    )


def ctc_tracks(res):
    rows = np.loadtxt(Path(res) / "res_track.txt", dtype=int, ndmin=2)
    kids = {}
    for _, _, _, p in rows:
        if p:
            kids[p] = kids.get(p, 0) + 1
    return dict(tracks=len(rows), divisions=sum(v >= 2 for v in kids.values()))


def tracking(regen):
    lines = []
    for arm, a in ARMS.items():
        rel = Path("tracked") / (a["seg"] + "_tracked") / SCENE / "tracking_data.json"
        if not (regen / a["project"] / rel).exists():
            lines.append(f"- {arm} BFS tracking: not regenerated yet")
        else:
            sp, tp, trp = bfs_tracks(PUB / a["project"] / rel)
            sn, tn, trn = bfs_tracks(regen / a["project"] / rel)
            frames = sorted(set(tp) | set(tn))
            changed = [t for t in frames if tp.get(t) != tn.get(t)]
            lines.append(
                f"- {arm} BFS tracking: tracks {sp['tracks']} -> {sn['tracks']}, detections "
                f"{sp['detections']} -> {sn['detections']}, divisions {sp['divisions']} -> {sn['divisions']}; "
                f"tracked objects differ on {len(changed)} of {len(frames)} frames; tracks "
                f"{'IDENTICAL' if trp == trn else 'differ'}"
            )
        res = regen / a["hoct"] / "RES"
        if not (res / "res_track.txt").exists():
            lines.append(f"- {arm} HOCT: not regenerated yet")
        else:
            hp, hn = ctc_tracks(PUB / a["hoct"] / "RES"), ctc_tracks(res)
            lines.append(
                f"- {arm} HOCT: tracks {hp['tracks']} -> {hn['tracks']}, divisions {hp['divisions']} -> "
                f"{hn['divisions']}"
            )
    return lines


# ------------------------------------------------------------------------------------------------------- figure
def rescore(regen, out):
    """The v9 build re-run on the regenerated arms. Returns (build dir, failure or None)."""
    for a in ARMS.values():
        for need in (regen / a["project"] / "DONE_track", regen / a["hoct"] / "DONE_hoct"):
            if not need.exists():
                return None, f"{need} missing: run part 2 after every job in jobs/s11.jobs finished"
    b = out / "v9"
    if b.exists():
        shutil.rmtree(b)
    b.mkdir(parents=True)
    for name in ("config.py", "draft_status.json", "run_all.py", "ctc_to_json.original.py"):
        shutil.copy2(V9 / name, b / name)
    for name in ("lib", "scripts", "tests", "vendor", "timing"):
        shutil.copytree(V9 / name, b / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    (b / "panels").mkdir()
    for p in (V9 / "panels").glob("*.py"):
        shutil.copy2(p, b / "panels" / p.name)
    cfg = (b / "config.py").read_text()
    patches = [
        ("ROOT = BASE.parents[1]", f"ROOT = Path({str(PROJ)!r})"),
        ('REGEN = ROOT / "sweeps/finetune/regen"', f"REGEN = Path({str(regen)!r})"),
        (
            'TIMING_RUN = {arm: REGEN / "timing_idle" / d.name for arm, d in ARM_RUN.items()}',
            f'TIMING_RUN = {{arm: Path({str(PUB)!r}) / "timing_idle" / d.name for arm, d in ARM_RUN.items()}}',
        ),
    ]
    for old, new in patches:
        assert cfg.count(old) == 1, f"config.py: {old!r} occurs {cfg.count(old)} times"
        cfg = cfg.replace(old, new)
    (b / "config.py").write_text(cfg)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    with open(out / "rescore.log", "w") as log:
        rc = subprocess.run(
            [FIG_PY, str(b / "run_all.py"), "--in-place"], cwd=b, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    if rc:
        tail = (out / "rescore.log").read_text(errors="replace").strip().splitlines()[-3:]
        return b, f"run_all.py exited {rc}; last lines: {tail} (stage logs in {b / 'logs'})"
    return b, None


def cell_diff(pa, pb):
    a, b = pd.read_csv(pa), pd.read_csv(pb)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return dict(shape_pub=f"{a.shape}", shape_new=f"{b.shape}", cells_changed=np.nan, rows=None)
    diff = pd.DataFrame(False, index=a.index, columns=a.columns)
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            diff[c] = ~np.isclose(a[c].astype(float), b[c].astype(float), rtol=0, atol=1e-9, equal_nan=True)
        else:
            diff[c] = a[c].astype(str) != b[c].astype(str)
    rows = diff.any(axis=1)
    return dict(
        shape_pub=f"{a.shape}",
        shape_new=f"{b.shape}",
        cells_changed=int(diff.values.sum()),
        columns=[c for c in a.columns if diff[c].any()],
        rows=(a[rows], b[rows]),
    )


def headline(data):
    gm = pd.read_csv(data / "goldmask_summary.csv").set_index("arm")
    gc = pd.read_csv(data / "gold_ctc.csv").set_index("arm")
    gd = pd.read_csv(data / "gold_divisions.csv")
    gf = pd.read_csv(data / "gold_founders.csv")
    fr = pd.read_csv(data / "founder_reviewed.csv")
    rows = []
    for arm in ("bfs_dn", "bfs_raw", "hoct_dn", "hoct_raw"):
        d1 = gd[(gd.arm == arm) & (gd.scope == "gold_masks")].iloc[0]
        d2 = gd[(gd.arm == arm) & (gd.scope == "held_out")].iloc[0]
        f262 = gf[(gf.arm == arm) & (gf.t == gf.t.max())].iloc[0]
        f300 = fr[(fr.arm == arm) & (fr.reference == "reviewed")].iloc[0]
        rows.append(
            {
                "arm": arm,
                "detection F1 T12-262": f"{gm.loc[arm, 'f1']:.3f}",
                "TRA / BC(2)": f"{gc.loc[arm, 'TRA']:.3f} / {gc.loc[arm, 'BC2']:.2f}",
                "division F1 T13-272 (found/gold, false)": f"{d1.f1:.2f} ({d1.tp}/{d1.n_gold}, {d1.fp})",
                "division F1 held-out T273-400": f"{d2.f1:.2f} ({d2.tp}/{d2.n_gold}, {d2.fp})",
                "founders T262 / T300": f"{f262.n_correct}/{f262.n_gold} / {f300.n_correct}/{f300.n_truth}",
            }
        )
    return pd.DataFrame(rows).set_index("arm")


def figure_diff(build, out):
    lines, rows = [], []
    pub, new = V9 / "data", build / "data"
    for p in sorted(pub.glob("*.csv")):
        q = new / p.name
        if not q.exists():
            rows.append(dict(file=p.name, panel=PANELS.get(p.name, ""), status="missing in rebuild"))
            continue
        if digest(p) == digest(q):
            rows.append(dict(file=p.name, panel=PANELS.get(p.name, ""), status="identical"))
            continue
        d = cell_diff(p, q)
        rows.append(
            dict(
                file=p.name,
                panel=PANELS.get(p.name, ""),
                status="bookkeeping" if p.name in BOOKKEEPING or set(d.get("columns") or ["?"]) <= PATH_COLUMNS else "changed",
                cells_changed=d["cells_changed"],
                shape_pub=d["shape_pub"],
                shape_new=d["shape_new"],
            )
        )
        if p.name in PANELS and not set(d.get("columns") or ["?"]) <= PATH_COLUMNS and d["rows"] is not None and len(d["rows"][0]) and len(d["rows"][0]) <= 40:
            a, b = d["rows"]
            lines.append(f"\n#### {p.name} (panel {PANELS[p.name]}): {len(a)} rows changed\n")
            lines.append("published:\n```\n" + a.to_string(index=False, max_colwidth=40) + "\n```")
            lines.append("regenerated:\n```\n" + b.to_string(index=False, max_colwidth=40) + "\n```")
    table = pd.DataFrame(rows)
    table.to_csv(out / "figure_csv_diff.csv", index=False)
    head = ["\n### Headline table (guide README) published -> regenerated\n"]
    hp, hn = headline(pub), headline(new)
    for arm in hp.index:
        cells = [
            f"{c}: {hp.loc[arm, c]}" + ("" if hp.loc[arm, c] == hn.loc[arm, c] else f" -> **{hn.loc[arm, c]}**")
            for c in hp.columns
        ]
        head.append(f"- {arm}: " + "; ".join(cells))
    changed = table[table.status == "changed"]
    panels = sorted({PANELS[f] for f in changed.file if f in PANELS})
    head.append(
        f"\nScored CSVs: {int((table.status == 'identical').sum())} identical, {len(changed)} changed, "
        f"{int((table.status == 'bookkeeping').sum())} bookkeeping (paths, input hashes, code manifest). "
        f"Panels/text whose data changed: {', '.join(panels) if panels else 'none'}."
    )
    # Manuscript text (Results paragraph, STAR Methods, legend), every number read from the scored CSVs.
    texts = []
    for b in (V9, build):
        r = subprocess.run([FIG_PY, str(GUIDE / "manuscript_text.py"), str(b)], capture_output=True, text=True)
        texts.append(r.stdout if r.returncode == 0 else f"manuscript_text.py failed: {r.stderr[-2000:]}")
    diff = list(
        difflib.unified_diff(texts[0].splitlines(), texts[1].splitlines(), "published v9", "regenerated", lineterm="")
    )
    (out / "manuscript_text.diff").write_text("\n".join(diff) + "\n")
    n_changed = sum(line.startswith("+") and not line.startswith("+++") for line in diff)
    head.append(
        f"Manuscript text: {'unchanged' if not diff else f'{n_changed} lines change'} ({out / 'manuscript_text.diff'}). "
        f"Regenerated figure: {build / 'figure/fig.pdf'}."
    )
    return head + lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["all", "direct", "figure"], default="all")
    ap.add_argument("--regen", type=Path, default=S11, help="folder holding fig6_ft_{raw,dn} and hoct_ft_{raw,dn}")
    ap.add_argument("--frames", type=frames_arg, default=list(range(1, 601)))
    ap.add_argument("--out", type=Path, default=S11 / "compare_out")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    md = [f"# S11 BFS arms on BFS main {HEAD[:9]} vs published (172e3ef74)\n", f"regenerated: {a.regen}\n"]
    if a.part in ("all", "direct"):
        prov, problems = provenance(a.regen)
        (a.out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
        md.append("## Provenance\n")
        md.append(f"- engine: {json.dumps(prov.get('engine'))}")
        md += [f"- PROBLEM: {p}" for p in problems] or ["- every receipt checks out"]
        md.append("\n## Segmentation masks (what the figure scores)\n")
        seg_lines, _ = direct(a.regen, a.frames, a.out)
        md += seg_lines
        md.append("\n## Tracking\n")
        md += tracking(a.regen)
    if a.part in ("all", "figure"):
        md.append("\n## Figure (v9 pipeline re-run on the regenerated arms)\n")
        build, err = rescore(a.regen, a.out)
        if build is None:
            md.append(f"- not run: {err}")
        else:
            if err:
                md.append(f"- **the rebuild stopped**: {err}; the diff below covers what it wrote")
            md += figure_diff(build, a.out)
    (a.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
