"""Lay the delivered Beaker arms out as the four arm folders the S11 comparison and the v9 figure build read.

    python -I s11_view.py <new view folder> --dn <fig6_ft_dn local copy> --raw <fig6_ft_raw local copy>
                          --hoct <fig6_hoct local copy>

../../../regen_main/s11/compare.py (--regen <view>) and the v9 figure pipeline it re-runs read
<view>/{fig6_ft_dn,fig6_ft_raw,hoct_ft_dn,hoct_ft_raw}, as the local regeneration (republish_v5/s11) left them. The
view is made of symlinks into the delivered copies, which are never written; only these small files are new:

- fig6_ft_<arm>/started_preprocess_segment.txt, resources.json, run_track.log and DONE_track. A Beaker arm ran
  `bfs batch --stages preprocess,segment` then `--stages track` in one job, with no monrun.py: run_track.log is the
  job's own log (<stage>/beaker.log, named by the copy's RUN_INFO.json), which must say "Batch Complete" twice, and
  resources.json records the job's success (returncode 0) with no timing. Panel g keeps the published idle-GPU timings
  (compare.py points TIMING_RUN there).
- fig6_ft_dn/models/SHA256SUMS: a link to the published arm's (the job uploaded those same weights; checked here).
- hoct_ft_<arm>/stage/{images,masks}/t000..t599: links to the view's own arm images and masks, as run_arm.sh made
  them (the v9 check resolves each to the arm's file), and DONE_hoct, resources.json from the HOCT receipt.
- code_base_tracking.txt: the release commit the jobs' image was built from (RUN_INFO.json).
VIEW.tsv lists every link and every new file. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCENE = "fused.ome_S0"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_settings  # noqa: E402

# the published arms (D:\\BFS2_Projects\\...\\sweeps\\finetune\\regen), where the VAST archive files them
PUB = repro_settings.to_vast("D:\\BFS2_Projects\\Project_Liberali_Organoid\\sweeps\\finetune\\regen")
PRE = {"raw": "FixedOffsetCorrected_Crop", "dn": "FixedOffsetCorrected_Denoised_Crop"}
WEIGHTS_SHA = "776da4af1d57038599f077222604cdbf2c54ccc3b94d1906fa134bff3bc3bc6f"  # liberali_cpsam_v5_epoch_0070
SYNTH = {"started_preprocess_segment.txt", "resources.json", "run_track.log", "DONE_track", "models"}
HOCT_SYNTH = {"stage", "resources.json", "DONE_hoct"}


def run_info(copy: Path) -> dict:
    p = copy / "RUN_INFO.json"
    if not p.exists():
        raise SystemExit(f"{copy} has no RUN_INFO.json: not a delivered Beaker run folder")
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("view", type=Path)
    ap.add_argument("--dn", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--hoct", type=Path, required=True)
    a = ap.parse_args()
    view = a.view
    if view.exists() and any(view.iterdir()):
        raise SystemExit(f"{view} already holds files")
    view.mkdir(parents=True, exist_ok=True)
    rows = []
    root = view.resolve()

    def inside(dst: Path) -> None:  # never write through a link into a delivered copy (checked before mkdir)
        where = dst.parent.resolve()
        if where != root and root not in where.parents:
            raise SystemExit(f"{dst} would be written outside the view ({where})")
        dst.parent.mkdir(parents=True, exist_ok=True)

    def link(dst: Path, target: Path) -> None:
        inside(dst)
        dst.symlink_to(target)
        rows.append(("link", str(dst.relative_to(view)), str(target)))

    def write(dst: Path, text: str) -> None:
        inside(dst)
        dst.write_text(text, encoding="utf-8")
        rows.append(("file", str(dst.relative_to(view)), text.splitlines()[0][:200] if text else ""))

    commits = set()
    for arm, copy in (("dn", a.dn), ("raw", a.raw)):
        info = run_info(copy)
        commits.add(info.get("release_commit") or "")
        d = view / f"fig6_ft_{arm}"
        for e in sorted(copy.iterdir()):
            if e.name not in SYNTH:
                link(d / e.name, e.resolve())
        log = Path(info["stage_dir"]) / "beaker.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        done = text.count("Batch Complete")
        if done < 2:
            raise SystemExit(f"{log}: {done} 'Batch Complete' lines, expected 2 (preprocess,segment and track)")
        job = info.get("job") or {}
        src = (
            f"Beaker workload {job.get('workload_url', '?')} (job {job.get('job_url', '?')}), image {info.get('image')}"
        )
        write(d / "run_track.log", f"# the Beaker job's log ({log}); {src}\n" + text)
        write(
            d / "started_preprocess_segment.txt",
            f"preprocess,segment: bfs batch in {src}\nlog: {log}\nexit=0\n",
        )
        write(
            d / "resources.json",
            json.dumps({"returncode": 0, "killed": False, "source": src, "note": "no monrun.py on Beaker"}) + "\n",
        )
        write(d / "DONE_track", json.dumps({"source": src, "delivered_copy": str(copy)}) + "\n")
        if arm == "dn":
            sums = PUB / "fig6_ft_dn/models/SHA256SUMS"
            if WEIGHTS_SHA not in sums.read_text():
                raise SystemExit(f"{sums} does not list the weights {WEIGHTS_SHA}")
            link(d / "models/SHA256SUMS", sums)
        for t in (1, 600):
            for p in (
                d / f"preprocessed/{PRE[arm]}/{SCENE}/{SCENE}_C0_T{t:04d}.tif",
                d / f"segmented/{PRE[arm]}_3d_flows/{SCENE}/{SCENE}_C0_T{t:04d}_cp_masks.tif",
            ):
                if not p.exists():
                    raise SystemExit(f"{p} missing in the delivered arm")
    hinfo = run_info(a.hoct)
    commits.add(hinfo.get("release_commit") or "")
    for arm in ("raw", "dn"):
        src_dir = a.hoct / f"hoct_ft_{arm}"
        d = view / f"hoct_ft_{arm}"
        for e in sorted(src_dir.iterdir()):
            if e.name not in HOCT_SYNTH:
                link(d / e.name, e.resolve())
        rec = json.loads((src_dir / "receipt.json").read_text())
        if rec.get("returncode") != 0 or rec.get("res_masks") != 600:
            raise SystemExit(f"{src_dir}/receipt.json: {rec}")
        bfs = view / f"fig6_ft_{arm}"
        for t in range(1, 601):
            i = f"t{t - 1:03d}.tif"
            link(d / "stage/images" / i, bfs / f"preprocessed/{PRE[arm]}/{SCENE}/{SCENE}_C0_T{t:04d}.tif")
            link(d / "stage/masks" / i, bfs / f"segmented/{PRE[arm]}_3d_flows/{SCENE}/{SCENE}_C0_T{t:04d}_cp_masks.tif")
        write(d / "resources.json", json.dumps({"returncode": 0, "killed": False, "receipt": rec}) + "\n")
        write(d / "DONE_hoct", json.dumps({"delivered_copy": str(a.hoct)}) + "\n")
    commits.discard("")
    write(view / "code_base_tracking.txt", "\n".join(sorted(commits)) + "\n")
    with open(view / "VIEW.tsv", "w", encoding="utf-8") as f:
        f.write("kind\tpath\ttarget_or_first_line\n" + "".join("\t".join(r) + "\n" for r in rows))
    digest = hashlib.sha256((view / "VIEW.tsv").read_bytes()).hexdigest()
    print(
        f"view {view}: {sum(r[0] == 'link' for r in rows)} links, {sum(r[0] == 'file' for r in rows)} files; "
        f"release commits {sorted(commits)}; VIEW.tsv sha256 {digest}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
