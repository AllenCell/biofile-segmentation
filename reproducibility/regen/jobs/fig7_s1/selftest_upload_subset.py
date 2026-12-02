"""Check beaker_run.py --upload-subset without uploading anything.

    $BFS_REPRO_ENV_BASE/bin/python reproducibility/regen/jobs/fig7_s1/selftest_upload_subset.py <new scratch dir>

1. subset_list() reads a list and refuses '..', absolute paths, glob characters, empty parts, backslashes, an empty
   list and a file named twice.
2. The real `aws s3 sync --exclude '*' --include <file> ...` that `run` uses, with --dryrun (it lists the destination,
   a prefix that does not exist, and uploads nothing), selects exactly the listed files of a test folder: not C3,
   not a sibling folder whose name starts the same, not a top-level file.
3. The same against the real Figure 7 Raw_Crop folder and stage_files_263scenes.txt: exactly the 526 listed files.
Run from the root of the BFS checkout, with the `aihub-storage` aws profile.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "reproducibility" / "common"))
import beaker_run  # noqa: E402

DST = beaker_run.S3_ROOT + "/zz_selftest_upload_subset_dryrun_never_created/inputs"


def check(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        raise SystemExit(1)


def would_upload(src: Path, rels: list[str], name: str) -> set[str]:
    filters = ["--exclude", "*"] + [x for r in rels for x in ("--include", r)]
    r = subprocess.run(
        beaker_run.AWS + ["s3", "sync", str(src), f"{DST}/{name}", "--dryrun"] + filters,
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        line.split(" to ", 1)[1].split(f"/inputs/{name}/", 1)[1]
        for line in r.stdout.splitlines()
        if line.startswith("(dryrun) upload:")
    }


def main() -> int:
    t = Path(sys.argv[1])
    t.mkdir(parents=True)
    for bad in ["../x", "/abs", "a/*.tif", "a/b?.tif", "a/[b].tif", "a//b", "./a", "a\\b"]:
        (t / "bad.txt").write_text(bad + "\n")
        try:
            beaker_run.subset_list(t / "bad.txt")
            ok = False
        except SystemExit:
            ok = True
        check(ok, f"subset_list refuses {bad!r}")
    for text, what in [("# only a comment\n\n", "an empty list"), ("a/b\na/b\n", "a file named twice")]:
        (t / "bad.txt").write_text(text)
        try:
            beaker_run.subset_list(t / "bad.txt")
            ok = False
        except SystemExit:
            ok = True
        check(ok, f"subset_list refuses {what}")

    src = t / "src"
    files = ["sA/sA_C0_T0001.tif", "sA/sA_C1_T0001.tif", "sA/sA_C3_T0001.tif", "sB/sB_C0_T0001.tif"]
    files += ["sA_x/sA_C0_T0001.tif", "top.txt"]
    for f in files:
        (src / f).parent.mkdir(parents=True, exist_ok=True)
        (src / f).write_text("x\n")
    (t / "list.txt").write_text("# test\nsA/sA_C0_T0001.tif\nsA/sA_C1_T0001.tif\n\nsB/sB_C0_T0001.tif\n")
    rels = beaker_run.subset_list(t / "list.txt")
    check(rels == ["sA/sA_C0_T0001.tif", "sA/sA_C1_T0001.tif", "sB/sB_C0_T0001.tif"], "subset_list reads the list")
    got = would_upload(src, rels, "src")
    check(got == set(rels), f"aws s3 sync --dryrun selects exactly the 3 listed files of 6 ({sorted(got)})")

    listing = ROOT / "reproducibility/regen/jobs/fig7_s1/stage_files_263scenes.txt"
    # the archive copy of F:\Labelfree_8816_3D_BoundingBox\preprocessed\Raw_Crop (526 files: C0 + C1 of 263 scenes)
    raw = beaker_run.repro_settings.vast(
        "Fig7_mitotic_phase_classifier/inputs/Labelfree_8816_3D_BoundingBox/preprocessed/Raw_Crop"
    )
    rels = beaker_run.subset_list(listing)
    n_all = sum(1 for p in raw.rglob("*") if p.is_file())
    got = would_upload(raw, rels, "Raw_Crop")
    check(len(rels) == 526 and got == set(rels), f"Raw_Crop: exactly the 526 listed files of its {n_all}")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
