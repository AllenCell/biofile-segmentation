"""The CPU steps of the Figure 2-4 republish, on the workstation, after a chain's last Beaker route is delivered.

    python -I reproducibility/regen/jobs/fig2_4/post.py <fig2|fig3|fig4|final> --local <delivered local copy>
        --out <delivered folder> [--state <regen state dir>] [--work <dir>] [--from fig2=<dir> ...]
        [--figrep2 <checkout>] [--figrep3 <checkout>] [--followup <delivered local copy> ...] [--no-deliver]
        [--redo <step> ...] [--workers N]

regen.py runs it as a route's `post` (routes/fig2_4.yaml), with {local} and {out} of that route. Every step is the run
of record's own CPU step (vendored in v5/), run against the Beaker masks:

  fig2   assembly of Figure 2 / S2: fig2/assemble.sh (prepare, the figures repo's scorer, stage, change report)
  fig3   assembly of Figure 3 / 3E-F / S4: fig3/assemble.sh; then the S3 and S5 CPU chain on the S3/S5 GPU metrics
         of both chains (shape table, membrane-shell CNR, the H2B edge ceiling on the CPU as published, the
         exclusion remap candidates, reduce.py 2, remap_s5_exclusions.py, reduce.py 3, legend numbers), and the
         membrane perimeter review rescore (figures repo rescore_perimeter_human_masks.py, rounds 1 and 2)
  fig4   assembly of Figure 4 / 4G-H / S6: fig4/assemble.sh (assemble.py over the 404 Figure 4 masks and the 396
         reused Figure 2/3 masks, stage.py, build_figures.sh)
  final  Tables S1 and S2 and the graphical abstract, rebuilt by the figures repo (bfs-figures build-supp-tables,
         graphical-abstract) in an isolated copy of FIGREPO_COMMIT whose data/ holds the staged data

How. A shadow of the run of record's folder, <work>/republish_v5/, holds the vendored scripts and tables with every
/mnt/d/BFS_repro_main_20261027/republish_v5 replaced by the shadow's path (and every other name RELOCATE lists:
see below), and links to the delivered case folders and GPU metric folders (read only; nothing is ever written
through a link: every output path is a real folder of the shadow). The figures-repo steps run in `git archive`
copies of FIGREPO, never in the checkout.
Each step writes <work>/steps/<step>.done and is skipped next time (--redo <step> runs it again), so a later post
reuses an earlier one's assembly. Then compare.csv / compare.md set every output beside the run of record
(its republish_v5 in the VAST archive, and the figures repo at FIGREPO_COMMIT): byte-identical, or for tables the
row counts and the largest numeric difference. Unless --no-deliver, the outputs (no links, no masks) are delivered
to VAST as <delivered folder name>__assembly with repro_out.py, sha256-checked; the delivered run folder itself is not touched.

With --local $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/
BFS_repro_main_20261027 and --no-deliver it runs on the run of record itself (a stand-in for a delivery, for
testing the plumbing).

RELOCATE. The figures repository: every figures step runs the clean figures repository at FIGREPO_COMMIT
($FIGREPO, a clone of FIGREPO_URL checked out there, with its uv environment; ../../../common/repro_settings.env).
The run of record ran bfs-paper-figures 958e372 (PR #8 head), 4955410 (PR #17 merge, published), 46fbc96^ (the
S3/S5 code) and fd8cf8d (the perimeter rescore), which the clean repository's single history does not hold; the
shadow names FIGREPO_COMMIT for each, so outputs are compared with that commit's data (the Figure 4 steps keep the
run of record's own copy of 958e372, archived with it). Workstation folders the vendored CPU steps name literally
(the published study, the reference options, the S3/S5 code and manifests) are named by their archive copies, and
the bfs2 environment by BFS_REPRO_ENV_BFS2. Paths that recorded tables hold (study.json layers, project.json) are
read as the figures repo's own local() spells them.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE))  # hash_columns_as_text (run with -I, so the script's folder is not on the path)
import repro_out  # noqa: E402
import repro_settings  # noqa: E402

# The run of record's folder and the figures checkout as the vendored scripts name them (names only: the run of
# record is read from the archive, the figures code from FIGREPO at FIGREPO_COMMIT; RELOCATE in the docstring)
R5_STR = "/mnt/d/BFS_repro_main_20261027/republish_v5"
R5 = Path(R5_STR)
FIGREVIEW_STR = "/home/derekt/bfs_wt/figures-review"
# the bfs-paper-figures commits the vendored scripts check or name (958e372: PR #8 head), longest spelling first
OLD_FIGREPO_COMMITS = ("958e372ae92762d2ba15a16d0a063737fad42f5e", "958e372ae927", "958e372ae9", "958e372ae")
# workstation folders the vendored CPU steps name literally; the shadow names their archive copies
INPUT_FOLDERS = (
    "/mnt/f/BFS_final_figures_20260921",
    "/mnt/f/BFS_figure2_reference_options_20260923",
    "/mnt/f/BFS_figure3_reference_options_20260923",
    "/mnt/f/BFS_figure4_ablation_20260923",
    "/mnt/f/seg_boundary_alignment_score",
    "/mnt/d/BFS_repro_main_20261027/fig3/main_trt11",
)
# input folders the archive keeps split across figure groups, named by the archive folder that holds the one subfolder
# the vendored steps read below them: of seg_boundary_alignment_score they read only optimized/ (manifests and the
# metric code; assemble_fig2.py's S3_ROOT and the shift ceiling's ROOT name the parent, and post.py points the shift
# ceiling's own ROOT at the shadow), while apoptotic_debris and f3_reference_debris are filed with the annotations
# The hand-reviewed S3/S5 exclusions as reviewed, on the September masks (= figures 46fbc96^
# data/boundary_alignment_2026-10-15/excluded_objects.csv): the input of the exclusion remap.
EXCLUSIONS_SEPT = (
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/seg_boundary_alignment_score/apoptotic_debris/"
    "hand_reviewed_exclusions.csv",
    "de7f8efd43bfa3a88e3c5bdc56bd769dfd9e84e51da8705e4203c7e057001678",
)
READ_BELOW = {"/mnt/f/seg_boundary_alignment_score": "optimized"}
# the Python the vendored fig4/assemble.sh and cpu_steps.sh name: the bfs2 environment (BFS_REPRO_ENV_BFS2)
OLD_BFS2_PY = "/home/derekt/miniforge3/envs/bfs2/bin/python"
LAST = {"fig2": "fig2_rep_dino", "fig3": "fig3_rep_s5", "fig4": "fig4_rep_F3_sam_atten"}
CASES = {"fig2": re.compile(r"^F2-[HL]-S\d\d_"), "fig3": re.compile(r"^F3-[HL]-S\d\d__"), "fig4": re.compile(r"^fig4_")}
GPU_DIRS = (
    "matched_benchmark_results",
    "matched_benchmark_results_raw_image",
    "matched_benchmark_results_preharmonization",
    "matched_benchmark_results_shifts",
)
SHIFT_STACKS = (("h2b_a", "F2-H-S24 F2-H-S17 F2-H-S00 F2-H-S05"), ("h2b_b", "F2-L-S21 F2-L-S14 F2-L-S11 F2-L-S05"))


def say(*a) -> None:
    print(f"[post {time.strftime('%H:%M:%S')}]", *a, flush=True)


def sh(cmd, log: Path, cwd=None, env=None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    say("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), f"> {log}")
    with open(log, "a") as f:
        rc = subprocess.run(
            cmd,
            cwd=cwd,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", **(env or {})),
            stdout=f,
            stderr=subprocess.STDOUT,
            shell=isinstance(cmd, str),
            executable="/bin/bash" if isinstance(cmd, str) else None,
        ).returncode
    if rc:
        raise SystemExit(f"step failed (exit {rc}); see {log}")


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- the shadow


def deliveries(a) -> dict[str, Path]:
    """fig -> the folder that holds republish_v5/<fig> (the chain's last route's local copy)."""
    out = {}
    for item in a.from_:
        k, v = item.split("=", 1)
        out[k] = Path(v)
    state = {}
    if a.state and (Path(a.state) / "regen_state.json").exists():
        state = json.loads((Path(a.state) / "regen_state.json").read_text())["routes"]
    for fig, route in LAST.items():
        if fig in out:
            continue
        rs = state.get(route, {})
        if rs.get("status") == "collected" and rs.get("local_copy"):
            out[fig] = Path(rs["local_copy"])
    if a.post in LAST:
        out[a.post] = Path(a.local)
    for fig, root in out.items():
        if not (root / "republish_v5" / fig).is_dir():
            raise SystemExit(f"{fig}: {root}/republish_v5/{fig} is not a folder")
    return out


def figrepo() -> Path:
    return repro_settings.figrepo()


def figpy() -> str:
    """The figures env the S3/S5 steps and build_figures.sh use (FIGREPO's uv environment)."""
    return str(figrepo() / ".venv/bin/python")


@functools.cache
def figrepo_commit() -> str:
    """FIGREPO_COMMIT as a full sha, which FIGREPO must be checked out at (the vendored assemble.sh compare HEAD)."""
    sha = subprocess.run(
        ["git", "-C", str(figrepo()), "rev-parse", repro_settings.figrepo_commit() + "^{commit}"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    head = subprocess.run(["git", "-C", str(figrepo()), "rev-parse", "HEAD"], capture_output=True, text=True)
    if not sha or head.stdout.strip() != sha:
        raise SystemExit(f"FIGREPO {figrepo()} must be a clone checked out at FIGREPO_COMMIT ({sha or 'not found'})")
    return sha


@functools.cache
def relocations(work: Path, sandbox: Path | None) -> list[tuple[str, str]]:
    """(name in a vendored file, what the shadow copy names instead), longest first (RELOCATE in the docstring)."""
    out = [(R5_STR, str(work / "republish_v5"))]
    out += [
        (
            f,
            str(
                repro_settings.to_vast(f"{f}/{READ_BELOW[f]}").parent if f in READ_BELOW else repro_settings.to_vast(f)
            ),
        )
        for f in INPUT_FOLDERS
    ]
    ref = "/mnt/f/BFS_figure{figure}_reference_options_20260923"  # fig4/bin/assemble.py builds it with an f-string
    out.append((ref, str(repro_settings.to_vast(ref.format(figure=2))).replace("figure2", "figure{figure}")))
    out += [(c, figrepo_commit()) for c in OLD_FIGREPO_COMMITS]
    out.append((OLD_BFS2_PY, repro_settings.env_python("BFS2")))
    out.append((FIGREVIEW_STR, str(sandbox) if sandbox is not None else str(figrepo())))
    return sorted(out, key=lambda r: -len(r[0]))


def relocated(text: str, work: Path, sandbox: Path | None) -> str:
    for old, new in relocations(work, sandbox):
        text = text.replace(old, new)
    return text


# fig4/bin/stage.py asserts that the receipts carry the stale "tensorrt" meta-package version of the run of record's
# env (11.1.0.106) and then records the loaded library, 11.4.0.106. The Beaker release image has no stale package, so
# its receipts already report 11.4.0.106 and the assertion stopped the Figure 4 assembly (2026-11-13). The shadow copy
# accepts either value and keeps the note true for each; any other version still fails. The vendored file is unchanged.
STAGE_TRT_OLD = """    assert versions.get("tensorrt") == "11.1.0.106", versions.get("tensorrt")
    versions["tensorrt"] = "11.4.0.106"
    versions["tensorrt_note"] = (
        "loaded library tensorrt-cu13 11.4.0.106 (tensorrt.__version__); the run receipts report the stale "
        "'tensorrt' meta-package distribution, 11.1.0.106"
    )
"""
STAGE_TRT_NEW = """    assert versions.get("tensorrt") in ("11.1.0.106", "11.4.0.106"), versions.get("tensorrt")
    if versions.get("tensorrt") == "11.1.0.106":
        versions["tensorrt"] = "11.4.0.106"
        versions["tensorrt_note"] = (
            "loaded library tensorrt-cu13 11.4.0.106 (tensorrt.__version__); the run receipts report the stale "
            "'tensorrt' meta-package distribution, 11.1.0.106"
        )
    else:
        versions["tensorrt_note"] = (
            "loaded library tensorrt-cu13 11.4.0.106; the Beaker release image's receipts report it directly"
        )
"""


ASSEMBLE_PATH_LINE = (
    'sys.path.insert(0, str(FIGREPO / "scripts"))  # module level, so pool workers can import the repo scripts too'
)
HASH_GUARD = f"sys.path.insert(0, {str(HERE)!r}); import hash_columns_as_text"

# fig2/scripts/assemble_fig2.py's change report compares each staged table with the figures repository's published
# copy. The run of record compared with the private checkout at 958e372, which also held model_summary.csv (the
# guide's A/B summary; no figure draws it). AllenCell/bfs2-paper-figures does not carry that table, so the shadow copy
# records a table FIGREPO_COMMIT lacks as not compared instead of stopping (2026-12-01). Every other table is compared.
FIG2_COMPARE_OLD = """def compare_table(rows, name, keys, values, panel, pub_dir, new_dir, displayed=None):
    p = pd.read_csv(pub_dir / name)
"""
FIG2_COMPARE_NEW = """def compare_table(rows, name, keys, values, panel, pub_dir, new_dir, displayed=None):
    if not (pub_dir / name).exists():
        rows.append(dict(figure="2", panel=panel, table=name, key="", quantity="(table)", published=None,
                         republished=None, delta="", changed="not compared: not in the figures repository",
                         displayed_published_republished=""))
        return
    p = pd.read_csv(pub_dir / name)
"""


# fig3/tools/assemble.py calls the figures repository's scorer as it was at 958e372, score_scene(root, destination,
# record), which read the scene's eight cases from the receipts itself. At FIGREPO_COMMIT the receipts are read by
# receipt_cases(root, record) and passed in: score_scene(destination, record, cases). The shadow copy calls that form;
# the scoring is the same (2026-12-01).
FIG3_SCORE_OLD = """    from score_figure3_reference_options import score_scene

    return score_scene(root, scored, record)
"""
FIG3_SCORE_NEW = """    import inspect

    import score_figure3_reference_options as s

    if list(inspect.signature(s.score_scene).parameters)[:1] == ["root"]:  # the 958e372 form
        return s.score_scene(root, scored, record)
    return s.score_scene(scored, record, s.receipt_cases(root, record))
"""

# fig3/tools/assemble.py also reads files of the 958e372 checkout that AllenCell/bfs2-paper-figures does not carry:
# data/figure3_matched_review/README.md (copied beside the staged sections) and three of the six tables its change
# report compares (figure_3_cell_by_nuclei_expand_cnr_depth_facets.csv, model_summary.csv, ap_per_stack.csv; no
# figure page draws them). The shadow copy copies the README only when it is there and records a table FIGREPO_COMMIT
# lacks as not compared; every table it carries is compared as before. Its docs/current-manuscript-evidence.json (the
# legend's AP50 and reference counts, which the report also derives from the published tables) is likewise
# recorded as not compared when absent (2026-12-01).
FIG3_README_OLD = """    shutil.copy2(figrepo / "data" / REVIEW / "README.md", directory / "README.md")
"""
FIG3_README_NEW = """    if (figrepo / "data" / REVIEW / "README.md").exists():
        shutil.copy2(figrepo / "data" / REVIEW / "README.md", directory / "README.md")
"""
FIG3_EVIDENCE_OLD = """    ev = json.loads((figrepo / "docs/current-manuscript-evidence.json").read_text())
"""
FIG3_EVIDENCE_NEW = """    evp = figrepo / "docs/current-manuscript-evidence.json"  # the 958e372 checkout's; the legend numbers above stand
    if evp.exists():
        ev = json.loads(evp.read_text())
    else:
        ev = {"ap50": {"3": []}, "reference_counts": {"3": {}}}
        out.append(dict(table="docs/current-manuscript-evidence.json", key="", column="(file)", published=None,
                        republished=None, delta="", status="not compared: not in the figures repository"))
"""
FIG3_REPORT_OLD = """        out += table_rows(name, read_rows(pub_dir / TABLES / name), read_rows(stage / TABLES / name), keys, values)
"""
FIG3_REPORT_NEW = """        if not (pub_dir / TABLES / name).exists():
            out.append(dict(table=name, key="", column="(table)", published=None, republished=None, delta="",
                            status="not compared: not in the figures repository"))
            continue
        out += table_rows(name, read_rows(pub_dir / TABLES / name), read_rows(stage / TABLES / name), keys, values)
"""


def adapted(rel: str, text: str) -> str:
    """Regen-only adaptations of a vendored script, applied in the shadow copy (the vendored file is untouched)."""
    if rel == "fig2/scripts/assemble_fig2.py":
        if text.count(FIG2_COMPARE_OLD) != 1:
            raise SystemExit("fig2/scripts/assemble_fig2.py: compare_table changed; update post.py FIG2_COMPARE_OLD")
        text = text.replace(FIG2_COMPARE_OLD, FIG2_COMPARE_NEW)
    if rel == "fig4/bin/stage.py":
        if text.count(STAGE_TRT_OLD) != 1:
            raise SystemExit("fig4/bin/stage.py: the TensorRT version block changed; update post.py STAGE_TRT_OLD")
        text = text.replace(STAGE_TRT_OLD, STAGE_TRT_NEW)
    if rel == "fig3/tools/assemble.py":
        if text.count(FIG3_SCORE_OLD) != 1:
            raise SystemExit("fig3/tools/assemble.py: score_one changed; update post.py FIG3_SCORE_OLD")
        text = text.replace(FIG3_SCORE_OLD, FIG3_SCORE_NEW)
        for old, new in (
            (FIG3_README_OLD, FIG3_README_NEW),
            (FIG3_REPORT_OLD, FIG3_REPORT_NEW),
            (FIG3_EVIDENCE_OLD, FIG3_EVIDENCE_NEW),
        ):
            if text.count(old) != 1:
                raise SystemExit(f"fig3/tools/assemble.py changed; update post.py ({old.strip()[:40]}...)")
            text = text.replace(old, new)
    if (
        rel == "fig3/tools/assemble.py"
    ):  # checksum columns as text: pandas 2.3.3 segfaults on one (hash_columns_as_text.py)
        if text.count(ASSEMBLE_PATH_LINE) != 1:
            raise SystemExit("fig3/tools/assemble.py: the sys.path line changed; update post.py ASSEMBLE_PATH_LINE")
        text = text.replace(ASSEMBLE_PATH_LINE, f"{ASSEMBLE_PATH_LINE}\n{HASH_GUARD}  # noqa: E402,F401")
    return text


def vendored() -> list[str]:
    rels = []
    for line in (HERE / "v5/SHA256SUMS").read_text().splitlines():
        if line and not line.startswith("#"):
            rels.append(line.split("  ")[1])
    return rels


def as_float(s):
    """A column as floats, NaN where a value does not parse. pd.to_numeric(errors="coerce") segfaulted inside pandas
    2.3.3's C parser on a Figure 4 table (2026-11-13, reproduced with -X faulthandler at this comparison), so object
    columns are converted value by value in Python; numeric columns are cast directly."""
    import pandas as pd

    if s.dtype.kind in "biuf":
        return s.astype(float)

    def one(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    return pd.Series([one(v) for v in s.tolist()], index=s.index, dtype=float)


def link_to(link: Path, target: Path) -> None:
    """Point the shadow's symlink at this post's delivery copy. A link left by an earlier post to a local copy that has
    since been removed (repro_out.py remove-local) dangled, and every case read as missing (2026-11-13), so a link to
    any other target is replaced. Only the symlink is replaced; nothing is ever written through it."""
    if link.is_symlink():
        if Path(os.readlink(link)) == target:
            return
        link.unlink()
    link.symlink_to(target, target_is_directory=True)


def has_results(d: Path) -> bool:
    """A stack's GPU-metric folder holds results, not just the .claim its item writes before it runs."""
    return any(p.name != ".claim" for p in d.iterdir())


def overlay_followups(r5: Path, followups: list[Path]) -> None:
    """A follow-up route reruns items that failed inside a collected chain (routes/followups.yaml). Its stack folder
    replaces the chain's only where the chain's holds nothing but the .claim (the item failed), so a follow-up can
    never displace a result the chain did produce; everything else in the follow-up's delivery is ignored."""
    for root in followups:
        n = 0
        for d in GPU_DIRS:
            src = root / "republish_v5/s3s5" / d
            if not src.is_dir():
                continue
            for e in sorted(src.iterdir()):
                link = r5 / "s3s5" / d / e.name
                if not e.is_dir() or not has_results(e) or not link.is_symlink():
                    continue
                if has_results(link):
                    continue  # the chain's own results stand
                link_to(link, e.resolve())
                say(f"follow-up: s3s5/{d}/{e.name} from {root.name}")
                n += 1
        if not n:
            raise SystemExit(f"--followup {root}: it fills no failed stack folder; is it the right delivery?")


def shadow(work: Path, srcs: dict[str, Path], s3s5_sandbox: Path, followups: list[Path]) -> None:
    r5 = work / "republish_v5"
    for rel in vendored():
        parts = Path(rel).parts
        if len(parts) > 2 and parts[0] in CASES and CASES[parts[0]].match(parts[1]):
            continue  # a case folder's own file (fig4_*/case.json): it comes with the delivered case folder
        src = HERE / "v5" / rel
        dst = r5 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # the S3/S5 scripts name the figures checkout they ran from; here that is the isolated copy
        sb = s3s5_sandbox if rel.startswith("s3s5/") else None
        data = src.read_bytes()
        try:
            data = adapted(rel, relocated(data.decode("utf-8"), work, sb)).encode("utf-8")
        except UnicodeDecodeError:
            pass
        if not dst.exists() or dst.read_bytes() != data:
            dst.write_bytes(data)
            shutil.copymode(src, dst)
    for fig, root in srcs.items():
        if fig not in CASES:
            continue
        for e in sorted((root / "republish_v5" / fig).iterdir()):
            if CASES[fig].match(e.name) and e.is_dir():
                link_to(r5 / fig / e.name, e.resolve())
    # the S3 metrics come with Figure 2's chain, the S5 metrics with Figure 3's; the H2B edge ceiling is a CPU step
    for fig, prefix in (("fig2", "F2-"), ("fig3", "F3-")):
        if fig not in srcs:
            continue
        for d in GPU_DIRS:
            src = srcs[fig] / "republish_v5/s3s5" / d
            if not src.is_dir() or (d == "matched_benchmark_results_shifts" and fig == "fig2"):
                continue
            for e in sorted(src.iterdir()):
                if e.is_dir() and e.name.startswith(prefix):
                    link = r5 / "s3s5" / d / e.name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link_to(link, e.resolve())
    overlay_followups(r5, followups)
    if "fig3" in srcs and (srcs["fig3"] / "republish_v5/fig3/engines.json").exists():
        shutil.copy2(srcs["fig3"] / "republish_v5/fig3/engines.json", r5 / "fig3/engines.json")
    pub = r5 / "fig4/bin/figrepo_958e372"
    if not pub.exists():  # the run of record's copy of figures 958e372, archived with it (assemble.py, stage.py: PUB)
        pub.symlink_to(repro_settings.to_vast(f"{R5_STR}/fig4/bin/figrepo_958e372"), target_is_directory=True)


def archive(repo: Path, commit: str, dst: Path, paths: list[str] | None = None) -> Path:
    """An isolated copy of a figures commit (git archive): the steps write into it, never into a checkout."""
    if dst.exists():
        return dst
    tmp = dst.with_name(dst.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)  # only ever this script's own partial copy
    tmp.mkdir(parents=True)
    p1 = subprocess.Popen(["git", "-C", str(repo), "archive", commit, *(paths or [])], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(tmp)], stdin=p1.stdout, check=True)
    if p1.wait():
        raise SystemExit(f"git archive {commit} failed")
    tmp.rename(dst)
    return dst


# ---------------------------------------------------------------------------------------------------- the steps


class Steps:
    def __init__(self, a, work: Path):
        self.a, self.work, self.r5 = a, work, work / "republish_v5"
        self.logs = work / "logs"
        self.ran: list[str] = []

    def done(self, name: str) -> bool:
        return (self.work / "steps" / f"{name}.done").exists() and name not in self.a.redo

    def mark(self, name: str) -> None:
        (self.work / "steps").mkdir(parents=True, exist_ok=True)
        (self.work / "steps" / f"{name}.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
        self.ran.append(name)

    def fresh(self, *paths: Path) -> None:
        """A redone step's own outputs inside the shadow are moved aside (never deleted)."""
        for p in paths:
            if p.exists() and not p.is_symlink():
                p.rename(p.with_name(p.name + time.strftime("_before_%Y%m%dT%H%M%S")))

    def fig2(self) -> None:
        if self.done("fig2_assembly"):
            return
        f = self.r5 / "fig2"
        self.fresh(f / "assembly", f / "stage", f / "change_report.csv")
        sh(
            ["bash", str(f / "assemble.sh")],
            self.logs / "fig2_assembly.log",
            env={"FIGREPO": self.a.figrep2, "WORKERS": str(self.a.workers)},
        )
        self.mark("fig2_assembly")

    def fig3(self) -> None:
        if self.done("fig3_assembly"):
            return
        f = self.r5 / "fig3"
        self.fresh(
            f / "assembly",
            f / "stage",
            f / "change_report.csv",
            f / "change_summary.md",
            f / "republish_vs_main_trt11.csv",
        )
        sh(
            ["bash", str(f / "assemble.sh"), "--workers", str(self.a.workers)],
            self.logs / "fig3_assembly.log",
            env={"FIGREPO": self.a.figrep3},
        )
        self.mark("fig3_assembly")

    def fig4(self) -> None:
        if self.done("fig4_assembly"):
            return
        f = self.r5 / "fig4"
        self.fresh(f / "assembly", f / "stage")
        sh(["bash", str(f / "assemble.sh")], self.logs / "fig4_assembly.log", env={"WORKERS": str(self.a.workers)})
        self.mark("fig4_assembly")

    def sandbox_data(self, sb: Path, which: tuple[str, ...]) -> None:
        """Put the staged data of this run (not the workstation's) into an isolated figures copy's data/."""
        stage = {
            "fig2": [
                self.r5 / "fig2/stage/figure2_reference_options_2026-09-23",
                self.r5 / "fig2/stage/figure2_matched",
            ],
            "fig3": [
                self.r5 / "fig3/stage/figure3_reference_options_2026-09-23",
                self.r5 / "fig3/stage/figure3_matched_review",
            ],
            "fig4": [self.r5 / "fig4/stage/figure4_ablation_2026-09-23", self.r5 / "fig4/stage/figure4_overlays"],
        }
        for fig in which:
            for src in stage[fig]:
                dst = sb / "data" / src.name
                if not src.is_dir():
                    raise SystemExit(f"{src} is missing: run the {fig} post first")
                for p in sorted(src.rglob("*")):
                    if p.is_file():
                        t = dst / p.relative_to(src)
                        t.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, t)

    def s3s5(self) -> None:
        n = self.r5 / "s3s5"
        sb = self.work / "figrepo_s3s5"
        if not self.done("s3s5_sandbox"):
            archive(figrepo(), figrepo_commit(), sb)
            self.sandbox_data(sb, ("fig2", "fig3"))  # prepare_s3s5.py checks the masks against these source_masks.json
            self.mark("s3s5_sandbox")
        env = {"PYTHONPATH": str(sb / "src")}
        py = figpy()
        if not self.done("s3s5_shape"):
            self.fresh(n / "matched_benchmark_tables")
            code = (
                f"from pathlib import Path\nfrom bfs_figures.workflows.production import boundary_alignment_shape as s\n"
                f"s.MANIFEST = Path('{n}/optimized/manifest.json'); s.FULL_TABLES = Path('{n}/matched_benchmark_tables')\n"
                "print(s.main())"
            )
            sh([py, "-c", code], self.logs / "s3s5_shape.log", cwd=sb, env=env)
            self.mark("s3s5_shape")
        if not self.done("s3s5_membrane_cnr"):
            (n / "boundary_alignment_2026-10-15/figure3").mkdir(parents=True, exist_ok=True)
            code = (
                "import importlib.util\nfrom pathlib import Path\n"
                "sp = importlib.util.spec_from_file_location('m', 'scripts/boundary_alignment_membrane_cnr.py'); "
                "m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)\n"
                f"m.MANIFEST = Path('{n}/optimized/manifest.json'); "
                f"m.OUT = Path('{n}/boundary_alignment_2026-10-15/figure3/membrane_shell.csv')\nm.main()"
            )
            sh([py, "-c", code], self.logs / "s3s5_membrane_cnr.log", cwd=sb, env=env)
            self.mark("s3s5_membrane_cnr")
        if not self.done("s3s5_shift_h2b"):
            procs = []
            for tag, stacks in SHIFT_STACKS:  # cpu_steps.sh: two CPU workers, as published
                code = (
                    "import importlib.util, sys\nfrom pathlib import Path\n"
                    "sp = importlib.util.spec_from_file_location('sc', 'scripts/boundary_alignment_shift_ceiling.py'); "
                    "sc = importlib.util.module_from_spec(sp); sp.loader.exec_module(sc)\n"
                    f"N = Path('{n}'); sc.ROOT = N; sc.OUT_ROOT = N / 'matched_benchmark_results_shifts'\n"
                    "for stack in sys.argv[1:]:\n    sc.run(stack, gpu=False)\n    print('done', stack, flush=True)\n"
                )
                log = open(self.logs / f"s3s5_shift_{tag}.log", "a")
                procs.append(
                    subprocess.Popen(
                        [repro_settings.env_python("BFS2"), "-c", code, *stacks.split()],
                        cwd=sb,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", **env),
                    )
                )
            if any(p.wait() for p in procs):
                raise SystemExit(f"the H2B edge ceiling failed; see {self.logs}/s3s5_shift_*.log")
            self.mark("s3s5_shift_h2b")
        if not self.done("s3s5_prepare"):
            # The remap starts from the hand-reviewed exclusions on the September masks (figures 46fbc96^). The figures
            # repository holds them already remapped to the run of record's masks (46fbc96), and remapping those
            # again leaves exclusions on the wrong objects; so the sandbox gets the archived September table. It is
            # put back here, before every prepare, because remap_s5_exclusions.py rewrites it in place.
            excl = sb / "data/boundary_alignment_2026-10-15/excluded_objects.csv"
            shutil.copyfile(repro_settings.vast(EXCLUSIONS_SEPT[0]), excl)
            if digest(excl) != EXCLUSIONS_SEPT[1]:
                raise SystemExit(f"{excl}: not the archived September exclusions ({EXCLUSIONS_SEPT[0]})")
            # step 1 rewrites the manifests to this shadow's masks and checks them against the staged source_masks.json
            sh([py, str(n / "prepare_s3s5.py")], self.logs / "s3s5_prepare.log", cwd=sb, env=env)
            self.mark("s3s5_prepare")
        if not self.done("s3s5_reduce_s3"):
            self.fresh(n / "boundary_alignment_2026-10-15/figure2")
            sh(
                [py, str(n / "reduce.py"), "2", "--out", str(n / "boundary_alignment_2026-10-15")],
                self.logs / "s3s5_reduce_s3.log",
                cwd=sb,
                env=env,
            )
            sh(
                [py, str(n / "legend_numbers.py"), str(n / "boundary_alignment_2026-10-15/figure2")],
                self.logs / "s3_legend_numbers.log",
                cwd=sb,
                env=env,
            )
            self.mark("s3s5_reduce_s3")
        if not self.done("s5_remap_exclusions"):
            # rewrites the sandbox's excluded_objects.csv in place: once only (a second pass would map the swaps back)
            sh([py, str(n / "remap_s5_exclusions.py")], self.logs / "s5_remap_exclusions.log", cwd=sb, env=env)
            self.mark("s5_remap_exclusions")
        if not self.done("s3s5_reduce_s5"):
            out = n / "boundary_alignment_s5"
            self.fresh(out)
            # the reduction reads the membrane-shell CNR from its output folder (written by the membrane CNR step)
            (out / "figure3").mkdir(parents=True)
            shutil.copy2(
                n / "boundary_alignment_2026-10-15/figure3/membrane_shell.csv", out / "figure3/membrane_shell.csv"
            )
            sh([py, str(n / "reduce.py"), "3", "--out", str(out)], self.logs / "s3s5_reduce_s5.log", cwd=sb, env=env)
            self.mark("s3s5_reduce_s5")

    def perimeter(self) -> None:
        if self.done("perimeter_rescore"):
            return
        sb = archive(figrepo(), figrepo_commit(), self.work / "figrepo_perimeter")
        self.sandbox_data(sb, ("fig3",))
        table = self.r5 / "s3s5/boundary_alignment_s5/figure3/reference_objects.csv.gz"
        scores = self.r5 / "fig3/stage/figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
        out = self.work / "s5_perimeter"
        self.fresh(out)
        for rnd in (1, 2):
            sh(
                [
                    figpy(),
                    "scripts/rescore_perimeter_human_masks.py",
                    "--round",
                    str(rnd),
                    "--scores",
                    str(scores),
                    "--table",
                    str(table),
                    "--crops",
                    str(out / f"v5_round{rnd}"),
                    "--out",
                    str(out / f"review_round{rnd}"),
                ],
                self.logs / f"perimeter_round{rnd}.log",
                cwd=sb,
                env={"PYTHONPATH": f"{sb / 'src'}:{sb / 'scripts'}"},
            )
        self.mark("perimeter_rescore")

    def final(self) -> None:
        sb = self.work / "figrepo_final"
        if not self.done("final_sandbox"):
            archive(figrepo(), figrepo_commit(), sb)
            self.sandbox_data(sb, ("fig2", "fig3", "fig4"))
            for sub in ("figure2", "figure3"):
                src = (
                    self.r5
                    / "s3s5"
                    / ("boundary_alignment_2026-10-15/figure2" if sub == "figure2" else "boundary_alignment_s5/figure3")
                )
                for p in sorted(src.glob("*")):
                    if p.is_file():
                        shutil.copy2(p, sb / "data/boundary_alignment_2026-10-15" / sub / p.name)
            self.mark("final_sandbox")
        for wf in ("build-supp-tables", "graphical-abstract"):
            if self.done(f"final_{wf}"):
                continue
            code = f"import sys; {HASH_GUARD}; sys.argv = ['bfs-figures', '{wf}']; from bfs_figures.cli import main; main()"
            sh([figpy(), "-c", code], self.logs / f"final_{wf}.log", cwd=sb, env={"PYTHONPATH": str(sb / "src")})
            self.mark(f"final_{wf}")


# ---------------------------------------------------------------------------------------------------- compare + deliver


def normalized(p: Path, work: Path) -> bytes:
    """A text output with the shadow's paths spelled as the run of record's (a path is not a difference)."""
    data = p.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    for sub in ("figrepo_s3s5", "figrepo_perimeter", "figrepo_final"):
        text = text.replace(str(work / sub), FIGREVIEW_STR)
    for old, new in relocations(work, None):
        if old not in OLD_FIGREPO_COMMITS[1:]:  # the full sha stands for every shorter spelling
            text = text.replace(new, old)
    return text.encode("utf-8")


def compare_file(new: Path, old: Path, work: Path) -> dict:
    row = {
        "output": str(new),
        "record": str(old),
        "status": "",
        "rows_new": "",
        "rows_record": "",
        "max_abs_diff": "",
        "columns_differing": "",
    }
    if not old.exists():
        row["status"] = "no counterpart"
        return row
    if digest(new) == digest(old):
        row["status"] = "identical"
        return row
    if normalized(new, work) == old.read_bytes():
        row["status"] = "identical but for the shadow's path"
        return row
    row["status"] = "differs"
    if new.suffix in (".csv", ".gz", ".tsv"):
        try:
            import hash_columns_as_text  # noqa: F401  (patches pd.read_csv)
            import pandas as pd

            sep = "\t" if new.suffix == ".tsv" else ","
            a, b = pd.read_csv(new, sep=sep, low_memory=False), pd.read_csv(old, sep=sep, low_memory=False)
            row["rows_new"], row["rows_record"] = len(a), len(b)
            if len(a) == len(b):
                diffs, cols = [], []
                for c in sorted(set(a.columns) & set(b.columns)):
                    if a[c].dtype == bool or b[c].dtype == bool:
                        if not a[c].astype(str).equals(b[c].astype(str)):
                            cols.append(c)
                        continue
                    x, y = as_float(a[c]), as_float(b[c])
                    if x.notna().any():
                        d = (x - y).abs().max()
                        if d == d and d > 0:
                            diffs.append(float(d))
                            cols.append(c)
                    elif not a[c].astype(str).str.replace(str(work / "republish_v5"), R5_STR).equals(b[c].astype(str)):
                        cols.append(c)
                row["max_abs_diff"] = max(diffs) if diffs else 0.0
                row["columns_differing"] = ";".join(cols[:12])
        except (ValueError, OSError) as e:  # a table that does not parse is still reported as differing
            row["columns_differing"] = f"not compared: {e}"[:200]
    return row


def record(rel: Path) -> Path:
    """A file of the run of record (republish_v5/<rel>) as the archive holds it; one it does not hold names nothing
    (the output is then reported as having no counterpart)."""
    try:
        return repro_settings.to_vast(f"{R5_STR}/{rel.as_posix()}")
    except SystemExit:
        return Path("/nonexistent")


def compare(work: Path, outputs: list[Path]) -> list[dict]:
    rows = []
    for top in outputs:
        files = [top] if top.is_file() else sorted(p for p in top.rglob("*") if p.is_file() and not p.is_symlink())
        for p in files:
            rel = p.relative_to(work)
            if rel.parts[0] == "republish_v5":
                old = record(Path(*rel.parts[1:]))
            elif rel.parts[0] == "s5_perimeter" and rel.parts[1].startswith("v5_round"):
                old = record(Path(*rel.parts))  # the new crops
            elif (
                rel.parts[0] == "s5_perimeter"
            ):  # review_round<n>/... = figures reviews/perimeter-rescore-.../round<n>/...
                old = (
                    figrepo()
                    / "reviews/perimeter-rescore-defadd9e6-2026-10-30"
                    / rel.parts[1].replace("review_", "")
                    / Path(*rel.parts[2:])
                )
            elif rel.parts[0] == "figrepo_final" and rel.parts[1] == "results":
                old = work / "figrepo_final/figures" / p.name  # table_S1.csv etc. as committed in the published merge
            else:
                old = Path("/nonexistent")
            rows.append(compare_file(p, old, work))
    return rows


def outputs_of(post: str, work: Path) -> list[Path]:
    r5 = work / "republish_v5"
    o = {
        "fig2": [
            r5 / "fig2/assembly/collected.csv",
            r5 / "fig2/assembly/scoring",
            r5 / "fig2/stage",
            r5 / "fig2/change_report.csv",
        ],
        "fig3": [
            r5 / "fig3/assembly/gathered.csv",
            r5 / "fig3/stage",
            r5 / "fig3/change_report.csv",
            r5 / "fig3/change_summary.md",
            r5 / "s3s5/matched_benchmark_tables",
            r5 / "s3s5/boundary_alignment_2026-10-15",
            r5 / "s3s5/boundary_alignment_s5",
            r5 / "s3s5/exclusion_remap_candidates.csv",
            r5 / "s3s5/optimized",
            work / "s5_perimeter",
        ],
        "fig4": [r5 / "fig4/assembly/final", r5 / "fig4/stage"],
        "final": [work / "figrepo_final/results"],
    }[post]
    return [p for p in o if p.exists()]


def deliver(a, work: Path, outs: list[Path], rows: list[dict], steps: Steps) -> None:
    name = re.split(r"[\\/]", a.out.rstrip("\\/"))[-1] + ("__assembly" if a.post != "final" else "__final")
    dest = "vast" if a.out.startswith("\\\\") or "reproduction_runs" in a.out else "local"
    folder = repro_out.staging(dest, name)
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} already holds files; nothing delivered")
    folder.mkdir(parents=True, exist_ok=True)
    for top in outs:
        files = [top] if top.is_file() else [p for p in top.rglob("*") if p.is_file()]
        for p in files:
            if p.is_symlink() or p.suffix == ".tif":
                continue  # links (the delivered masks) and mask copies stay where they are
            t = folder / p.relative_to(work)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t)
    shutil.copytree(steps.logs, folder / "logs", dirs_exist_ok=True)
    write_compare(folder, rows, a, steps)
    repro_out.deliver(folder, dest, name, verify_hash=True)


def write_compare(folder: Path, rows: list[dict], a, steps: Steps) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["output"])
        w.writeheader()
        w.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines = [
        f"# Figure 2-4 republish on Beaker: CPU step `{a.post}`",
        "",
        f"- delivered run (read only): `{a.local}` (on VAST: `{a.out}`)",
        f"- work folder: `{a.work}`; steps run now: {', '.join(steps.ran) or 'none (all done before)'}",
        f"- outputs against the run of record (`{R5_STR}`, read from the VAST archive; figures "
        f"`{repro_settings.figrepo_commit()}`): " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())),
        "",
        "| output | status | rows (new / record) | largest numeric difference | columns that differ |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] != "identical":
            lines.append(
                f"| `{r['output']}` | {r['status']} | {r['rows_new']} / {r['rows_record']} | {r['max_abs_diff']} | {r['columns_differing']} |"
            )
    (folder / "compare.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("post", choices=("fig2", "fig3", "fig4", "final"))
    ap.add_argument("--local", required=True, help="the delivered local copy ({local}): holds republish_v5/<fig>")
    ap.add_argument("--out", required=True, help="the delivered folder ({out}); names the __assembly delivery")
    ap.add_argument(
        "--state",
        default="",
        help="regen.py state dir (finds the other chains; default $BFS_REPRO_LOCAL_ROOT/regen_state)",
    )
    ap.add_argument(
        "--followup",
        action="append",
        default=[],
        type=Path,
        help="a follow-up route's delivery (routes/followups.yaml): its S3/S5 stack results replace a chain's failed ones",
    )
    ap.add_argument("--work", default="", help="default <state>/post_work/fig2_4")
    ap.add_argument("--from", dest="from_", action="append", default=[], help="fig=<folder holding republish_v5/<fig>>")
    ap.add_argument("--figrep2", default="", help="figures checkout for fig2/assemble.sh (default $FIGREPO)")
    ap.add_argument("--figrep3", default="", help="figures checkout for fig3/assemble.sh (default $FIGREPO)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--redo", action="append", default=[], help="run this step again (its old outputs are moved aside)")
    ap.add_argument("--no-deliver", action="store_true", help="write compare.csv/.md into the work folder only")
    ap.add_argument(
        "--compare-only", action="store_true", help="run no step: compare (and deliver) what the work holds"
    )
    a = ap.parse_args()
    a.state = a.state or str(repro_out.local_root() / "regen_state")
    a.figrep2 = a.figrep2 or str(figrepo())
    a.figrep3 = a.figrep3 or str(figrepo())
    a.work = a.work or str(Path(a.state) / "post_work" / "fig2_4")
    work = Path(a.work)
    if work.resolve() == R5.parent.resolve() or str(work.resolve()).startswith(R5_STR):
        raise SystemExit("the work folder must not be the run of record")
    srcs = deliveries(a)
    need = {
        "fig2": ("fig2",),
        "fig3": ("fig2", "fig3"),
        "fig4": ("fig2", "fig3", "fig4"),
        "final": ("fig2", "fig3", "fig4"),
    }[a.post]
    missing = [f for f in need if f not in srcs]
    if missing:
        raise SystemExit(
            f"post {a.post} needs the delivered {missing} chains (not collected in {a.state}; or pass --from)"
        )
    work.mkdir(parents=True, exist_ok=True)
    say(f"post {a.post}: deliveries {json.dumps({k: str(v) for k, v in srcs.items()})}; work {work}")
    shadow(work, srcs, work / "figrepo_s3s5", a.followup)
    steps = Steps(a, work)
    if a.compare_only:
        pass
    elif a.post == "fig2":
        steps.fig2()
    elif a.post == "fig3":
        steps.fig2()
        steps.fig3()
        steps.s3s5()
        steps.perimeter()
    elif a.post == "fig4":
        steps.fig4()
    else:
        steps.fig2(), steps.fig3(), steps.s3s5(), steps.fig4()
        steps.final()
    outs = outputs_of(a.post, work)
    rows = compare(work, outs)
    if a.no_deliver:
        write_compare(work / f"compare_{a.post}", rows, a, steps)
        say(f"compare: {work}/compare_{a.post}/compare.md")
    else:
        deliver(a, work, outs, rows, steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
