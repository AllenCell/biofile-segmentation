"""Write the Figure 2-4 / S2-S6 Beaker routes' case lists, upload lists and vendored harness (workstation, CPU only).

    python3 -I reproducibility/regen/jobs/fig2_4/make_lists.py [--check]

Reads the republish run of record (D:\\BFS_repro_main_20261027\\republish_v5) and every file its cases read from the
paper's VAST archive ($BFS_REPRO_VAST_MOUNT/BFS_paper_2026, ../../../common/repro_settings.env; a recorded
workstation path is resolved to its archive copy by repro_settings.to_vast), read only, and writes, beside this file:

  cases/<route>.txt  the work items one route's job runs, one per line (a Figure 2/3 case id, a Figure 4 line id,
                     or an S3/S5 metric item `A|B|C|shift <stack> [BA_MODELS]`), in the order the job runs them
  lists/<route>.txt  every file the route's items read, one archive path (relative to BFS_paper_2026) per line,
                     for `beaker_run.py plan --upload-tree`: each is uploaded to the run's inputs/vast/<path>
  lists/harness_paths.tsv  for each archive folder the lists use, the workstation folder the harnesses, the
                     published receipts and the project.json files name it by (as the harnesses' local() spells
                     it); job.sh links every uploaded file back at that path inside the container, so they run
                     unchanged
  lists/CHAINS.tsv   the chains in order (chain, route, the case lists its --stages values name), which job.sh reads
                     to link a route's inputs and those of the chain's earlier routes, and to refuse a missing one
  v5/                byte copies of the republish_v5 harness, case tables and manifests the jobs and the
                     workstation post steps run (v5/SHA256SUMS maps every copy to its original)

A route of a chain (same run folder) lists only what its own items read that an earlier route of the chain did not
upload. Every listed file must be in the archive: a missing one is an error. --check rewrites nothing and fails if
a committed file differs from what would be written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
import repro_settings  # noqa: E402  (the archive copy of a recorded workstation path)

# The run of record's folder, the study and the metric code as the harnesses name them (read from the archive)
R5 = Path("/mnt/d/BFS_repro_main_20261027/republish_v5")
STUDY = Path("/mnt/f/BFS_final_figures_20260921/study.json")
METRIC_CODE = Path("/mnt/f/seg_boundary_alignment_score/optimized")
MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")

# route -> what it runs. The chains (one workspace run folder each) are fig2_rep, fig3_rep and fig4_rep.
FIG2 = {
    "fig2_rep_H_sam": lambda c: c["power"] == "high" and c["model"] in ("cpsam", "cpsam_v2"),
    "fig2_rep_L_sam": lambda c: c["power"] == "low" and c["model"] in ("cpsam", "cpsam_v2"),
    "fig2_rep_dino": lambda c: c["model"] in ("cpdino", "cpdino-vitb"),
}
FIG3 = {
    "fig3_rep_H": lambda c: c["record"].startswith("F3-H"),
    "fig3_rep_L_cpsam": lambda c: c["record"].startswith("F3-L") and c["model"] == "cpsam",
    "fig3_rep_L_cpsam_v2": lambda c: c["record"].startswith("F3-L") and c["model"] == "cpsam_v2",
    "fig3_rep_L_dino": lambda c: c["record"].startswith("F3-L") and c["model"] in ("cpdino", "cpdino-vitb"),
}
FIG4 = {
    "fig4_rep_F2": lambda n: "_F2_" in n,
    "fig4_rep_F3_dino": lambda n: n.startswith("fig4_F3_cpdino") or ("HS10_cpdino" in n),
    "fig4_rep_F3_sam_br": lambda n: n.startswith("fig4_F3_cpsam_br_") and "atten" not in n,
    "fig4_rep_F3_sam_atten": lambda n: n.startswith("fig4_F3_cpsam_br_atten") or ("HS10_cpsam" in n),
}
# Follow-ups (../../routes/followups.yaml): S3/S5 GPU items that run out of memory on the L40S, each rerun on an H200
# with the published arguments, in its own run folder, on its chain's delivered project (--project-dir)
FOLLOWUPS = {
    "s3_f2h05_h200": (["A F2-H-S05", "B F2-H-S05"], ("F2-H-S05",), ["manifest.json"]),
    "s5_s18_h200": (
        ["A F3-L-S18", "B F3-L-S18", "C F3-L-S18"],
        ("F3-L-S18",),
        ["manifest.json", "manifest_preharmonization.json"],
    ),
}
CHAINS = {
    "fig2_rep": list(FIG2),
    "fig3_rep": [*FIG3, "fig3_rep_s5"],
    "fig4_rep": list(FIG4),
    "s3_f2h05": ["s3_f2h05_h200"],
    "s5_s18": ["s5_s18_h200"],
}
S3_STACKS = ("F2-H-S24", "F2-H-S17", "F2-H-S00", "F2-H-S05", "F2-L-S21", "F2-L-S14", "F2-L-S11", "F2-L-S05")
S5_STACKS = ("F3-H-S00", "F3-H-S17", "F3-H-S13", "F3-H-S07", "F3-L-S00", "F3-L-S08", "F3-L-S12", "F3-L-S18")
# S5 edge ceiling of F3-L-S18 split by model as the published run's #retry2 lines (BA_GPU_CAP_GB=32 for both)
S18_SPLIT = (
    "cpsam_raw,cpsam_restored,cpsam_v2_raw,cpsam_v2_restored",
    "cpdino_raw,cpdino_restored,cpdino-vitb_raw,cpdino-vitb_restored",
)

# republish_v5 files the jobs and the post steps run (relative to republish_v5/), copied byte for byte into v5/
VENDOR = [
    "fig2/cases.csv",
    "fig2/roi_census.csv",
    "fig2/params_check.csv",
    "fig2/assemble.sh",
    "fig2/scripts/regen_case.py",
    "fig2/scripts/assemble_fig2.py",
    "fig2/scripts/make_jobs.py",
    "fig2/scripts/roi_census.py",
    "fig3/assemble.sh",
    "fig3/tools/assemble.py",
    "fig3/tools/build_engine_v5.py",
    "fig3/tools/cases.jsonl",
    "fig3/tools/make_jobs.py",
    "fig3/tools/pin_engines_v5.py",
    "fig3/tools/republish_case.py",
    "fig3/tools/run_case.sh",
    "fig4/assemble.sh",
    "fig4/shared_masks.tsv",
    "fig4/bin/apply_fig4_empty_registry.py",
    "fig4/bin/assemble.py",
    "fig4/bin/build_figures.sh",
    "fig4/bin/make_jobs.py",
    "fig4/bin/republish_worker.py",
    "fig4/bin/run_line.sh",
    "fig4/bin/stage.py",
    "fig4/bin/validate_case.py",
    "fig4/bin/workers/caax_parameter_sweep.py",
    "fig4/bin/workers/publication_caax_worker.py",
    "fig4/bin/workers/run_nuclear_benchmark.py",
    "s3s5/cpu_steps.sh",
    "s3s5/exclusion_remap_candidates.csv",
    "s3s5/excluded_objects_new_labels.csv",
    "s3s5/legend_numbers.py",
    "s3s5/legend_numbers_s5.py",
    "s3s5/optimized/manifest.json",
    "s3s5/optimized/manifest_preharmonization.json",
    "s3s5/prepare_s3s5.py",
    "s3s5/reduce.py",
    "s3s5/remap_s5_exclusions.py",
    "s3s5/shift_one.py",
    "jobs/fig2.jobs",
    "jobs/fig3.jobs",
    "jobs/fig3build.jobs",
    "jobs/fig4.jobs",
    "jobs/retry.jobs",
    "jobs/s3s5.jobs",
    "jobs/s5retry.jobs",
    "jobs/seed.jobs",
    "sched.py",
]
# the figures-repo script shift_one.py loads from FIGREPO/scripts (the checkout the S5 ceiling ran from). That
# commit is not in the clean figures repository, so its copy is checked against the sha256 v5/SHA256SUMS records.
FIGREPO_SHIFT = Path("/home/derekt/bfs_wt/figures-review/scripts/boundary_alignment_shift_ceiling.py")
SHIFT_COPY = "figrepo_scripts/boundary_alignment_shift_ceiling.py"


def archived(path: str | Path) -> Path:
    """Where this script reads a file the harnesses name by its workstation path: its archive copy."""
    return repro_settings.to_vast(str(path))


def local(value: str) -> str:
    """A Windows (F:/..., C:\\...) or WSL spelling as the harnesses' own local() makes it on Linux."""
    value = str(value).replace("\\", "/")
    if len(value) > 2 and value[1] == ":":
        return f"/mnt/{value[0].lower()}/{value[3:]}"
    return value


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def csv_params(path: str) -> dict:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


def fig2_reads(c: dict) -> list[str]:
    pub = Path(c["published_mask"]).parent
    return [c["input_path"], c["checkpoint"], c["published_params_csv"], str(pub / "result.json")]


def fig3_reads(c: dict, records: dict) -> list[str]:
    rec = records[c["record"]]
    params = csv_params(archived(local(c["params"])))
    if c["input"] == "restored":
        images = [local(rec["layers"]["h2b_denoised"]["path"]), local(rec["layers"]["caax_denoised"]["path"])]
    else:
        caax = local(rec["layers"]["raw_image"]["path"])
        images = [caax, caax.removesuffix("_C0_T0001.tif") + "_C1_T0001.tif"]
    return [
        str(STUDY),  # republish_case.py reads each case's record (layers, spacing, shape) from it
        local(c["params"]),
        str(Path(c["published_dir"]) / "result.json"),
        local(params["seg_model_nuc"]),
        local(params["seg_model_cyto"]),
        *images,
    ]


def fig4_reads(line: str) -> list[str]:
    case = json.loads(archived(R5 / "fig4" / line / "case.json").read_text())
    out = []
    projects = [json.loads(archived(Path(local(s)) / "project.json").read_text()) for s in case["sources"]]
    out += [str(Path(local(s)) / "project.json") for s in case["sources"]]
    for i, rid in case["records"]:
        p = projects[i]
        rec = next(r for r in p["records"] if r["id"] == rid)
        keys = (
            ["ablation_h2b"] if case["kind"] == "nuclei" else ["ablation_h2b", "ablation_caax", "nuclei", "reference"]
        )
        cond = p.get("input_condition", "restored")
        if case["kind"] != "nuclei" and cond == "raw":
            keys += ["h2b_raw", "caax_raw"]
        out += [local(rec["layers"][k]["path"]) for k in keys]
    p = projects[0]
    out += [local(v) for v in p["models"].values()]
    if case["kind"] != "nuclei":
        out.append(local(p["base_params"]["seg_model_nuc"]))
    return out


def metric_reads(stacks, manifests) -> list[str]:
    out = [str(METRIC_CODE / "run_matched_benchmark.py"), str(METRIC_CODE / "boundary_alignment_metric.py")]
    for m in manifests:
        for e in json.loads(archived(R5 / "s3s5/optimized" / m).read_text()):
            if e["stack"] in stacks:
                out += [e["raw"], e["restored"]]
    return out


def build() -> dict[str, str]:
    """{relative output path: text} for every file this script owns (cases/, lists/)."""
    files: dict[str, str] = {}
    cases2 = list(csv.DictReader(open(archived(R5 / "fig2/cases.csv"), newline="")))
    cases3 = [json.loads(x) for x in archived(R5 / "fig3/tools/cases.jsonl").read_text().splitlines() if x.strip()]
    records = {r["id"]: r for r in json.loads(archived(STUDY).read_text())["figure3"]["records"]}
    lines4 = [r.split("\t")[1] for r in archived(R5 / "jobs/fig4.jobs").read_text().splitlines()[1:] if r.strip()]
    items: dict[str, list[str]] = {}
    reads: dict[str, list[str]] = {}
    for route, keep in FIG2.items():
        sel = sorted((c for c in cases2 if keep(c)), key=lambda c: (c["model"], c["case_id"]))
        items[route] = [c["case_id"] for c in sel]
        reads[route] = [p for c in sel for p in fig2_reads(c)]
    items["fig2_rep_dino_s3"] = [f"{k} {s}" for s in S3_STACKS for k in ("A", "B")]  # a second --stages value
    reads["fig2_rep_dino"] += metric_reads(S3_STACKS, ["manifest.json"])
    for route, keep in FIG3.items():
        sel = sorted((c for c in cases3 if keep(c)), key=lambda c: (c["model"], c["case"]))
        items[route] = [c["case"] for c in sel]
        reads[route] = [p for c in sel for p in fig3_reads(c, records)]
    s5 = [f"{k} {s}" for s in S5_STACKS for k in ("A", "B", "C")]
    s5 += [f"shift {s}" for s in S5_STACKS if s != "F3-L-S18"] + [f"shift F3-L-S18 {m}" for m in S18_SPLIT]
    items["fig3_rep_s5"] = s5
    reads["fig3_rep_s5"] = metric_reads(S5_STACKS, ["manifest.json", "manifest_preharmonization.json"])
    for route, (todo, stacks, manifests) in FOLLOWUPS.items():
        assert set(todo) <= set(items["fig2_rep_dino_s3"] + s5), route  # a follow-up reruns a chain's own items
        items[route] = todo
        reads[route] = metric_reads(stacks, manifests)
    for route, keep in FIG4.items():
        items[route] = [n for n in lines4 if keep(n)]
        reads[route] = [p for n in items[route] for p in fig4_reads(n)]
    every2 = [c["case_id"] for c in cases2]
    every3 = [c["case"] for c in cases3]
    assigned = [x for r in FIG2 for x in items[r]]
    assert sorted(assigned) == sorted(every2) and len(set(assigned)) == 400, "Figure 2 cases not covered once"
    assigned = [x for r in FIG3 for x in items[r]]
    assert sorted(assigned) == sorted(every3) and len(set(assigned)) == 400, "Figure 3 cases not covered once"
    assigned = [x for r in FIG4 for x in items[r]]
    assert sorted(assigned) == sorted(lines4) and len(set(assigned)) == 48, "Figure 4 lines not covered once"
    # (archive folder, the workstation folder the harnesses name it by): an archive file the map gives two names
    # (repro_settings.SAME_BYTES) has two rows, and job.sh links it at both
    harness: set[tuple[str, str]] = set()
    chains, missing = [], []
    for chain, routes in CHAINS.items():
        seen: set[str] = set()
        for route in routes:
            paths = [p for p in dict.fromkeys(reads[route]) if p not in seen]
            rels = []
            for p in paths:
                assert p.startswith("/") and not p.startswith(str(R5.parent) + "/"), p  # outputs, never inputs
                rel = repro_settings.vast_rel(p)
                if not repro_settings.vast(rel).is_file():
                    missing.append(f"{route}: {p} (archive {rel})")
                n, folder = repro_settings.vast_row(p)
                # the row covers the root (F: = /mnt/f, two components here; / = none) and n - 1 folders below it
                spelled = "/" + "/".join(p.lstrip("/").split("/")[: n - 1 + (2 if p.startswith("/mnt/") else 0)])
                harness.add((folder, spelled))
                rels.append(rel)
            if len(set(rels)) != len(rels):
                raise SystemExit(f"{route}: two listed files have one archive copy")
            seen.update(paths)
            files[f"lists/{route}.txt"] = (
                f"# {route} (chain {chain}): files its items read that no earlier route of the chain uploads, as\n"
                "# paths inside the VAST archive (BFS_paper_2026). Written by make_lists.py; uploaded with\n"
                "# beaker_run.py plan --upload-tree to inputs/vast/<path>, linked back by job.sh (harness_paths.tsv).\n"
                + "".join(f"{r}\n" for r in sorted(rels))
            )
            names = [route] + ([f"{route}_s3"] if f"{route}_s3" in items else [])
            chains.append(f"{chain}\t{route}\t{','.join(names)}\n")
            for name in names:
                files[f"cases/{name}.txt"] = "".join(f"{x}\n" for x in items[name])
    if missing:
        raise SystemExit(f"{len(missing)} listed files are not in the archive, e.g.:\n  " + "\n  ".join(missing[:20]))
    files["lists/harness_paths.tsv"] = (
        "# archive folder (in BFS_paper_2026) -> a folder the harnesses name it by; job.sh links each listed file\n"
        "# at the path every row it lies under gives (written by make_lists.py)\narchive_folder\tharness_folder\n"
        + "".join(f"{a}\t{h}\n" for a, h in sorted(harness))
    )
    files["lists/CHAINS.tsv"] = "chain\troute\tcase_lists\n" + "".join(chains)
    return files


def vendor(check: bool) -> list[str]:
    """Copy VENDOR into v5/ (and check the figures-repo shift script's copy); returns the SHA256SUMS lines, each
    naming its original as the run of record spelled it."""
    lines, problems = [], []
    pairs = [(R5 / rel, HERE / "v5" / rel) for rel in VENDOR]
    pairs += [
        (R5 / "fig4" / n / "case.json", HERE / "v5/fig4" / n / "case.json")
        for n in sorted(os.listdir(archived(R5 / "fig4")))
        if n.startswith("fig4_") and archived(R5 / "fig4" / n / "case.json").exists()
    ]
    recorded = {
        x.split("  ")[1]: x.split("  ")[0]
        for x in (HERE / "v5/SHA256SUMS").read_text().splitlines()
        if x and not x.startswith("#")
    }
    shift = HERE / "v5" / SHIFT_COPY
    if digest(shift) != recorded.get(SHIFT_COPY):
        problems.append(str(shift))
    for src, dst in pairs:
        d = digest(archived(src))
        if check:
            if not dst.exists() or digest(dst) != d:
                problems.append(str(dst))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(archived(src), dst)
        lines.append(f"{d}  {dst.relative_to(HERE / 'v5')}  <-  {src}\n")
    lines.append(f"{recorded.get(SHIFT_COPY)}  {SHIFT_COPY}  <-  {FIGREPO_SHIFT}\n")
    if problems:
        raise SystemExit(f"vendored copies differ from their originals: {problems[:5]}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    files = build()
    sums = vendor(a.check)
    files["v5/SHA256SUMS"] = (
        "# Byte copies of the Figure 2-4 republish run of record (republish_v5) and the figures-repo script its S5\n"
        "# edge ceiling ran. sha256  copy  <-  original\n" + "".join(sums)
    )
    bad = []
    for rel, text in files.items():
        p = HERE / rel
        if a.check:
            if not p.exists() or p.read_text() != text:
                bad.append(rel)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
    if bad:
        print("differs:", bad)
        return 1
    for route in [r for rs in CHAINS.values() for r in rs]:
        listed = [x for x in files[f"lists/{route}.txt"].splitlines() if x and not x.startswith("#")]
        n = len(listed)
        size = sum(repro_settings.vast(x).stat().st_size for x in listed)
        print(
            f"{route:24s} items {len(files[f'cases/{route}.txt'].splitlines()):4d}  upload {n:5d} files {size / 1e9:7.2f} GB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
