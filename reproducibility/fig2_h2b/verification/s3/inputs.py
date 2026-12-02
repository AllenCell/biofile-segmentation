"""Figure S3 inputs: the boundary-metric manifest uses the Figure 2 masks and images.

Checks, for the 8 Figure S3 stacks:
  - every prediction and reference path in the metric manifest is the path scored in
    Figure 2 (stack_scores.csv) and still has the sha256 recorded there;
  - the raw and restored image paths equal the study.json record layers;
  - every expected per-object result file exists (restored-image scoring: 8 masks x
    {alignment, normal offset}; raw-image scoring: 4 raw masks x 2; shifted masks:
    8 masks x 4 shifts), with counts and newest mtimes;
  - the metric script hash equals the one recorded in the frozen provenance.json.
usage: python inputs.py <AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT>
The archived folders and the paths the records name are read from their VAST copies (repro_settings).
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_settings  # noqa: E402

# The boundary-metric folder the published tables (figures repository, FIGREPO_COMMIT) were reduced from: the
# main defadd9e6 republish (republish_v5/s3s5), which replaced F:\\seg_boundary_alignment_score (not archived).
A = repro_settings.to_vast("D:\\BFS_repro_main_20261027\\republish_v5\\s3s5")
F = repro_settings.to_vast("F:\\BFS_final_figures_20260921")
MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def same(a, b):  # one recorded path in two spellings (F:\\x, F:/x, /mnt/f/x)
    return repro_settings._key(a) == repro_settings._key(b)


repo = Path(sys.argv[1])
prov = json.loads((repo / "data/boundary_alignment_2026-10-15/figure2/provenance.json").read_text())
stacks = prov["stacks"]
rows = list(
    csv.DictReader(
        open(repo / "data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv")
    )
)
scored = {(r["stack"], r["model"], r["input"]): r for r in rows}
study = json.loads((F / "study.json").read_text())
recs = {r["id"]: r for r in study["figure2"]["records"]}
man = {e["stack"]: e for e in json.load(open(A / "optimized/manifest.json"))}
print("stacks", stacks)
ok_path = ok_sha = n = 0
for s in stacks:
    e = man[s]
    for key, path in e["predictions"].items():
        model, inp = key.rsplit("_", 1)
        r = scored[(s, model, inp)]
        n += 1
        ok_path += path == r["prediction_path"]
        ok_sha += sha(repro_settings.resolve(path)) == r["prediction_sha256"]
    ref_row = scored[(s, "cpdino", "restored")]
    assert e["reference"] == ref_row["reference_path"], (s, e["reference"])
    assert same(recs[s]["layers"]["raw_image"]["path"], e["raw"]), s
    assert same(recs[s]["layers"]["h2b_denoised"]["path"], e["restored"]), s
print(f"manifest prediction paths == Figure 2 stack_scores paths: {ok_path}/{n}")
print(f"prediction sha256 == stack_scores sha256: {ok_sha}/{n}")
print("reference path == stack_scores reference_path: 8/8 (asserted)")
print("raw/restored image paths == study.json layers: 8/8 (asserted)")
for name, root, inputs, suffixes in (
    ("restored-image scoring", A / "matched_benchmark_results", ("raw", "restored"), ("", "_normal_offset")),
    ("raw-image scoring", A / "matched_benchmark_results_raw_image", ("raw",), ("", "_normal_offset")),
):
    files = [root / s / f"{m}_{i}{x}.csv" for s in stacks for m in MODELS for i in inputs for x in suffixes]
    have = [p for p in files if p.exists()]
    newest = max(p.stat().st_mtime for p in have)
    import datetime

    print(f"{name}: {len(have)}/{len(files)} files, newest {datetime.datetime.fromtimestamp(newest):%Y-%m-%d %H:%M}")
shift = sorted((A / "matched_benchmark_results_shifts").glob("F2-*/*"))
print("shift results (F2):", len(shift), "files, e.g.", [p.relative_to(A).as_posix() for p in shift[:3]])
for name in ("figure2_shape.csv.gz",):
    p = A / "matched_benchmark_tables" / name
    print(name, p.exists(), sha(p)[:16] if p.exists() else "-")
# the republish ran the archived metric script, which VAST keeps with the September folder
m = repro_settings.to_vast("F:\\seg_boundary_alignment_score\\optimized\\boundary_alignment_metric.py")
print("metric script sha256", sha(m), "== provenance", sha(m) == prov["metric_script_sha256"])
