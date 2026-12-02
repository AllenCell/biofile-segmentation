"""Freeze a built Figure 6 pipeline folder into bfs-paper-figures as the checksum-verified snapshot.

    python stage_snapshot.py <PROJ>/figure_preprocessing_ablation/v8 <bfs-paper-figures checkout>

Copies the artwork (figure/fig.pdf -> figure_6.pdf, fig.svg -> figure_6.svg), every top-level scored CSV in data/,
the gold inputs it scored against (data/inputs/), the caption and the methods companion, and the analysis code
as analysis_source.zip (fixed timestamps, so the same code gives the same bytes). It then writes receipt.json with
the sha256 of every file, which `bfs_figures.library.organoid_draft.snapshot()` checks before importing.
The target folder is replaced: files from an earlier snapshot that this build did not write are removed.
"""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

build, repo = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
dest = repo / "data/liberali_organoid_draft"
CODE = [
    "config.py",
    "ctc_to_json.original.py",
    "run_all.py",
    "draft_status.json",
    "lib",
    "panels",
    "scripts",
    "tests",
    "vendor",
]
DOCS = {
    "README.md": "README.md",
    "captions.md": "captions.md",
    "checks.md": "checks.md",
    "figure6_caption.md": "figure6_caption.md",
}

for required in ["figure/fig.pdf", "figure/fig.svg", "data/source_code_versions.csv", "figure6_caption.md"]:
    if not (build / required).is_file():
        raise SystemExit(f"{build / required} is missing: run run_all.py --in-place first")
if dest.exists():
    shutil.rmtree(dest)
dest.mkdir(parents=True)
shutil.copy2(build / "figure/fig.pdf", dest / "figure_6.pdf")
shutil.copy2(build / "figure/fig.svg", dest / "figure_6.svg")
for p in sorted((build / "data").glob("*.csv")):
    shutil.copy2(p, dest / p.name)
for p in sorted((build / "data/inputs").glob("*")):
    shutil.copy2(p, dest / p.name)
for src, name in DOCS.items():
    shutil.copy2(build / src, dest / name)
code = sorted(
    f
    for item in CODE
    for f in ([build / item] if (build / item).is_file() else (build / item).rglob("*"))
    if f.is_file() and "__pycache__" not in f.parts and f.suffix in {".py", ".json", ".txt", ".md", ".LICENSE", ""}
)
with zipfile.ZipFile(dest / "analysis_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in code:
        info = zipfile.ZipInfo(str(f.relative_to(build)), date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, f.read_bytes())
files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}
receipt = {
    "figure": "figure_6",
    "status": "final",
    "source_revision": f"Project_Liberali_Organoid/figure_preprocessing_ablation/{build.name}",
    "pending": [],
    "files": files,
}
(dest / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
print(f"staged {len(files)} files ({len(code)} code files in analysis_source.zip) into {dest}")
