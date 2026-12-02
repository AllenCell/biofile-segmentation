"""Check Figure 1's headless and Beaker routes against a BFS checkout, on the CPU, without running a stage.

    cd <BFS checkout> && env -u PYTHONPATH CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \\
        <python of an env that runs it> -B <repro>/fig1_platform/verification/main_1f79d49aa/route_check.py \\
        $PWD <repro> [<baseline commit, default df2b8ce56>]

Not ``-I``: the workstation's ``bfs2-t114`` env finds ``platformdirs`` (which the segmentation adapter imports)
only in the user site, which ``-I`` removes. The script puts the checkout first on ``sys.path`` and refuses to run
if ``bfs2`` is imported from anywhere else.

For each parameter CSV a Figure 1 route feeds to ``bfs batch``, it checks:

1. every row has the four columns ``Parameter,Value,Stage,Description`` (``migrate_params_csv`` refuses fewer);
2. which keys the checkout's registry (``bfs2/config/_default_params.py``) does not hold;
3. what ``migrate_params_csv`` does to a temporary copy, as ``bfs batch`` does to its CSV before loading it: rows
   removed or renamed, and rows added from the registry (flagged when the row is new since the baseline commit,
   or is a ``CHANGED_DEFAULTS`` row);
4. that the stage's request builds from the loaded rows (``params_to_*_request`` in
   ``bfs2/adapters/params_adapter.py``), which validates the enumerated values the request checks.

It also checks that ``batch`` is defined on the console class Fire routes (``CSVParityBFS2CLI``), that
``BFS2CLI.batch`` takes ``--stages`` and ``--output-dir``, and that the GUI labels the guide names are in the
checkout. Nothing is written except temporary copies, which are removed.
"""

import csv
import inspect
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TREE, REPRO = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
BASE = sys.argv[3] if len(sys.argv) > 3 else "df2b8ce56"
sys.path.insert(0, str(TREE))
import bfs2  # noqa: E402

assert bfs2.__file__.startswith(str(TREE) + "/bfs2/"), bfs2.__file__
from bfs2.adapters import params_adapter as pa  # noqa: E402
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.params_io import CHANGED_DEFAULTS, load_params_csv, migrate_params_csv  # noqa: E402

head = subprocess.check_output(["git", "-C", str(TREE), "rev-parse", "--short=9", "HEAD"], text=True).strip()
dirty = subprocess.check_output(["git", "-C", str(TREE), "status", "--porcelain", "--untracked-files=no"], text=True)
print(f"# BFS {head} ({len(dirty.splitlines())} modified tracked files), bfs2 {bfs2.__version__} from {bfs2.__file__}")

REG = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
ns: dict = {}
exec(subprocess.check_output(["git", "-C", str(TREE), "show", f"{BASE}:bfs2/config/_default_params.py"]), ns)
OLD = {r["Parameter"]: r["Value"] for r in ns["DEFAULT_PARAMS"]}
NEW = {k: v for k, v in REG.items() if k not in OLD}
STAGE = {r["Parameter"]: r["Stage"] for r in DEFAULT_PARAMS}
by_stage: dict = {}
for k, v in NEW.items():
    by_stage.setdefault(STAGE[k], []).append(f"{k}={v!r}")
print(f"registry: {len(REG)} rows; {len(NEW)} added since {BASE}, by registry Stage:")
for st_name, items in sorted(by_stage.items()):
    print(f"  {st_name}: {', '.join(items)}")
print(
    f"registry defaults changed since {BASE}: { {k: (OLD[k], REG[k]) for k in REG if k in OLD and OLD[k] != REG[k]} }"
)
print(f"registry rows removed since {BASE}: {sorted(k for k in OLD if k not in REG)}")

ROUTES = [
    (
        "Panel B preprocess, paper pin (headless guide command)",
        "fig1_platform/paper_params/panel_b/processing_parameters_20260624_163345.csv",
        "preprocess",
    ),
    (
        "Panel B preprocess, main pin (Beaker route fig1_panel_b)",
        "regen_main/preprocessing/pins/F2-L_main.csv",
        "preprocess",
    ),
    (
        "Panel C segment (headless; Beaker fig1c_segment)",
        "fig1_platform/paper_params/panel_c/processing_parameters_backup_pre_segmeasure_175354.csv",
        "segment",
    ),
    (
        "Panel C features, classify (headless; Beaker fig1c_classify)",
        "fig1_platform/paper_params/panel_c/processing_parameters_20260825_073725.csv",
        "features,classify",
    ),
]
failures = 0
with tempfile.TemporaryDirectory() as tmpdir:
    tmp = Path(tmpdir)
    for name, rel, stages in ROUTES:
        src = REPRO / rel
        print(f"\n## {name}\n{rel} --stages {stages}")
        rows = list(csv.reader(src.open(newline="", encoding="utf-8")))
        bad = [i + 1 for i, r in enumerate(rows) if len(r) != 4]
        print(f"  columns: header {rows[0]}; {len(rows) - 1} rows; rows without 4 fields: {bad or 'none'}")
        failures += bool(bad)
        keys = [r[0] for r in rows[1:]]
        print(
            f"  keys not in the registry ({len([k for k in keys if k not in REG])}): {[k for k in keys if k not in REG]}"
        )
        copy = tmp / "processing_parameters.csv"
        shutil.copyfile(src, copy)
        migrated = migrate_params_csv(copy)
        params = load_params_csv(copy)
        removed = sorted(set(keys) - set(params))
        added = {k: params[k] for k in params if k not in keys}
        print(f"  migrate (stages_updated, duplicates_removed, params_added) = {migrated}")
        print(f"  rows migrate removes or renames: {removed}")
        print(f"  rows migrate adds from the registry: {len(added)}")
        print(f"  ... of them new since {BASE}: {len([k for k in added if k in NEW])} (all listed above)")
        print(f"  ... of them CHANGED_DEFAULTS rows: { {k: v for k, v in added.items() if k in CHANGED_DEFAULTS} }")
        left = [k for k in params if k not in REG]
        refs = {}
        for k in left:
            hits = subprocess.run(
                ["git", "-C", str(TREE), "grep", "-l", "-E", f"[\"']{k}[\"']", "--", "bfs2/*.py"],
                capture_output=True, text=True,
            ).stdout.split()
            refs[k] = len([h for h in hits if "/tests/" not in h])
        print(f"  still unregistered after migrate ({len(left)}), with the number of bfs2 modules that name each: {refs}")
        for k in left:
            if refs[k]:
                print(f"    {k} = {params[k]!r}")
        try:
            built = []
            if "preprocess" in stages:
                req = pa.params_to_preprocess_request(params, tmp / "input.nd2", tmp / "out")
                built.append(f"PreprocessRequest(steps={pa.preprocessing_steps_enabled(params)})")
            if "segment" in stages:
                req = pa.params_to_segmentation_request(params, tmp / "in", tmp / "out", "1")
                built.append(f"SegmentationRequest(nuclei_method={req.nuclei_method!r}, use_3d={req.use_3d})")
            if "features" in stages:
                req = pa.params_to_feature_request(params, tmp / "masks", tmp / "raw", tmp / "out", ["488", "640"])
                built.append(type(req).__name__)
            if "classify" in stages:
                req = pa.params_to_classification_request(params, tmp / "f.csv", tmp / "out", model_path=tmp / "m.pkl")
                built.append(type(req).__name__)
            print(f"  requests build: {', '.join(built)}")
        except Exception as exc:  # report and go on: this is a check, not a run
            failures += 1
            print(f"  REQUEST FAILED: {type(exc).__name__}: {exc}")
        for k in (
            "seg_tile_grid",
            "seg_nuclei_method",
            "denoise_use_tensorrt",
            "zatt_debris_mask",
            "zatt_debris_clamp_fit_end",
            "selfcal_reference_tp",
            "label_free_backend",
        ):
            if k in params:
                print(f"  {k} = {params[k]!r}{'  (added by migrate)' if k in added else ''}")

from bfs2.cli import BFS2CLI  # noqa: E402
from bfs2.cli_parity import CSVParityBFS2CLI  # noqa: E402

sig = inspect.signature(BFS2CLI.batch)
print(f"\n## CLI\n  'batch' defined on CSVParityBFS2CLI (what Fire routes): {'batch' in vars(CSVParityBFS2CLI)}")
print(f"  BFS2CLI.batch parameters: {list(sig.parameters)[1:]}")
src = inspect.getsource(CSVParityBFS2CLI.__init__)
print(f"  CSVParityBFS2CLI sets self.tune (so `bfs tune analyze` routes): {'self.tune = ' in src}")
failures += not ("batch" in vars(CSVParityBFS2CLI) and {"stages", "output_dir"} <= set(sig.parameters))

UI = TREE / "bfs2/ui/streamlit_app"
labels = {
    "app.py": ["Change project", "Create Project Dir", "Import Parameters CSV", '"Parameters"'],
    "pages/load_data.py": ["CSV File of Paths"],
    "pages/preprocessing.py": ["Skip if exists"],
    "pages/segment.py": ["Skip if Exists"],
    "pages/features.py": ["Skip if exists"],
    "pages/pipeline.py": ["Force Rerun All"],
}
print("\n## GUI labels")
for f, want in labels.items():
    text = (UI / f).read_text(encoding="utf-8")
    missing = [w for w in want if w not in text]
    failures += bool(missing)
    print(f"  {f}: {'all present' if not missing else 'MISSING ' + str(missing)}")
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
