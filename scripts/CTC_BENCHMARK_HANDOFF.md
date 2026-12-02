# Handoff: BFS vs HOCT tracking benchmark on CTC data (BFS paper figure)

You are a Claude Code session on the dual-GPU workstation. Follow these steps in order. The deliverables are listed in step 8. Report what the data shows, including any datasets where HOCT wins.

## Background
- **Goal:** a paper figure comparing BFS nucleus tracking with HOCT (Higher-Order Cell Tracking Transformer, arXiv 2607.11754, github.com/royerlab/hoct) on the standard Cell Tracking Challenge (CTC) metrics:
  - **CLB:** the main score, the mean of LNK and BIO
  - **LNK:** linking accuracy
  - **BIO:** biology, the mean of CT, TF, BC and CCA; BC measures division detection
- **Harness:** branch `feat/ctc-benchmark`, PR derekthirstrup/BFS#777.
  - `bfs2/tracking/ctc_export.py` writes CTC result folders.
  - `scripts/benchmark_ctc_tracking.py` has three steps: `run` → `score` → `plot`. Run it with `--help`.
- **Three series to compare**, all on identical detections:
  1. **HOCT**, default model `general_v1`
  2. **BFS main**, current origin/main
  3. **BFS +763/764**, with the daughter-linking PRs 763 (`feat/tiff-folder-lattice-pipeline`) and 764 (`feat/tracker-seeded-merge-split`)
- An earlier laptop run is **not** usable for BFS; it used stale code. Start fresh.

## 1. Download the CTC training data (about 7.4 GB)
Run in Git Bash. The zips come from the official CTC server:
```bash
mkdir -p /c/data/CTC/training && cd /c/data/CTC/training
for d in Fluo-N3DH-CHO Fluo-C3DL-MDA231 Fluo-C3DH-A549 Fluo-N3DH-SIM+ Fluo-N3DH-CE; do
  curl -sSL --retry 5 -C - -o "$d.zip" "http://data.celltrackingchallenge.net/training-datasets/$d.zip" \
    && unzip -q -o "$d.zip" && rm "$d.zip" && echo "done $d"
done
```
Check that each dataset has `01/`, `01_GT/TRA/man_track.txt` and `01_ST/SEG/` (and the same for `02`). SIM+ has no `_ST` folder; the harness falls back to the GT markers, which are complete segmentations for that simulated data.

Optional extra coverage, only if the user asks: `Fluo-C3DH-H157` (7.5 GB). 2D datasets such as Fluo-N2DH-GOWT1 and Fluo-N2DL-HeLa are untested with BFS.

## 2. Environments
```bash
git clone https://github.com/AllenCell/biofile-segmentation.git   # or fetch in an existing checkout
cd BFS && git fetch origin
```
- **BFS/benchmark environment** (the normal bfs2 conda env): `pip install -e ".[benchmark]"`. This installs py-ctcmetrics and matplotlib.
- **HOCT environment**, kept separate because it has its own torch:
  ```bash
  conda create -y -n hoct python=3.12
  conda run -n hoct pip install torch --index-url https://download.pytorch.org/whl/cu128
  conda run -n hoct pip install "hoct[bioio]"
  conda run -n hoct python -c "import torch,hoct; print(torch.cuda.is_available(), hoct.available_models())"
  ```
  Pass the executable to the harness as `--hoct-cmd <conda>/envs/hoct/Scripts/hoct.exe`. Without a Gurobi licence HOCT logs "Solver failed with Gurobi, trying Scip". That is expected: SCIP is slower but still finds the optimal solution.

## 3. Check that BFS runs through the app's tracking path
`run_bfs()` in `scripts/benchmark_ctc_tracking.py` already tracks with `bfs2.api.run_tracking` and the app's default parameters (`app_default_params()`), so every step the app runs (corrective passes, outlier splitting, mitosis cleanup, track filters, id compaction) is included. The CTC export reads the app's own `*_tracked.tif` and `tracking_data.json`. Do not replace it with a direct `NucleusTracker` loop or with `process_position_group(write_outputs=False)`: the steps that depend on written output would be skipped.

Before running BFS:
1. Confirm that `run_bfs()` still calls `run_tracking`.
2. After a run, check that each `<seq>_RES/bfs_params.json` holds the parameter set you meant to use, and report it.

Test on synthetic data first: a tiny 3D CTC sequence with one division should score CLB = 1.0 (`pytest tests/test_tracking/test_ctc_export.py` covers a division end to end).

## 4. Fairness rules (fix these BEFORE looking at any scores)
- Identical detections for all three series: the default `--detections st`, prepared by the harness.
- Same frames: the harness tracks only GT-annotated frames. CE annotates 195 of 250.
- HOCT: default model `general_v1` and default CLI options. Do **not** use `ctc_v0`; it was likely trained on these training sequences.
- BFS: app defaults (step 3). If any BFS parameter is tuned on these datasets, tune on sequence 01 and report on 02, then the reverse, and say so.
- Don't change HOCT `--max-dt` or the BFS gap length for only one tracker. CHO's GT divisions have 4–12 frame gaps that neither tracker bridges by default. Explain this in the figure caption rather than tuning around it.

## 5. Build the branches
```bash
# Series 2: harness on current main (feat/ctc-benchmark is origin/main + harness; rebase if main moved)
git switch feat/ctc-benchmark && git pull

# Series 3: combined branch with both PRs
gh pr view 763 --json state; gh pr view 764 --json state   # if already MERGED, series 2 already includes them
git switch -c bench/pr763-764 origin/feat/ctc-benchmark
git merge --no-edit origin/feat/tiff-folder-lattice-pipeline
git merge --no-edit origin/feat/tracker-seeded-merge-split   # resolve conflicts carefully; ask the user if unclear
pytest tests/test_tracking -q
```
Do not push `bench/pr763-764`; it's a local evaluation branch.

## 6. Run
Output folders: `C:/data/CTC/bench_hoct`, `bench_main`, `bench_pr764`.
```bash
ROOT=C:/data/CTC/training
# Series 1: HOCT (any branch; HOCT doesn't use BFS code). CE is the slowest: expect an hour or more per sequence with SCIP.
python scripts/benchmark_ctc_tracking.py run --ctc-root $ROOT --out C:/data/CTC/bench_hoct --methods hoct --hoct-cmd "<conda>/envs/hoct/Scripts/hoct.exe"
# If CE runs out of GPU memory, rerun only CE with: --datasets Fluo-N3DH-CE --hoct-args "--tile on"

# Series 2, on feat/ctc-benchmark
python scripts/benchmark_ctc_tracking.py run --ctc-root $ROOT --out C:/data/CTC/bench_main --methods bfs
# Series 3, on bench/pr763-764
python scripts/benchmark_ctc_tracking.py run --ctc-root $ROOT --out C:/data/CTC/bench_pr764 --methods bfs
```
Run HOCT in the background while the BFS series run.

## 7. Score and plot
```bash
for d in bench_hoct bench_main bench_pr764; do
  python scripts/benchmark_ctc_tracking.py score --ctc-root $ROOT --out C:/data/CTC/$d --threads 4
done
python scripts/benchmark_ctc_tracking.py plot --out C:/data/CTC/figure \
  --run "BFS main" bfs C:/data/CTC/bench_main \
  --run "BFS +763/764" bfs C:/data/CTC/bench_pr764 \
  --run HOCT hoct C:/data/CTC/bench_hoct
```
Scoring holds full 3D masks in RAM, one copy per worker. Lower `--threads` if memory runs short.

## 8. Deliverables for the user
1. `C:/data/CTC/figure/ctc_comparison.png`, `.svg` and `.csv` (per-dataset mean CLB/LNK/BIO for the three series).
2. A results table (markdown) per dataset and series with CLB, LNK, BIO, BC(0), GT divisions, TP/FP divisions (from each `scores.csv`), and runtime from each `timings.csv`.
3. A short methods note for the paper:
   - CTC training data and datasets used
   - silver-truth detections, the same for all trackers
   - the metrics (py-ctcmetrics version, CLB = mean of LNK and BIO, BC(0))
   - the HOCT version and model
   - the BFS commit hashes for both series and the exact parameters
   - GPU/CPU and solver (SCIP vs Gurobi)
4. An honest summary: where BFS +763/764 meets or exceeds HOCT, where it doesn't, and why (e.g. CHO's long-gap divisions).
5. The caveat that this is a same-detection comparison on CTC *training* data. The HOCT paper's Table 3 numbers are from the hidden test set and aren't directly comparable. A leaderboard claim needs an official CTC submission.

## Known gotchas
- The BFS auto search radius (the app heuristic) logs "search_radius … very large compared to avg_diameter". That is shipped behaviour; keep whichever setting step 3 decides and apply it to both BFS series.
- `DATASET_SCALES` voxel sizes match celltrackingchallenge.net/3d-datasets (checked 2026-09-25).
- `run` reuses a result folder only if its `run_config.json` matches. Use `--overwrite` after changing code; the config doesn't include the git commit.
- Keep text files LF (see CLAUDE.md).
