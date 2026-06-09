# Pipeline Tuning (`bfs tune`)

Grid-search **any** processing parameter(s) across a stage, run that stage
headless per combination, score each by a quality metric read from the
outputs, and rank them. Because tuning reuses the shared
`processing_parameters.csv` contract, a tuned CSV runs identically via the
Streamlit GUI, local `bfs batch`, and Beaker.

> **What's here:** the `bfs tune grid` (sweep) and `bfs tune analyze` (validation)
> engine, plus the `/tune-pipeline` and `/run-pipeline` Claude skills and a
> GUI-watch workflow — covered below.

## `bfs tune grid`

```bash
bfs tune grid <params.csv> <dataset.csv> \
    --stage segment \
    --grid "seg_nuclei_flow_threshold=0,0.4; seg_nuclei_min_size=50,150" \
    --metric num_objects \
    --reuse-preprocess project/preprocessed \
    --out tune_report.csv \
    --write-best params_tuned.csv
```

| Flag | Meaning |
|------|---------|
| `--stage` | Stage to tune. Supported stages today: `segment`, `features`. |
| `--grid` | `"name=v1,v2; name2=v3,v4"` — cartesian product over **any** param(s). Unknown names fail fast. |
| `--metric` | Quality metric (default per stage). `segment`: `num_objects` (mean/mask), `total_objects`, `num_masks`. `features`: `num_objects` (rows), `num_features`. |
| `--maximize` | Maximize (default) or set `False` to minimize. |
| `--reuse-preprocess` | Symlink an existing `preprocessed/` dir into each scratch run so only the tuned stage reruns (much faster). |
| `--scratch` | Per-combo scratch root (default `<out dir>/.tune/<stage>`). |
| `--out` | Ranked report (`.csv` or `.parquet`). |
| `--write-best` | Write the winning values back into this params CSV. |
| `--max-combos` | Safety cap (logged if exceeded — never silently truncated). |

### How it works

For each combination the tuner derives a params CSV (base CSV + the combo's
overrides), runs `bfs batch --stages <stage>` into an isolated scratch dir
(reusing the symlinked `preprocessed/` so upstream stages don't rerun), and
scores the output artifacts (e.g. counts distinct labels in `*_cp_masks.tif`).
Failed or unscorable combinations are recorded with their error and skipped —
one bad point never aborts the sweep.

### Notes

- The **base** params CSV must already be valid for the stage (all
  headless-required values present); the grid only overrides specific keys.
- Sweeps are GPU-bound (each combo runs the stage). Keep grids small, prefer
  `--reuse-preprocess`, and lean on `--max-combos`.
- Reuse the tuned CSV anywhere: `bfs batch …`, the GUI (Load), or
  `bfs beaker spec --docker-image … <params.csv> …` (see
  [docker-beaker.md](docker-beaker.md)).

### Example (segmentation min-size)

```bash
bfs tune grid configs/processing_parameters.csv paths_csv/file_list.csv \
    --stage segment --grid "seg_nuclei_min_size=50,150,400" \
    --metric num_objects --reuse-preprocess project/preprocessed \
    --out tune_segment.csv --write-best configs/params_tuned.csv
# → ranked report + configs/params_tuned.csv with the best min_size
```

## `bfs tune analyze`

Validate a params CSV (and optionally a project's outputs) before/after a run:

```bash
bfs tune analyze <params.csv> <dataset.csv> --stages preprocess,segment,features,track,postprocess \
    --project-root <project>
```

It flags, with concrete fixes:
- **Missing headless-required values** per stage (discovered from the CLI source, so the
  check never drifts) — the exact one-at-a-time gaps you'd otherwise hit at runtime
  (`anisotropy_ratio`, `feat_input_source`, `post_manifest_name`, …). ERROR if
  unconditionally required, WARN if only needed when a feature is enabled.
- **Metadata mismatch** — `anisotropy_ratio` vs voxel_z/voxel_xy, channel index vs channel count.
- **Output red flags** (with `--project-root`) — zero-object masks, empty feature tables.

Exit code is non-zero if any ERROR — wire it into CI or a pre-run gate.

## Guided workflow — the `/tune-pipeline` and `/run-pipeline` skills

Inside Claude Code, two skills cover the lifecycle conversationally:

**`/tune-pipeline`** — *build and optimize* a config:
- `/tune-pipeline new` — guided setup for a new dataset: it reads the file metadata to seed
  `anisotropy_ratio`/channels, builds a params CSV, and validates it with `bfs tune analyze`
  until clean.
- `/tune-pipeline tune` — proposes and runs `bfs tune grid` sweeps per stage, confirms winners.
- `/tune-pipeline analyze` — validate a config / inspect a project's outputs.

**`/run-pipeline`** — *run a tuned config on new data*: take an already-tuned
`processing_parameters.csv` + a **new** filelist, validate it against the new data, then run.

Both ask **where to run** — local `bfs batch`, **Beaker** (`bfs beaker spec`/`submit`,
`--beaker-image`), or the **GUI live** view — and finish with `bfs tune analyze`.

## Watching live in the GUI

To watch the tuned settings load and sanity-check segmentation visually, launch Streamlit
pointed at the project and open it in a browser:

```bash
streamlit run BFS.py --server.port=8501
# open http://localhost:8501 → set the project root in the sidebar → click "Load"
# to load the params CSV → walk the pages to see each tuned value
```

The GUI, `bfs batch`, and Beaker all read the same `processing_parameters.csv`, so what you
see in the GUI is exactly what runs headless.

## Worked example — EMT timelapse from public S3

End-to-end on the public AllenCell EMT OME-Zarr (validated in the `bfs2-gpu-full` image on GPU):

```bash
# dataset.csv: a 'path' column of https://allencell.s3.amazonaws.com/.../*.ome.zarr (+ per-row crop_*)
# params CSV: nuclei=ch1 (mEGFP), anisotropy_ratio≈10.63 (=2.88/0.2708), crop+blackref+denoise+label-free on,
#   seg model = /app/models/segmentation_models/nuclei/cpsam_20250926_160202,
#   cp3_python=/app/.venv-cp3/bin/python  (container CP3 venv, not conda)

# 1) validate the config before running
bfs tune analyze project/configs/params.csv project/paths_csv/file_list.csv \
    --stages preprocess,segment,features,postprocess

# 2) full pipeline (reads OME-Zarr straight from S3)
bfs batch project/configs/params.csv project/paths_csv/file_list.csv \
    --stages preprocess,segment,features,postprocess --output-dir project --gpu
# → preprocessed/ (Raw_Crop, FixedOffsetCorrected[_Denoised]_Crop, LabelFree_Crop),
#   segmented/ masks, features/*.parquet, ome_zarr/ + manifests/

# 3) tune segmentation, reusing the denoised preprocessed dir (only segment reruns)
bfs tune grid project/configs/params.csv project/paths_csv/file_list.csv --stage segment \
    --grid "seg_nuclei_cellprob_threshold=-2,0,2; seg_nuclei_min_size=50,150" \
    --metric num_objects --reuse-preprocess project/preprocessed \
    --out project/tune_segment.csv --write-best project/configs/params_tuned.csv

# 4) re-validate the result, including output red flags
bfs tune analyze project/configs/params_tuned.csv project/paths_csv/file_list.csv \
    --stages segment --project-root project
```

For private buckets, mount the data on Beaker rather than streaming (private-S3 ND2 frame
streaming isn't supported) — see [docker-beaker.md](docker-beaker.md).
