# Pipeline Tuning (`bfs tune`)

Grid-search **any** processing parameter(s) across a stage, run that stage
headless per combination, score each by a quality metric read from the
outputs, and rank them. Because tuning reuses the shared
`processing_parameters.csv` contract, a tuned CSV runs identically via the
Streamlit GUI, local `bfs batch`, and Beaker.

> **Status:** `bfs tune grid` (this page) is the first piece. A conversational
> setup guide, `bfs tune analyze` (results/omission checks), and a GUI-watch
> mode are planned follow-ups.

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
