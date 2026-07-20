---
modality: any (parameter tuning)
magnification: any
dimensions: any
channels:
  - any (tunes an existing config)
sample_type: any
expected_runtime: M
gpu_required: true
outcome: |
  Grid-search any processing parameter(s) across a single stage with `bfs tune grid`, score each combination from the actual stage outputs, rank them, and write the winning values back into a params CSV that runs identically via the GUI, `bfs batch`, and Beaker.
---

# Pipeline tuning — grid-search any parameter with `bfs tune grid`

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/training/tune-grid-search.html) · [training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/tune-grid-search/> after the next deploy.
<!-- bfs:md-only-banner-end -->

Unlike the modality recipes, this is a **cross-cutting** recipe: it doesn't pin one acquisition setup — it shows how to tune the one or two parameters that matter for *your* data once you already have a working config. The reference for the full engine (metrics, `bfs tune analyze`, the `/tune-pipeline` skill) is [Pipeline Tuning](../../pipeline-tuning.md); this page is the hands-on walkthrough.

## What this recipe gives you

A ranked report (`.csv`/`.parquet`) scoring every parameter combination you swept, plus a `params_tuned.csv` with the winning values written back in — ready to run the full dataset headless. Because tuning reuses the shared `processing_parameters.csv` contract, the tuned CSV runs identically in the Streamlit GUI, local `bfs batch`, and Beaker.

## When to use it

- You have a base config that runs, but segmentation under- or over-splits and you want to sweep `seg_nuclei_min_size` / `seg_nuclei_cellprob_threshold` / `seg_nuclei_flow_threshold` objectively instead of by eye.
- You're onboarding a new acquisition and want a defensible starting point for one stage before committing to a full timecourse.
- You want a reproducible, logged sweep rather than hand-editing the CSV between runs.

## Sample expectations

| Field | Expected |
|---|---|
| Input | A `dataset.csv` file list (a `path` column; optional per-row `crop_*`) pointing at your volumes |
| Base config | A params CSV that is already **valid for the stage you're tuning** (run [`bfs tune analyze`](../../pipeline-tuning.md) first) |
| Preprocessed dir | An existing `preprocessed/` from a prior run, so only the tuned stage reruns per combo |
| GPU | Yes — each combination runs the stage headless |

## Starter configuration

A starter base config is bundled at `configs/tune-grid-search.csv`. It carries the minimum for a **segment**-stage sweep using the canonical parameter keys the tuner validates against:

- `seg_run_nuclei = True`, `seg_model_nuc = cpsam`.
- `seg_nuclei_flow_threshold`, `seg_nuclei_cellprob_threshold`, `seg_nuclei_min_size` — the three you'll most often grid.
- `voxel_xy_um` / `voxel_z_um` / `nuclei_channel_index` — **edit these to your acquisition** before tuning.

Any parameter name in the grid is validated against BFS2's known keys, so a typo fails fast instead of silently tuning nothing. Unspecified parameters fall back to BFS2 defaults at load.

## CLI walkthrough

Tuning is CLI-first. Sweep `seg_nuclei_min_size` across three values, scoring by object count, reusing an existing `preprocessed/` so only segmentation reruns:

```bash
bfs tune grid \
  docs/workflows/training/configs/tune-grid-search.csv \
  /path/to/project/paths_csv/dataset.csv \
  --stage segment \
  --grid "seg_nuclei_min_size=50,150,400" \
  --metric num_objects \
  --reuse-preprocess /path/to/project/preprocessed \
  --out /path/to/project/tune_segment.csv \
  --write-best /path/to/project/configs/params_tuned.csv
```

Sweep **two** parameters at once (cartesian product) — flow threshold × min size:

```bash
bfs tune grid \
  docs/workflows/training/configs/tune-grid-search.csv \
  /path/to/project/paths_csv/dataset.csv \
  --stage segment \
  --grid "seg_nuclei_flow_threshold=0,0.4; seg_nuclei_min_size=50,150" \
  --metric num_objects \
  --reuse-preprocess /path/to/project/preprocessed \
  --out /path/to/project/tune_flow_minsize.parquet \
  --max-combos 12
```

### Flags that matter

| Flag | Meaning |
|------|---------|
| `--stage` | Stage to tune. Supported today: `segment`, `features`. |
| `--grid` | `"name=v1,v2; name2=v3,v4"` — cartesian product over **any** valid param(s). |
| `--metric` | Quality metric. `segment`: `num_objects` (default), `total_objects`, `num_masks`. `features`: `num_objects` (rows), `num_features`. |
| `--maximize` | Maximize (default); set `False` to minimize. |
| `--reuse-preprocess` | Symlink an existing `preprocessed/` into each scratch run so upstream stages don't rerun — the big speedup. |
| `--out` | Ranked report path (`.csv` or `.parquet`). |
| `--write-best` | Write the winning values back into this params CSV. |
| `--max-combos` | Safety cap; the run logs and stops rather than silently truncating. |

### How it works

For each combination the tuner derives a params CSV (base + the combo's overrides), runs `bfs batch --stages <stage>` into an isolated scratch dir (reusing the symlinked `preprocessed/`), and scores the output artifacts — e.g. counting distinct labels in `*_cp_masks.tif`. A failed or unscorable combination is recorded with its error and skipped; one bad point never aborts the sweep.

## Verification checklist

- [ ] The ranked report at `--out` exists and lists one row per combination with a finite score.
- [ ] The top-ranked row matches what you'd pick by eye on the QC overlay for a sample timepoint.
- [ ] `--write-best` produced `params_tuned.csv` and the tuned keys hold the winning values.
- [ ] `bfs tune analyze params_tuned.csv dataset.csv --stages segment --project-root <project>` reports no ERRORs.
- [ ] Any skipped combinations in the report carry an explanatory error (not a silent blank).

## Common pitfalls

- **Tuning the wrong key** — segmentation knobs are `seg_nuclei_*` (nuclei) and `seg_cell_*` (cells), not `seg_*`. The grid rejects unknown names; check the message and use the canonical key.
- **No `--reuse-preprocess`** — without it every combo reruns preprocessing too, turning a 3-point sweep into a long job. Always point at an existing `preprocessed/`.
- **Grids that explode** — combinations multiply across parameters. Keep each axis to 2–4 values and set `--max-combos`.
- **Base CSV not stage-valid** — run `bfs tune analyze` first; the grid only overrides the keys you name, so missing headless-required values still bite.

## Next steps

- Validate before and after with [`bfs tune analyze`](../../pipeline-tuning.md) — it flags missing required values and output red flags (zero-object masks, empty feature tables).
- Drive the whole lifecycle conversationally with the `/tune-pipeline` skill (guided setup → sweep → analyze).
- Once a config is tuned, run a modality recipe end-to-end, e.g. [40x spinning-disk seg+track](40x-spinning-disk-seg-track.md) or [lattice light sheet](lls-seg-track.md).
