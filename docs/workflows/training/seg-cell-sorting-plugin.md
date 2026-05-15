---
modality: phenotype-driven sorting
magnification: 40x typical
dimensions: 3D
channels:
  - DAPI or H2B (nuclei)
  - 1-3 phenotype markers
sample_type: fixed or live (single timepoint)
expected_runtime: M
gpu_required: true
outcome: |
  Segment nuclei, extract phenotype features, then run the cell-sorting plugin to bin cells into named populations and produce a per-class summary CSV plus a labeled mask volume.
---

# 3D segmentation and cell sorting plugin

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/seg-cell-sorting-plugin.html) · [training board](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/seg-cell-sorting-plugin/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A recipe that pairs the standard segmentation + features pipeline with the `cell_sorting` postprocess plugin to bin cells into named populations (e.g. high/low marker expression, cell-cycle phase, intensity-ratio gates) without leaving the BFS2 stack.

## What this recipe gives you

- A standard segmentation + features run.
- A new label volume `plugin_outputs/cell_sorting/<scene>_classes.tif` where every voxel is labeled by class id.
- A summary CSV `plugin_outputs/cell_sorting/<scene>_classes.csv` with counts and median features per class.

## Sample expectations

| Field | Expected |
|---|---|
| File format | Any BFS2-supported format |
| Magnification | 40x typical |
| Channels | Nuclear marker + ≥1 phenotype channels |
| Pre-tuned segmentation | Recommended — start from [40x spinning-disk](40x-spinning-disk-seg-track.md) or [fixed-cell IF](fixed-cell-immunostain.md) |

## Starter configuration

`configs/seg-cell-sorting-plugin.csv` includes:

- All segmentation + feature defaults from the fixed-cell recipe.
- `pp_plugins = cell_sorting`
- `cell_sorting_gates`: a JSON-encoded gate spec (edit the CSV to define your gates).
- `cell_sorting_class_names`: comma-separated names for the resulting classes.

## GUI walkthrough

1. **Load Data, Preprocess, Segment, Features** — same as the fixed-cell recipe.
2. **Plugins** — enable `cell_sorting`. Edit the gate JSON inline (see the example below).
3. **Save Parameters** and run via `bfs batch`.

Example gate spec (paste into the **Plugins** page's gate-spec field):

```json
[
  {"name": "high_marker", "expr": "marker_mean > 1500"},
  {"name": "mid_marker",  "expr": "marker_mean between 500 1500"},
  {"name": "low_marker",  "expr": "marker_mean <= 500"}
]
```

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/seg-cell-sorting-plugin.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,plugins,postprocess \
  --gpu
```

## Verification checklist

- [ ] `plugin_outputs/cell_sorting/*_classes.tif` exists and is the same shape as your segmentation mask.
- [ ] `plugin_outputs/cell_sorting/*_classes.csv` lists every class name from the gate spec, with non-zero counts where biologically expected.
- [ ] Sum of class counts matches the total cell count in `features/*.parquet` (no cells lost or double-counted).
- [ ] Median feature values per class match expectation (e.g. `high_marker`'s median `marker_mean` is well above the gate threshold).

## Common pitfalls

- **Gate expression syntax** — the plugin uses a small DSL, not raw Python. Run `bfs params --search cell_sorting` for the supported operators.
- **Forgetting a default class** — gates are evaluated top-to-bottom; cells that match no gate fall into `unclassified`. Always include a catch-all gate or accept the unclassified bin.
- **Marker thresholds drifting between batches** — gate values are absolute; for batch comparability, normalize first or define gates relative to per-scene controls.

## Next steps

- For tracking-aware sorting (e.g. classify dividing vs non-dividing cells), pair this with the [mitotic classification recipe](mitotic-classification.md).
