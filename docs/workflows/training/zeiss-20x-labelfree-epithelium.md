---
modality: label-free brightfield / DIC
magnification: 20x
dimensions: 3D
channels:
  - Brightfield (label-free input)
  - Predicted nuclei (label-free output)
sample_type: epithelial monolayer / multilayer
expected_runtime: M
gpu_required: true
outcome: |
  Run the label-free predictor against a Zeiss 20x brightfield acquisition, segment the predicted nuclei, count cells, and produce a 3D epithelium thickness map via the bundled postprocess plugin.
---

# Zeiss 20x label-free — segmentation, cell count, 3D epithelium thickness

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/zeiss-20x-labelfree-epithelium.html) · [training board](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/zeiss-20x-labelfree-epithelium/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A workflow for label-free 3D acquisitions on a Zeiss 20x objective: predict fluorescent-equivalent nuclei from brightfield, segment the prediction, count, then run the [epithelium-thickness plugin](../../PLUGINS.md) for tissue-scale geometry.

## What this recipe gives you

- A predicted nuclear-channel volume per scene (`preprocessed/Raw_Crop/<scene>_pred_nuclei.tif`).
- A 3D mask + per-cell feature table from the predicted volume.
- A scalar epithelium thickness map and a CSV of per-position thickness statistics produced by the plugin.

## Sample expectations

| Field | Expected |
|---|---|
| File format | CZI (Zeiss native) preferred; OME-TIFF accepted |
| Voxel size | 0.46 µm XY × 1.0 µm Z (typical for 20x air) |
| Channels | One brightfield channel; no fluorescence required |
| Sample geometry | Continuous epithelium (monolayer or stratified) |

## Starter configuration

`configs/zeiss-20x-labelfree-epithelium.csv` enables:

- `label_free_enabled = True` with the bundled label-free model.
- `seg_diameter = 22` — nuclei look smaller at 20x.
- `pp_plugins = epithelium_thickness` and the plugin's required parameters.

## GUI walkthrough

1. **Load Data** — pick the CZI, set voxel sizes, select the brightfield channel as input.
2. **Preprocess** — turn on label-free; black-reference and z-attenuation off (label-free predictor handles those internally).
3. **Segment** — run on the predicted nuclei channel; verify counts on a small ROI.
4. **Features** — pick the predicted channel + brightfield (intensity in BF reflects density).
5. **Plugins** — enable `epithelium_thickness`, set `thickness_xy_grid_um = 5`, run.
6. **Save Parameters** and run the rest of the dataset via `bfs batch`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/zeiss-20x-labelfree-epithelium.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,plugins,postprocess \
  --gpu
```

## Verification checklist

- [ ] `preprocessed/Raw_Crop/*_pred_nuclei.tif` exists per scene.
- [ ] Predicted-nuclei mean intensity is non-flat (label-free predictor produced a real prediction, not a constant).
- [ ] Per-scene cell counts are within the same order of magnitude as your expected biology.
- [ ] Plugin output `<project>/plugin_outputs/epithelium_thickness/<scene>.csv` exists.
- [ ] Median thickness in the plugin CSV is within ±20% of the value you expect from a quick manual measurement.

## Common pitfalls

- **Out-of-focus stacks** — label-free models are sensitive to the focus quality of the brightfield; reject stacks with broad PSF before predicting.
- **Bubbles or debris in the well** — they fool the label-free predictor into predicting nuclei. Crop the ROI to the tissue.
- **Curved sample surface** — the thickness plugin assumes a near-flat XY footprint; for spheroids, switch to the [spheroid thickness plugin](../../plugins/spheroid_thickness_metrics.md).

## Next steps

- For organoid / spheroid samples, see [`spheroid_thickness_metrics`](../../plugins/spheroid_thickness_metrics.md).
- To verify on a fluorescent ground-truth acquisition, point the same recipe at a co-acquired DAPI stack and compare counts.
