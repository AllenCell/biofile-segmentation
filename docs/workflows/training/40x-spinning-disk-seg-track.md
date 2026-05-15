---
modality: spinning-disk confocal
magnification: 40x
dimensions: 3D + time
channels:
  - H2B (nuclei)
  - Membrane (optional)
sample_type: live cells
expected_runtime: M
gpu_required: true
outcome: |
  Segment nuclei in a 40x spinning-disk confocal time series and produce per-track feature tables ready for downstream analysis.
---

# 40x 3D spinning-disk confocal — segmentation and tracking

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/40x-spinning-disk-seg-track.html) · [training board](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/40x-spinning-disk-seg-track/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A modality-specific recipe for the workhorse spinning-disk confocal acquisition: live cells, multiple channels, isotropic-ish XY, mild Z anisotropy, ~5–10 timepoints per minute. Everything below assumes you've completed the generic [GUI to Headless Batch](../gui-to-batch.md) walkthrough at least once.

## What this recipe gives you

A 3D nuclei mask per timepoint, a per-track feature table with morphology and intensity, and a tracked overlay you can drop into napari for QC.

## Sample expectations

| Field | Expected |
|---|---|
| File format | ND2 (Nikon) or CZI (Zeiss spinning-disk) |
| Voxel size | 0.27 µm XY × 0.5 µm Z (typical) |
| Channels | At least one nuclear channel (e.g. H2B-mCherry, SiR-DNA); membrane optional |
| Timepoints | 30–500 frames |
| File naming | `<experiment>_<scene>_<TS>.nd2` or one ND2 with multiple positions |

## Starter configuration

A pre-tuned `processing_parameters.csv` is bundled at `configs/40x-spinning-disk-seg-track.csv`. Key values that distinguish this recipe:

- `seg_diameter = 28` — typical nucleus diameter at 40x in voxels.
- `track_search_radius = 50` — pixels; tuned for live-cell migration speeds at 5 fpm.
- `track_method = hybrid` — overlap when objects don't move far, Hungarian when they do.
- Cellpose `cpsam` model with `flow_threshold = 0.4`, `cellprob_threshold = 0.0`.

## GUI walkthrough

1. **Load Data** — point at your ND2/CZI, select the nuclear channel, set voxel sizes, choose a tight ROI for tuning.
2. **Preprocess** — enable black-reference subtraction; leave z-attenuation off unless you see depth-dependent dimming.
3. **Segment** — load the bundled CSV, accept the defaults, run on the cropped ROI, inspect the QC overlay.
4. **Features** — pick the nuclear channel + any other channels you want intensity stats for.
5. **Track** — defaults from the CSV are tuned; bump `track_search_radius` if cells move > 50 px between frames.
6. **Save Parameters** and run the full timecourse via `bfs batch`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/40x-spinning-disk-seg-track.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,track \
  --gpu
```

## Verification checklist

- [ ] Mask volume per timepoint exists under `segmented/Raw_Crop_3d_flows/` and opens in napari.
- [ ] `track_id` column populated in `tracked/*_tracks.parquet` with > 50% of objects assigned a track.
- [ ] Median nucleus volume in the feature table is within 1.5× of your expected biology.
- [ ] No more than 5% of timepoints log a `merge_detected` warning in the per-stage manifest.
- [ ] `manifests/` contains one yaml per scene with the CSV's config_hash matching the bundled CSV's.

## Common pitfalls

- **Spinning artefacts in the first few Z slices** — crop them out via the 3D bounding box on the Load Data page rather than re-tuning preprocessing.
- **Drift between frames** — turn on registration in postprocessing, or pre-register with your usual tool before pointing BFS2 at the data.
- **Bright debris** — adjust `seg_min_size` upward (200–400 voxels) before retraining a model.

## Next steps

- For mitosis-aware tracking, follow up with the [mitotic classification recipe](mitotic-classification.md).
- For label-free spinning-disk acquisitions, switch to [Zeiss 20x label-free](zeiss-20x-labelfree-epithelium.md).
