---
modality: fixed-cell immunofluorescence
magnification: 40x
dimensions: 3D
channels:
  - DAPI (nuclei)
  - 1-3 antibody channels
sample_type: fixed coverslips / 96-well plates
expected_runtime: S
gpu_required: true
outcome: |
  Segment nuclei in a fixed-cell IF stack and produce intensity statistics per cell across every antibody channel — no time, no tracking.
---

# 3D fixed-cell immunostain analysis

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/fixed-cell-immunostain.html) · [training board](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/fixed-cell-immunostain/> after the next deploy.
<!-- bfs:md-only-banner-end -->

The simplest BFS2 recipe: one timepoint, one ROI, multiple fluorescent channels. Because there's no time component, this skips tracking entirely and runs preprocess → segment → features → postprocess.

## What this recipe gives you

A per-cell feature table with morphology, integrated intensity, mean intensity, and standard deviation per antibody channel — directly useful for ratio plots, gating, and clustering.

## Sample expectations

| Field | Expected |
|---|---|
| File format | ND2 / CZI / OME-TIFF |
| Voxel size | 0.27 µm XY × 0.5 µm Z (40x typical) |
| Channels | DAPI in channel 0; 1–3 antibody channels |
| Sample | Fixed PFA, mounted, imaged once |

## Starter configuration

`configs/fixed-cell-immunostain.csv`:

- `seg_run_nuclei = True` (DAPI as input)
- `cp_enable_intensity = True`, `cp_enable_shape = True`, `cp_enable_texture = True` — texture matters for IF (foci, puncta).
- `track_*` parameters omitted; the `--stages` flag in the CLI line skips tracking.

## GUI walkthrough

1. **Load Data** — pick the file; set DAPI as channel 0; voxel sizes from your scope.
2. **Preprocess** — black-reference subtraction on (helpful for IF), z-attenuation off (single timepoint, less risk of bleaching artefacts).
3. **Segment** — run on DAPI; defaults from the CSV are tuned for fixed cells.
4. **Features** — select all relevant channels; turn texture on.
5. **Save Parameters** and run via `bfs batch` with `--stages preprocess,segment,features,postprocess`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/fixed-cell-immunostain.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,postprocess \
  --gpu
```

## Verification checklist

- [ ] `features/*_features.parquet` has one row per cell with intensity columns for each antibody channel.
- [ ] DAPI integrated intensity correlates with nuclear volume (sanity check: scatter `dapi_integrated` vs `volume` and confirm ~linear).
- [ ] No `track_*` outputs were written (proves you correctly skipped tracking).
- [ ] Feature counts match expectations for your wells (~few hundred to few thousand per FOV at 40x).

## Common pitfalls

- **Antibody channel bleed-through** — verify with single-stain controls before trusting per-channel intensity numbers.
- **Out-of-focus stacks** — fixed-cell focus is set once; reject stacks where the median plane sharpness is below a hand-picked threshold.
- **Confluent monolayers** — DAPI segmentation can over-merge in confluent epithelia. Bump `seg_min_size` and turn on `seg_enable_merged`.

## Next steps

- For phenotype-driven sorting on the resulting features, follow the [3D segmentation and cell sorting plugin](seg-cell-sorting-plugin.md).
- For multi-well screens, switch the file list CSV to one row per well and run `bfs batch` against all wells in parallel.
