---
modality: lattice light sheet
magnification: detection objective varies (typ. 25x or 40x)
dimensions: 3D + time
channels:
  - H2B / SiR-DNA (nuclei)
  - Optional second fluorescent channel
sample_type: live cells, often anisotropic in Z
expected_runtime: L
gpu_required: true
outcome: |
  Segment nuclei in deskewed lattice-light-sheet volumes and track them across rapid timepoints with anisotropy-aware parameters.
---

# Lattice light sheet — segmentation and tracking

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/lls-seg-track.html) · [training board](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/lls-seg-track/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A recipe for LLS data after deskewing/deconvolution. LLS volumes are typically larger and more Z-anisotropic than confocal, so the segmentation and tracking parameters need to be different from the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md).

## What this recipe gives you

3D nuclear masks per timepoint with anisotropy-aware diameters, plus tracks linked using a search radius scaled to the LLS volume's voxel geometry.

## Sample expectations

| Field | Expected |
|---|---|
| File format | OME-TIFF or BDV/HDF5 |
| Voxel size | 0.10–0.13 µm XY × 0.20–0.30 µm Z (deskewed) |
| Pre-processing | Already deskewed and (ideally) deconvolved |
| Frame interval | sub-second to seconds |

## Starter configuration

`configs/lls-seg-track.csv`:

- `seg_diameter = (45, 45, 22)` — anisotropic diameter tuple (XY, XY, Z). Cellpose 4 supports tuples; the bundled CSV opts in.
- `seg_anisotropy = 2.3` — Z-spacing multiplier for the segmentation backend.
- `track_search_radius = 30` — smaller because LLS samples often image slower-moving cells.
- `track_anisotropy = 2.3` — propagated into tracking distance computation.

## GUI walkthrough

1. **Load Data** — pick the deskewed OME-TIFF; double-check voxel sizes (LLS metadata is often missing or wrong).
2. **Preprocess** — disable black-reference and z-attenuation; LLS reconstructions don't benefit.
3. **Segment** — load the CSV; verify the anisotropy-aware diameter tuple is honored on a small ROI.
4. **Features** — start with intensity + shape; texture is heavy on the larger LLS volumes.
5. **Track** — confirm `track_anisotropy` is set; otherwise tracks will favour XY over Z links spuriously.
6. **Save Parameters** and run via `bfs batch`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/lls-seg-track.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,track \
  --gpu
```

## Verification checklist

- [ ] Segmentation respects anisotropy (manually inspect XY vs ZX projections of one mask — both should look reasonable, not stretched).
- [ ] At least 70% of detected objects assigned a `track_id`.
- [ ] Z-coordinate displacement per frame in the tracks table is < 3 µm for live mammalian cells (sanity check against biology).
- [ ] `manifests/` records `seg_anisotropy` and `track_anisotropy` matching the CSV.

## Common pitfalls

- **Voxel sizes from BDV/HDF5 are unreliable** — always confirm against the imaging metadata sheet before running.
- **Deconvolution artefacts at the edge of the volume** — crop with the 3D bounding box on the Load Data page; otherwise the segmenter chases noise.
- **Cellpose tuple support** — older Cellpose 4 builds may not accept the diameter tuple. Check by running `bfs params --search seg_diameter` and looking at the loader's `tuple-supported` flag in the output.

## Next steps

- For LLS organelle / structure data, switch to the [Nellie-based](../../nellie_structure_tuning.md) tuning guide.
