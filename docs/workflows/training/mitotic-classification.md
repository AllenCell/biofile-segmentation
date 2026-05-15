---
modality: time-lapse with classifier
magnification: 40x or 60x
dimensions: 3D + time
channels:
  - H2B (nuclei)
  - PCNA or Cyclin (optional cell-cycle marker)
sample_type: live cells with mitotic events
expected_runtime: L
gpu_required: true
outcome: |
  Identify mitotic events frame-by-frame from a tracked nuclei timecourse, producing per-cell mitosis labels and divided-pair metadata.
---

# Cell mitotic classification

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/mitotic-classification.html) · [training board](https://htmlpreview.github.io/?https://github.com/AllenCell/biofile-segmentation/blob/main/docs/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/mitotic-classification/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A recipe layered on top of [40x spinning-disk segmentation and tracking](40x-spinning-disk-seg-track.md): once you have tracks, classify each nucleus per frame as `interphase` / `prophase` / `metaphase` / `anaphase` / `telophase` and stitch parent–daughter relationships.

## What this recipe gives you

A per-track-per-frame classification table (`classification/<scene>_predictions.parquet`) with mitotic stage labels, and an updated `tracked/*_tracks.parquet` with `parent_track_id` populated where divisions were detected.

## Sample expectations

| Field | Expected |
|---|---|
| File format | ND2 / CZI / OME-TIFF |
| Frame interval | ≤ 5 minutes (mitosis is fast) |
| Channels | H2B is required; an optional cycle-phase channel improves accuracy |
| Pre-tuned segmentation | yes — run [40x-spinning-disk-seg-track](40x-spinning-disk-seg-track.md) first |

## Starter configuration

`configs/mitotic-classification.csv` extends the 40x spinning-disk CSV with the classifier turned on:

- `class_enabled = True`
- `class_model = mitotic_v3` (placeholder name — replace with your fine-tuned model path)
- `class_features = morphology,intensity,texture` (texture matters for chromosome condensation)
- `track_split_on_mitosis = True` — tracker emits parent/daughter links instead of dropping the dividing track.

## GUI walkthrough

1. **Load Data, Preprocess, Segment, Features, Track** — same as the 40x recipe.
2. **Classify** — load the CSV; pick your model file; verify the predicted-class distribution looks plausible on a small ROI before scaling up.
3. **Track (re-run)** — re-run with `track_split_on_mitosis=True` so the tracker uses the classification output to seed splits.
4. **Save Parameters** — archive the merged config; run via `bfs batch`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/mitotic-classification.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --stages preprocess,segment,features,classify,track,postprocess \
  --gpu
```

## Verification checklist

- [ ] `classification/*_predictions.parquet` exists and has one row per (track, frame).
- [ ] Predicted-class distribution matches expectation (typically <5% mitotic at any given frame for asynchronous cultures).
- [ ] `tracked/*_tracks.parquet` has `parent_track_id` populated for at least the obvious dividing cells in your sample.
- [ ] No more than 1% of frames log `class_low_confidence` warnings.

## Common pitfalls

- **Confusing apoptosis with metaphase** — apoptotic nuclei can also condense; if your sample has apoptosis, add a fluorescent apoptosis marker or hand-curate.
- **Classifier model mismatch** — the bundled model name is a placeholder; train one against your actual chromatin marker and exposure.
- **Frame interval too long** — at >5 min/frame, you'll miss anaphase entirely; adjust the imaging protocol if the daughter assignments look sparse.

## Next steps

- For fixed-cell mitotic indexing without time, use [3D fixed-cell immunostain analysis](fixed-cell-immunostain.md) and gate on a phospho-histone-H3 marker.
