# Membrane boundary annotation in napari

`bfs review-membranes` opens a portable package of raw/restored images and
corresponding cell masks. Annotate the anatomical membrane **once**. The shared
points can subsequently compare raw/restored masks and both models. This tool
does not merge masks, change segmentation, or certify an automatic boundary metric.

## Try the example

Copy `examples/membrane_review/` to a writable folder, then run:

```bash
bfs review-membranes /path/to/copy/manifest.json --validate
bfs review-membranes /path/to/copy/manifest.json
```

The example is synthetic, with two review cells and 24 guides per cell. It is
only a tutorial. Napari/Qt are required for the viewer, but not `--validate`.
To resume an existing sheet:

```bash
bfs review-membranes manifest.json --annotations-file ANNOTATE_PERIMETERS.csv
```

## Review

Click the centre of the visible membrane band. Each click selects the nearest
angular guide but retains your exact coordinate; it is never snapped to a mask.
One point is saved per guide. A later click near that guide replaces that point.
Unreviewed, ambiguous and invisible boundaries remain distinct outcomes, not
zero-distance observations. Model outlines start hidden to reduce anchoring.

| Shortcut | Action |
| --- | --- |
| N / Shift+N | Next / previous guide |
| Alt+N / Alt+Shift+N | Next / previous cell |
| F2 | Raw / restored image |
| F3 | Show / hide model outlines |
| F4 | CPSAM / cpdino outlines |
| F5 | Selected cell / all neighboring labels |
| F6 / F7 | Ambiguous / no visible boundary |
| F8 | Return to the target XY plane |
| F9 | Cycle XY, XZ, YZ |
| Alt+Delete | Clear current point |

Use the cell selector to jump to a position. Notes and confidence are optional.
All changes save atomically to CSV; a first-save backup is retained. If another
program edits the CSV while it is open, the reviewer refuses to overwrite it.
Close and reopen the review to load the external changes. Image/mask files are
read-only. The CSV records global ZYX voxels, physical coordinates, ROI origin,
spacing and whether model outlines were exposed. Fractional coordinates do not
imply optical resolution finer than the microscope PSF.

## Prepare a package for your data

Follow `examples/membrane_review/manifest.json`. Each case names a relative,
losslessly compressed NPZ crop and its SHA-256 checksum. The crop must contain
co-registered ZYX arrays `raw`, `restored`, `reference`, `cpsam_raw`,
`cpsam_restored`, `cpdino_raw`, and `cpdino_restored`. The latter names are layer
identifiers for this two-model workflow. Record the actual checkpoints and
processing parameters in your source provenance; the viewer does not infer them.

Set `shape`, `spacing_um` in ZYX order, `origin_voxel`, `gt_label`, and each
`selected_labels` ID. Do not resample or relabel masks for the viewer. The helper
`bfs2.visualization.membrane_review_geometry.perimeter_cases(case, reference)`
creates 24 navigational rays from a reference interior point in the chosen
`anchor_voxel[0]` plane. Every ray needs a unique `case_id`, shared `plane_id`,
`angle_deg`, `centre_voxel`, `anchor_voxel`, `ray_end_voxel`, and unit physical
`direction_zyx`. Use `annotation_mode: shared` and `review_geometry: perimeter`.
`--validate` checks crop hashes and alignment and initializes an empty CSV.
Never initialize a new manifest over a completed CSV with different case IDs.

The displayed radial membrane CNR is exploratory: an oblique guide can bias it.
For quantitative analysis, estimate the local normal from the reviewed contour
and retain uncertainty/coverage outcomes. Aggregate correlated rays by cell and
stack; do not treat every click as an independent biological replicate.
