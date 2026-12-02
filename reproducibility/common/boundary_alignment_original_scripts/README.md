# Boundary-alignment edge-metric scripts (Figures S3 and S5)

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

Read-only copies of `F:\seg_boundary_alignment_score\optimized\`, which is not under version control. They
computed the published S3/S5 per-object edge metrics; `SHA256SUMS` maps each copy to its original. The figures
repo reduces their output (`boundary_alignment.main`) and computes the edge ceiling
(`scripts/boundary_alignment_shift_ceiling.py`, which imports `boundary_alignment_metric.py` from this folder's
original location).

| File | Role |
|---|---|
| `boundary_alignment_metric.py` | The metric: restored-image Meijering ridge map (σ 1–3, GPU in Y-slabs), normal offsets, edge fraction, alignment, shape. Provenance of the published and regenerated S3/S5 tables records its sha256 `414be59f…`. |
| `boundary_alignment_metric.diff` | Diff from the earlier copy `F:\seg_boundary_alignment_score\fig2\fig2\boundary_alignment_metric.py` to this one: per-object bounding boxes and the normal-offset (nearest-edge) and ridge-fraction measurement. |
| `run_matched_benchmark.py` | Per-stack driver over `manifest.json` (GPU, CuPy). |
| `run_jobs_v3.sh`, `run_offsets_v4.sh`, `rerun_offsets_after.sh`, `run_workers.sh` | The 2026-09-28 job launchers (v3 metrics, v4 offsets), run from this folder with `PYTHONPATH` set to it. |
| `test_normal_offset_synthetic.py`, `test_window_invariance.py` | Synthetic checks of the offset search. |
| `manifest.json`, `manifest_preharmonization.json` | The published runs' stack lists: reference and prediction mask paths per stack. |

Not copied: `boundary_alignment_metric_v2_strongest_peak.py.bak` (superseded selector),
`draft_supp_alignment_figure.py` (draft plot) and `bead_volume_validation.*` (a different study).

The regeneration on BFS main `defadd9e6` masks (2026-10-30) ran the same metric with manifests repointed to the
regenerated masks; its tools are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5`.
