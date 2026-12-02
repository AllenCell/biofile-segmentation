# Notes on this record (added 2026-11-17)

`README.md`, `assemble.sh` and the other files `SHA256SUMS` lists are kept byte for byte as the record of the
run; these notes say where its inputs are now and what reproduces it.

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Historical record (2026-11-17).** `assemble.sh` here is how the republished Figure 2 / S2 data were first
> assembled, on the author's workstation, against the earlier private figures repository at `958e372` (not in
> AllenCell/bfs2-paper-figures) and workstation folders; it is kept byte for byte (`SHA256SUMS`) as the record of that
> run and is not a reproduction route. The clean figures repository at `FIGREPO_COMMIT` rebuilds Figure 2 from its
> committed tables (`uv run python scripts/rebuild.py`). Its `scripts/rebuild_from_vast.py` re-derives from
> VAST only the tables `--list` names, none of them a Figure 2 table; the archived Figure 2 republish outputs
> (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig2`)
> feed its `boundary_alignment` and `figure4_overlays` tables. The Figure 2 tiers are in
> [fig2_h2b](../../../fig2_h2b/README.md#regenerate-three-tiers) and [QUICKSTART.md](../../../QUICKSTART.md#3-every-display-item-three-tiers).

- The published study `F:\BFS_final_figures_20260921` named under *Needs* is archived at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921` (its `study.json`, scoring receipts and the raw images used for CNR).
