# Figure 6: preprocessing, division calling and lineage reconstruction in a mouse organoid — v9_main_lag1

The final Figure 6: the 2 × 2 raw/denoised × BFS/HOCT comparison on the fine-tuned segmentation, every main panel scored against the gold annotation. Design, references, scoring rules and every result are in `captions.md`; build-stopping validations in `checks.md`.

- Main figure: `figure/fig.pdf`, `.svg`, `.png`; caption `figure6_caption.md`.
- Gold scores: `data/goldmask_summary.csv`, `data/goldmask_per_frame.csv`, `data/gold_divisions.csv`, `data/gold_division_calls.csv`, `data/gold_division_windows.csv`, `data/founder_reviewed.csv`, `data/gold_ctc.csv`, `data/gold_founders.csv`; the gold lineage `data/gold_lineage_summary.csv`, `data/gold_lineage_flags.csv`, `data/gold_trees.csv`; short tracks by window `data/stability_short_windows.csv`.
- Supplementary (curated reference): `figure/comparison_table.pdf` and `data/comparison.csv`; founder snapshots `figure/founder_accuracy.pdf` and `data/founder_accuracy_evaluable.csv`; full trees `figure/full_lineages.pdf`.
- Inputs and their sha256: `data/source_manifest.csv`, `data/gold_inputs.csv`, `data/gold_mask_inputs.csv`; code versions `data/source_code_versions.csv`; analysis code `data/code_manifest.csv`.

Main figure dimensions are 180 × 320 mm; Arial text is 7 pt, tick labels 6 pt, axes 0.5 pt, PDF/SVG vector output and PNG 300 dpi.

## Rebuild

    CUDA_VISIBLE_DEVICES= /home/derekt/miniforge3/envs/bfs2-trt11/bin/python figure_preprocessing_ablation/v9_main_lag1/run_all.py

The runner creates the next unused vN and rebuilds from live sources: input checks, centroid and mask extraction, gold and curated-reference scoring, B7 reproduction, determinism and rendering. The four arms come from `sweeps/finetune/regen_main_lag1/fig6_ft_dn`, `sweeps/finetune/regen_main_lag1/fig6_ft_raw`, `sweeps/finetune/regen_main_lag1/hoct_ft_dn`, `sweeps/finetune/regen_main_lag1/hoct_ft_raw`, each made from the raw OME-Zarr as described in BFS `reproducibility/fig6_liberali/README.md`. Source images on F: and the run outputs are read-only here.
