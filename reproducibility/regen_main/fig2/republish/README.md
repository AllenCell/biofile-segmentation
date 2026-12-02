# Figure 2 (+ S2, S3) republish run

This folder holds the regeneration of record for Figure 2 of the BFS paper. It covers 400 nuclear masks: 50 scenes x 4
fine-tuned models x raw/restored input. The 50 references are the 50 restored-cpdino masks among them. The run uses BFS main + #857
(`/home/derekt/bfs_wt/roi-optout`, b93568b15) with `seg_roi_extend_dim_edges=False` and TensorRT 11 engines. Every
other setting comes from the published run. Why the masks change, and what main reproduces, is in
`/home/derekt/bfs_wt/reprodoc/reproducibility/regen_main/fig2/RESULTS.md`.

## Files

| path | what |
|---|---|
| `../jobs/fig2.jobs` | 400 jobs (TSV: priority, case_id, model, input, est_minutes, est_gpu_gb, done_file, command) |
| `cases.csv` | one row per case: published mask, params CSV, input, checkpoint (+ sha256, size, mtime), priority |
| `params_check.csv` | per case, how the params the runner passes differ from the pinned `paper_params` CSV |
| `roi_census.csv`, `roi_census.log` | the published ROI box of every (scene, input) and the box #825 would grow it to (9 of 92 change) |
| `engines_SHA256SUMS_at_copy.txt` | the shared engine folder `../engines/` when the plans were placed |
| `<case_id>/` | `nuclei.tif`, `result.json` (receipt), `processing_parameters.csv`, `run.log`, `DONE` (written last) |
| `scripts/regen_case.py` | the case runner (mirrors `run_nuclear_benchmark.run`; see its docstring) |
| `scripts/make_jobs.py` | writes `cases.csv`, `params_check.csv` and the job list; `python3 -I make_jobs.py` |
| `scripts/roi_census.py` | the CPU ROI census |
| `assemble.sh`, `scripts/assemble_fig2.py` | after all jobs: check, re-score, stage, change report |

## Running a case by hand

Take the `command` column of a line and run it with one GPU visible, e.g.
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bash -c "<command>"`. Each case reads its inputs, checkpoint and
the published receipt from F: read-only. It loads the plan for its model from
`../engines/<checkpoint>/trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120/`. If no plan is there, it builds one under an
flock on `../engines/<checkpoint>/.build.lock`, replaying the timing cache if one is present. The receipt records
whether the plan was loaded or built, and its sha256.

Every receipt proves the setting reached the ROI detector. `roi_calls[].extend_dim_edges` is the value
`detect_roi_smart` received, `roi_calls[].box` is the box it returned, and `box_if_extended` is the box #825's growth
would have given. `eval_input_identical_to_published` compares the volume handed to Cellpose with the published
receipt.

## Validation (2026-10-27)

`F2-L-S02_cpsam_restored`, a case whose ROI #825 changes, was run on GPU 1:

- `detect_roi_smart(extend_dim_edges=False)` returned `(0, 81, 40, 337, 39, 333)`, the published box. With the growth
  on, the box would be `(0, 81, 0, 337, 39, 342)`.
- The eval input `[81, 297, 294]` has the same sha256 as the published one.
- The engine was loaded (`d8400d0a...`), not built.
- The mask has 110 objects (published: 110) and 0.65% of foreground voxels differ up to relabelling.
- A repeat (`F2-L-S02_cpsam_restored/_determinism_r2/`) was file-identical.

The assembly ignores `_determinism_r2/`.

## Assembly

```bash
bash /mnt/d/BFS_repro_main_20261027/republish/fig2/assemble.sh            # after all 400 DONE files exist
bash /mnt/d/BFS_repro_main_20261027/republish/fig2/assemble.sh --partial  # test: published masks stand in for missing cases
```

**Requirements:**

- CPU only; about 10 min with 8 workers.
- The figures repo checkout `FIGREPO` at 958e372ae9, default `/home/derekt/bfs_wt/figrep_fig2`. Its `.venv` is
  called directly, and the script refuses a checkout with local changes. Nothing is written into it.
- The published study `F:\BFS_final_figures_20260921`, read-only: `study.json`, the published scoring receipts, and
  the raw images used for CNR.

**What it does:**

1. `prepare`: checks every case. For each one it checks DONE, the mask sha256, shape and eval kwargs, the engine, and
   that `extend_dim_edges` was False with a box equal to the published one. It also checks that all cases of a model
   used one plan, and hashes the 100 inputs once. It then writes `assembly/collected.csv`, a shadow study root
   `assembly/study_root/` (receipts point at the republished masks), and `assembly/s3_manifest.json`.
2. Re-scores with the figures repo's `scripts/score_figure2_reference_options.py` into `assembly/scoring/`.
3. `stage`: writes `stage/figure2_reference_options_2026-09-23/matched_cpdino/` and `stage/figure2_matched/`,
   laid out like the figures repo's `data/` folders, plus `stage/SHA256SUMS`.
   - The E/F sections are re-selected by the published rule, the label nearest the fixed field location, on the
     regenerated reference.
   - The renderer's own checks are re-run: `load_scores`, `verify_image_identity`, the asset sha256 values, and the
     S2 manifest's score-table sha256.
4. `report`: writes `change_report.csv` with every number Figure 2 and S2 draw or print, published vs republished:
   - the AP curves;
   - the depth and CNR bins, with whether each bin is drawn (n >= 30) before and after;
   - the depth-band companion;
   - the model summary;
   - the retained-reference totals;
   - the section coordinates, image limits and mask sha256 values for E/F and S2;
   - the legend constants.

To publish, copy `stage/<dataset>/` over `data/<dataset>/` in a figures-repo branch, then run
`bfs-figures figure-2` and `bfs-figures supp-figure-2`.

## Figure S3 is not assembled

S3 scores the 64 masks of 8 stacks (F2-H-S00, S05, S17, S24; F2-L-S05, S11, S14, S21) against image edges. Five steps
are needed, and none of them is a re-scoring of saved metrics:

1. GPU per-object metrics, run twice (restored image, and raw masks on the raw image):
   ```bash
   cd /mnt/f/seg_boundary_alignment_score/optimized   # read-only; writes only to OUT
   PYTHONPATH=$PWD python run_matched_benchmark.py <assembly/s3_manifest.json> <OUT>/restored_image --gpu --dtype float32
   PYTHONPATH=$PWD python run_matched_benchmark.py <assembly/s3_manifest.json> <OUT>/raw_image --gpu --dtype float32 --image raw --inputs raw
   ```
   The default `--search-um 1.5` is the published v4 offset rule.
2. The shape table (`bfs-figures boundary-alignment-shape`).
3. The +/-1/+/-2 px edge ceiling (`scripts/boundary_alignment_shift_ceiling.py`; 256 more metric runs).
4. The reduction (`boundary_alignment.scored_objects` / `curves` / `summary`). Its F: roots are module constants, so
   they must be pointed at the new folders (as `reproducibility/fig2_h2b/verification/s3/rereduce.py` does, plus the
   roots).
5. **An author decision.** The 26 hand-reviewed debris exclusions (`excluded_objects.csv`) name *published* reference
   label ids, and the regenerated references are relabelled. The exclusions must be mapped to the new labels, for
   example by best IoU, or re-reviewed.

`assembly/s3_manifest.json` (written by `prepare`) is the input for step 1.
