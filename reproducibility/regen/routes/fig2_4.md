# Figures 2–4, S2–S6, Tables S1–S2, graphical abstract, membrane perimeter review: the Beaker routes

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

[`fig2_4.yaml`](fig2_4.yaml) ports the republish run of record, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/`
(`/mnt/d/...` in WSL; [`../../regen_main/README.md`](../../regen_main/README.md#the-republish-run)), to Beaker on the
latest release (v2.40.0, image `derekt/bfs2-gpu-v2-40-0`). It is the biggest group: about 1,000 segmentation cases,
49 GPU edge-metric runs, and the CPU assembly, rescoring, staging and change reports of every figure in it.

- **GPU**: 12 routes in 3 chains, about 76 GPU hours on one L40S.
- **Uploads**: 186 GB in all. A chain holds at most 95 GB of the workspace storage at once.
- **CPU**: 4 `post` steps on the workstation, writing to VAST next to the delivered run folders.

Nothing here was submitted. The dry run is below ([What was checked](#what-was-checked)).

## What the published figures read, and which step reproduces it

These are the archive rows of this group (`archive_rows.tsv` rows 0–13; the figures repo's PR #17 data, merged as
`4955410`).

| Output of the run of record (`republish_v5\`) | Figures | Reproduced by |
|---|---|---|
| `fig2\<400 cases>\` (`nuclei.tif`, `result.json`, `run.log`, the parameters used) | Fig 2, S2, S3; Fig 4 reuses 200 | GPU: `fig2_rep_H_sam`, `fig2_rep_L_sam`, `fig2_rep_dino` |
| `fig2\assembly\`, `stage\`, `change_report.csv` | Fig 2, S2, Tables S1–S2 | post `fig2` (`fig2\assemble.sh`) |
| `fig3\<400 cases>\` (cell and nuclei masks, both also before harmonization) | Fig 3, 3E/F, S4, S5, perimeter review, GA; Fig 4 reuses 196 | GPU: `fig3_rep_H`, `fig3_rep_L_cpsam`, `fig3_rep_L_cpsam_v2`, `fig3_rep_L_dino` |
| `fig3\engines.json`, `fig3\assembly\`, `stage\`, `change_report.csv`, `change_summary.md` | Fig 3, 3E/F, S4, GA, Tables S1–S2 | the routes' pin step; post `fig3` (`fig3\assemble.sh`) |
| `fig4\fig4_*\` (48 lines, 404 masks), `assembly\final\`, `stage\`, `shared_masks.tsv` | Fig 4, 4G/H, S6, Table S2 | GPU: the four `fig4_rep_*` routes; post `fig4` (`fig4\assemble.sh`: `assemble.py`, `stage.py`, `build_figures.sh`) |
| `s3s5\matched_benchmark_results*\` (S3 A/B, S5 A/B/C, the S5 edge ceiling) | S3, S5, perimeter review | GPU: `fig2_rep_dino` (16 S3 runs), `fig3_rep_s5` (33 S5 runs) |
| `s3s5\matched_benchmark_tables\`, `matched_benchmark_results_shifts\F2-*` (H2B ceiling, CPU), `boundary_alignment_2026-10-15\`, `boundary_alignment_s5\`, `exclusion_remap_candidates.csv` | S3, S5 | post `fig3`: shape table, membrane-shell CNR, H2B edge ceiling, `prepare_s3s5.py`, `reduce.py 2`, `remap_s5_exclusions.py`, `reduce.py 3`, legend numbers |
| `s5_perimeter\v5_round1\`, `v5_round2\` and the review outputs | S5 page 3, perimeter review | post `fig3`: the figures repo's `rescore_perimeter_human_masks.py`, rounds 1 and 2 |
| Tables S1, S2 (`table_S1.csv`, `table_S2.csv`) and the graphical abstract | Tables S1–S2, GA | post `final`: `bfs-figures build-supp-tables`, `graphical-abstract` in an isolated copy of `4955410` with this run's staged data |
| Inputs: the 600 frozen stacks (row 9, 169.3 GB), the 6 local-only checkpoints (row 10) and the 2 on VAST, the published receipts and project.json files (row 11), the perimeter crops (rows 12–13) | — | uploaded by the routes (`--upload-tree`), every one of the 600 and all 8 checkpoints; the crops are read on the workstation by post `fig3` |
| TensorRT timing caches (row 7) | — | rebuilt on the L40S (a cluster GPU never reuses a workstation plan); each job records `republish_v5\engines_record\` (`weights.sha256`, `.timing`, `plans.tsv`) |

`make_lists.py` checks that the routes cover every case once: 400 + 400 Figure 2/3 cases and 48 Figure 4 lines. It
also checks that the upload lists hold all 600 frozen stacks (row 9) and the 6 local-only checkpoints (row 10); the
comparison against those rows is in [What was checked](#what-was-checked).

## The routes

Each route is one Beaker job running the run of record's own harness on its share of the cases, one at a time, in
the order its `cases/<route>.txt` lists them. A **chain** is the routes of one workspace run folder (`same_run_as`):

- its inputs are uploaded by the first route that needs them, and stay until the chain's last route is delivered
  and verified;
- each job starts from the chain's outputs so far (`out/project`) and its TensorRT plans (`/data/<run>/engines_cache`,
  in the run folder, never delivered), so every case of a chain loads the same plan for a checkpoint, as the run of
  record did.

| Route | Chain (`--run`) | Work | Upload (GB) | Workspace peak of the chain (GB) | Node scratch peak (GB) | GPU h |
|---|---|---|---:|---:|---:|---:|
| `fig2_rep_H_sam` | `fig2_rep` | 100 F2-H cases, cpsam and cpsam_v2 | 19.3 | | 3 | 8.6 |
| `fig2_rep_L_sam` | `fig2_rep` | 100 F2-L cases, cpsam and cpsam_v2 | 8.9 | | 3 | 3.6 |
| `fig2_rep_dino` | `fig2_rep` | 200 cases, cpdino and cpdino-vitb; 16 S3 edge-metric runs | 1.6 | 33 | 5 | 5.2 |
| `fig3_rep_H` | `fig3_rep` | builds the 5 engines; 200 F3-H cases | 22.8 | | 5 | 8.2 |
| `fig3_rep_L_cpsam` | `fig3_rep` | 50 F3-L cases, cpsam | 42.5 | | 6 | 6.5 |
| `fig3_rep_L_cpsam_v2` | `fig3_rep` | 50 F3-L cases, cpsam_v2 | 0.0 | | 7 | 6.4 |
| `fig3_rep_L_dino` | `fig3_rep` | 100 F3-L cases, cpdino and cpdino-vitb | 0.0 | | 8 | 7.4 |
| `fig3_rep_s5` | `fig3_rep` | 33 S5 runs: A, B, C on 8 stacks, the edge ceiling (F3-L-S18 split in two) | 0.0 | 72 | 8 | 5.0 |
| `fig4_rep_F2` | `fig4_rep` | the 20 F2 lines (100 masks) | 24.7 | | 4 | 7.4 |
| `fig4_rep_F3_dino` | `fig4_rep` | the 10 F3 cpdino lines and 4 F3-H-S10 cpdino corrections | 64.6 | | 5 | 7.3 |
| `fig4_rep_F3_sam_br` | `fig4_rep` | the 5 F3 cpsam black-reference lines | 1.2 | | 5 | 4.4 |
| `fig4_rep_F3_sam_atten` | `fig4_rep` | the 5 F3 cpsam BR + z-attenuation lines and 4 F3-H-S10 cpsam corrections | 0.0 | 95 | 6 | 5.5 |
| `s3_f2h05_h200` ([followups.yaml](followups.yaml)) | `s3_f2h05` | S3 A and B on F2-H-S05, on an H200 | 2.3 | 3 | 3 | 0.3 |
| `s5_s18_h200` ([followups.yaml](followups.yaml)) | `s5_s18` | S5 A, B and C on F3-L-S18, on an H200; post `fig3` | 5.4 | 6 | 6 | 0.3 |
| **Total** | | 1,000+ segmentation cases, 49 metric runs | **185.6** | **95 at most** | **8 at most** | **75.5** |

How these were estimated:

- **Uploads**: from `plan`; the dry run's figures are those of [`make_lists.py`](../jobs/fig2_4/make_lists.py).
- **Workspace peak**: a chain's inputs, plus its plans (about 2–2.6 GB), plus its delivered project (1.1, 4.0 and
  2.5 GB).
  - The largest, `fig4_rep` at 95 GB, fits beside the largest other route, `fig3_F3L_pre` (261 GB of inputs and
    about 125 GB out): 95 + 386 = 481 GB, against about 825 GB free.
  - Each route's job guard checks its own need plus 50 GB before it reads anything.
- **Node scratch**: the project so far, plus the plans. The inputs are read from `/data` in place. This is far
  below the ~239 GB free on the node.
- **GPU hours**: the run of record's job-hours per arm (`sched_log.tsv`, two jobs per GPU), times 0.75, plus about
  0.4 h per job for the image, the engines and the startup.
  - 0.75 is the 2-per-GPU sharing removed, times 1.45 for the L40S. The 1.45 is the ratio of the Beaker
    `fig3_cpsam_raw` validation run to the local republish.
  - These are estimates. Each route's `REGEN_REPORT.md` records the real time.

**The H200 follow-ups.** Two S3/S5 items run out of GPU memory on the L40S every time (S3 A and B on F2-H-S05:
cupy OutOfMemoryError; S5 A, B and C on F3-L-S18: the GPU Meijering Y-slab). The chains record them as failed items
and go on. [`followups.yaml`](followups.yaml) reruns them on `ai1/octo-hub-aws-h200` with the same harness and
arguments, each in its own run folder, on the delivered project of the chain's last route (`--project-dir
{local:fig2_rep_dino}` and `{local:fig3_rep_s5}`). Post `fig3` (the S3/S5 reduction and the perimeter rescores) is
`s5_s18_h200`'s post, so it runs once both are delivered; `post.py --followup` links a follow-up's stack folder
in place of the chain's only where the chain's item failed. Both planned as dry runs on 2026-12-01 against the
queue's archived deliveries, and post `fig3 --compare-only` with both follow-ups filled exactly the five failed
stack folders.

**Run them** (each chain in order, by its `after:`; `fig4_rep_F2` waits for both other chains and the follow-ups,
because the Figure 4 assembly scores 396 of their masks):

```bash
R="$BFS_REPRO_ENV_BASE/bin/python reproducibility/regen/regen.py"   # a Python with beaker-py
$R run --only fig2_rep_H_sam,fig2_rep_L_sam,fig2_rep_dino            # Figure 2, S2, S3 metrics; post fig2
$R run --only fig3_rep_H,fig3_rep_L_cpsam,fig3_rep_L_cpsam_v2,fig3_rep_L_dino,fig3_rep_s5
$R run --only s3_f2h05_h200,s5_s18_h200                                                    # post fig3
$R run --only fig4_rep_F2,fig4_rep_F3_dino,fig4_rep_F3_sam_br,fig4_rep_F3_sam_atten       # posts fig4, final
```

The queue reads `routes/*.yaml` from the checkout it runs in. The running queue
(`/home/derekt/bfs_wt/regen_queue`, detached at `065cb41c1`) does not hold this file until this branch is merged
into a checkout it reads.

## How a job runs the run of record's harness unchanged

The harnesses (`fig2/scripts/regen_case.py`, `fig3/tools/republish_case.py`, `fig4/bin/republish_worker.py` with the
published workers, `run_matched_benchmark.py`, `s3s5/shift_one.py`) are vendored byte for byte in
[`../jobs/fig2_4/v5/`](../jobs/fig2_4/v5/), with [`v5/SHA256SUMS`](../jobs/fig2_4/v5/SHA256SUMS) mapping every copy
to its original. They, their case tables, the published receipts and the published `project.json` files name
workstation paths: `/mnt/f/...`, `/mnt/c/...`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/...`, and `F:/...` through their own
`local()`. So:

1. **Uploads.** [`make_lists.py`](../jobs/fig2_4/make_lists.py) lists every file a route's cases read
   ([`lists/`](../jobs/fig2_4/lists/)). `beaker_run.py plan --upload-tree` (new, generic:
   [`../../common/BEAKER.md`](../../common/BEAKER.md)) uploads each to `inputs/tree<its path>`.
2. **Paths.** [`job.sh`](../jobs/fig2_4/job.sh) (`--script`) runs in a fresh container and links every uploaded
   file back at its workstation path.
   - `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/<fig>` is linked to the delivered `$PROJ/republish_v5/<fig>`.
   - `.../republish_v5/engines` is linked to the node's `$JOB/engines`.
   - The cases therefore write where they wrote on the workstation, and the delivered folder has the run of
     record's layout. `job.sh` refuses to run where `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027` or `/home/derekt/bfs_wt`
     exists, so it can never run on the workstation.
3. **Environment.** [`shim.py`](../jobs/fig2_4/shim.py) supplies what the workstation gave the harnesses. It is all
   of the following, and each change is to the environment, never to a harness line:
   - `TREE` = `/app`. The image has no git checkout, so the harnesses' tree check records the image's bfs2 source
     hash instead.
   - `GPU_SUB` = this GPU's engine folder name. The harnesses hard-code the workstation's RTX PRO 5000.
   - `cases_beaker.csv`: `regen_case.py` asserts the (size, mtime) that `make_jobs.py` recorded, and an upload has
     a new mtime. `fig2-prep` first re-hashes every input and checkpoint and refuses any whose sha256 is not the
     recorded one.
   - Figure 4's `engine_root/<sub>` links are recorded and removed, because a delivered folder holds no links.
4. **Engines.** Figure 3 builds its five engines (`build_engine_v5.py`) and pins them (`pin_engines_v5.py`)
   before its first case, as `jobs/fig3build.jobs` did. Figure 2 and Figure 4 build a missing plan in their first
   case, as on the workstation.
5. **Failures.** A failing item is recorded in `beaker/items_<route>.tsv` and `beaker/FAILED_ITEMS.tsv`, and the job
   goes on, so masks that did run are delivered. A Figure 3 case that fails its checks (ROI box, network input or
   kwargs not equal to the published receipt) writes no DONE, as on the workstation. The job fails only when every
   item of a stage failed, or when the setup fails (inputs not matching their sha256, an engine that does not
   build). The assemblies refuse a case without DONE.

**What differs from the run of record**, and is expected to:

- **Release.** v2.40.0 is not `defadd9e6`. `git diff defadd9e6 af631657c` changes 30 files under `bfs2/`,
  among them `segmentation/orchestrator.py`, `cellpose_wrapper.py` and `trt_compile.py`. The Figure 3 cases check
  the network inputs and the ROI box against the published receipts, so any change there shows as a failed check.
  The Figure 2 and Figure 4 receipts record the same comparisons (`eval_input_identical_to_published`).
- **Environment.** torch 2.15.0+cu134 and TensorRT 11.4.0.106 are the run of record's versions. numpy 2.5.4 and
  pandas 3.1.1 are newer; the edge metrics ran with numpy 2.4.6 and pandas 2.3.
- **Engines.** The plans are built on the L40S, so every mask differs slightly from the workstation's, as in every
  Beaker run so far ([`../../regen_main/beaker/README.md`](../../regen_main/beaker/README.md)).
- **One build per chain.** Each chain builds its own plans. The run of record shared one plan per checkpoint
  across Figures 2–4, but here Figure 4's 404 masks and the 396 Figure 2/3 masks it reuses come from different
  builds.
- **Cumulative deliveries.** Each route delivers its chain's project so far, so the earlier folders of a chain
  are subsets of the last one. VAST receives about 34 GB for 7.6 GB of distinct outputs. Only the last folder of
  each chain is needed.

## The post steps (workstation, CPU)

[`post.py`](../jobs/fig2_4/post.py) runs as the `post` of each chain's last route (for Figure 3's chain, of the
`s5_s18_h200` follow-up). It finds the other chains' deliveries in the regen state, and the follow-ups' in
`--followup`.

1. **Shadow folder.** It builds `<state>/post_work/fig2_4/republish_v5/`:
   - the vendored scripts and tables, with `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5` replaced by the shadow's
     path;
   - links to the delivered case and metric folders. These are only ever read, and every output goes to a real
     folder of the shadow.
2. **The run of record's CPU steps.** It runs them in that folder, as listed in the table above. The steps that
   need a figures checkout run in `git archive` copies of `FIGREPO_COMMIT` (the run of record used `958e372`,
   `46fbc96^`, `fd8cf8d` and `4955410`, which the public repository's history does not hold), with this run's
   staged data in their `data/`. The Figure 4 steps use the run of record's own copy of `958e372`, archived with
   it. Nothing is written into a checkout.
   - **Assemblies adapted to the public repository.** The vendored Figure 2 and 3 assemblies were written against
     the private `958e372` checkout. `post.py` (`adapted()`) patches only the shadow copies, in five places:
     - It accepts both forms of the Figure 3 scorer's `score_scene` call.
     - It copies the Figure 3 README only if one is present.
     - Published tables that the public repository does not carry (Figure 2: `model_summary`; Figure 3:
       `cell_by_nuclei_expand_cnr_depth_facets`, `model_summary` and `ap_per_stack`) each get one row marked
       `not compared: not in the figures repository`. No figure draws them.
     - The same mark replaces the comparison with `docs/current-manuscript-evidence.json`, which only repeats
       legend numbers the report already compares.
     - Each patch stops the post if its anchor text is not found exactly once.
   - **S3/S5 inputs archived for this post (2026-12-01).** The S3/S5 manifests
     (`Fig6_.../published_run_records/seg_boundary_alignment_score/optimized/manifest{,_preharmonization}.json`)
     and the published cpdino reference masks of the 8 Figure 2 stacks that they name
     (`Fig2-4_.../inputs/BFS_final_figures_20260921/jobs/F2_cpdino_restored_*/runs/*/nuclei.tif`) were not in
     the archive until then. The exclusion remap compares new references with these published ones.
   - **The exclusions the remap starts from.** The remap maps the hand-reviewed S3/S5 exclusions from the
     September masks to this run's masks. The figures repository's `excluded_objects.csv` is already remapped to
     the run of record's masks (46fbc96). Remapped a second time, 3 F3-L-S18 exclusions matched no object, and
     S5 kept 48 objects that should have been left out. So before `s3s5_prepare`, `post.py` copies the archived
     September table into the sandbox, checked against its sha256:
     `Fig2-4_.../annotations/seg_boundary_alignment_score/apoptotic_debris/hand_reviewed_exclusions.csv`, the
     same file as figures `46fbc96^`.
   - **The 2026-11-08 queue's remap** (`2026-11-08_fig3_rep_s5_v2.40.0__assembly`) matched the September masks
     against the run of record's masks, not the queue's own. Its remap IoUs equal the run of record's to 4
     decimals, and they differ from a direct recomputation on the queue's delivered masks (F2-H-S00 label 13:
     0.9995 against 0.9987). On the queue's masks, 20 of its 154 remapped IDs name a neighbouring object: one
     in F2-H-S17, 4 in F3-H-S13 and 15 in F3-L-S08, most shifted by one ID. So its S5 left out some wrong
     objects. Its object counts (`n_scored`, `n_paired`) differ by up to 3 from this post's, and this post's equal
     the run of record's. Use this post's `exclusion_remap_candidates.csv` and S5 tables, not the queue's.
3. **Comparison.** It writes `compare.csv` and `compare.md`: every output against the workstation's. Each file is
   marked identical, or for tables given its row counts and the largest numeric difference.
4. **Delivery.** It delivers the outputs to `<delivered name>__assembly` (or `__final`) on VAST with `repro_out.py`,
   sha256-checked. These are the tables, staged data, reports and logs; no masks and no links. The delivered run
   folder and its `SHA256SUMS` are not touched.
5. **Markers.** Each step leaves a marker. A later post reuses an earlier one's assembly, and `--redo <step>`
   repeats a step with its old outputs moved aside.

## What was checked

All of this ran on 2026-11-08/09. No Beaker job was submitted, and nothing was uploaded.

- **Dry run.** `regen.py plan-all` over this file alone (`--routes` a folder holding only `fig2_4.yaml`, a scratch
  `--state-dir`) passes 12/12 on v2.40.0. Every upload exists, and every CSV value is a `/data` or node-scratch
  path. The output is in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/routes/plan_all_fig2_4_v2.40.0.out`.
- **`--upload-tree`.** [`../../common/selftest_upload_tree.py`](../../common/selftest_upload_tree.py) passes 21/21.
  `job.sh` is byte-identical without the option. The existing self-tests pass on the changed `beaker_run.py`:
  `selftest_cleanup.py` 118/118, `selftest_outputs.py` 23/23 (without `--vast`) and `selftest_regen.py`.
- **The job script in the v2.40.0 image, on the CPU** (podman, no GPU: the workstation's CDI spec is stale). It ran
  with the inputs mounted read only at `inputs/tree` and one Figure 2 case and one S3 item. Every result was as
  expected:
  - 1,967 inputs linked back;
  - the vendored harness copied beside the outputs;
  - `fig2-prep` hashed the case's input and checkpoint and found them equal to `cases.csv`;
  - `regen_case.py` and `run_matched_benchmark.py` ran from their workstation paths and stopped only at
    `no visible CUDA device`;
  - the items were recorded, and the job exited 4 because every item failed;
  - no link was left in the delivered project.

  The GPU part of every harness is untested on Beaker.
- **Post steps against the run of record.** `post.py` was run with `--local $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027
  --no-deliver`, which uses the run of record as a stand-in for a delivery; its outputs must then be identical.
  The results are in the [Post dry run](#post-dry-run) section below.
- **Coverage.** `make_lists.py --check` passes. The upload lists hold all 600 frozen stacks of row 9 and the 6
  checkpoints of row 10, plus the H2B and CAAX cpdino checkpoints and 1,367 small files: the published receipts,
  params CSVs, `project.json` files, and the nuclei and reference masks the Figure 4 caax worker reads.

## Post dry run

`post.py <step> --local $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027 --from fig2=... --from fig3=... --no-deliver` runs every step
on the run of record itself, through the shadow folder. A correct port gives back the run of record's outputs.

| Step | Time (CPU) | Result against the run of record |
|---|---|---|
| `fig2` (assembly) | 13 min, 8 workers | `change_report.csv` identical. All 52 tables are equal in every value with the same row counts, and 1,075 files are byte-identical (105 of them once the shadow's path is spelled as the run of record's). The 505 JSON files that differ hold the masks' paths, and path-derived source signatures, of the shadow. |
| `fig4` (assembly, staging, `build_figures.sh`) | 31 min, 4 workers | `assembly/final/change_report.csv` identical. All 803 tables are equal in every value, and 1,311 files are identical (110 once the path is respelled). The 810 JSON files that differ do so only in paths. The rebuilt PDFs have no counterpart, because the run of record's `figbuild/` is dated. |
| `fig3` (assembly, S3/S5 chain, perimeter rescore) | about 85 min: the assembly 16 min with 6 workers, the S3/S5 chain about 60 min (the H2B edge ceiling on the CPU 45 of it), the rescore 4 min | `change_report.csv` identical, and `change_summary.md` identical once the path is respelled. The S3 reduction (`figure2/curves.csv`, `summary.csv`, `reference_objects.csv.gz`), the S5 reduction (all five files) and `exclusion_remap_candidates.csv` are byte-identical to the run of record, which is PR #17's data. The S3 legend numbers are the regenerated ones: 1,415 / 642 paired, +0.24, −0.16 to +0.05, 1.46, 0.33, 97% / 98% and 89%. The 128 S5 exclusions remap with 15 ids changed and none to decide. The perimeter crops (63 files) are identical, and the four review JSON files differ only in paths. Every table is equal in value. |
| `final` (Tables S1/S2, GA) | 1 min (the Figure 4 assembly of the `fig4` dry run reused) | `table_S1.csv`, `table_S2.csv` (and S3, S4, `supplementary_tables.md`) and `graphical_abstract.pdf` / `.tif` are byte-identical to the PR #17 merge `4955410`. Only `supplementary_tables.xlsx` differs, because it carries its build time. |

On a real delivery the paths and the masks differ, and `compare.md` lists every table whose values moved, with the
largest difference.

## Not covered, and why

- **Figure artwork.** The PDFs of Figures 2–4 and S2–S6 are rebuilt only for Figure 4, 4G/H and S6, by
  `fig4/assemble.sh` → `build_figures.sh`, as in the run of record. Figures 2, 3, S2–S5 were drawn in the figures
  repo (PR #17) from the staged data; `post final` stages the data into an isolated copy and builds only Tables S1/S2
  and the GA. Run `bfs-figures figure-2` and the rest in `<work>/figrepo_final` to draw them.
- **The S5 legend's paired-change numbers** (`stage_boundary_paired.py`, then `legend_numbers_s5.py`) and the
  staging of the perimeter review into the figures repo (`stage_perimeter_human_review.py`) are figures-repo steps
  of PR #17, not run here.
- **The PyTorch fp32 check** (`jobs\ptsmoke.jobs`, `fig2pt.jobs`: 100 Figure 2 cases with TensorRT off) and the
  sweeps (`sweep.jobs`) are diagnostics no published figure reads. They are not ported.
- **The first republish** (`republish\`, superseded) is not ported.
- **Exclusion remap.** If the Beaker references renumber a reviewed exclusion that has no mutual best match,
  `remap_s5_exclusions.py` refuses. That needs an author decision, as on the workstation.
- **Overlap with the validation routes.** `fig2_cpsam_raw`, `fig3_cpsam_raw` and `fig4_F3L_cpsam_br_atten`
  (validation.yaml) segment 25 F2-L, 25 F3-L and 25 F3-L scenes through `bfs batch` with the guides' pins. The
  republish harness here runs the same arms again, because the assemblies need its receipts and its per-case layout.
  That is about 3 GPU hours of overlap.
- **Workstation GPU smoke test.** The podman CDI spec at `/etc/cdi/nvidia.yaml` points at a driver path that no
  longer exists, and regenerating it needs sudo. So no harness ran on a GPU before the first Beaker job.
- **Staging copies.** The `fig4` and `final` posts read the local staging copies of `fig2_rep_dino` and
  `fig3_rep_s5`, which regen.py records as `local_copy`. Keep them (no `repro_out.py remove-local`) until the fig4
  chain's posts have run. Otherwise pass `--from fig2=<folder> --from fig3=<folder>` pointing at a copy.
