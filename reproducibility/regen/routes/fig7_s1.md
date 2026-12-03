# Routes `fig7_s1`: Figure 7 features and classifiers, and what Figure S1 still lacked

[`fig7_s1.yaml`](fig7_s1.yaml) adds five routes to the queue ([`../README.md`](../README.md)):
- four Figure 7 routes, one per preprocessing stage;
- one S1 route.

Every route runs on the latest release (v2.40.0, `derekt/bfs2-gpu-v2-40-0`). That release holds BFS #893 (commit
`978553873`), the shape fix the published tables were made with. Each route delivers to
`reproduction_runs\<date>_<route>_v2.40.0\`. Each one's post step files its check in the delivered run folder, as
`workstation_checks\<label>\`, with its own `SHA256SUMS`.

| Route | Reproduces | Upload | Workspace peak | Node scratch peak | GPU h (est.) | After |
|---|---|---|---|---|---|---|
| `fig7_feat_raw` | `Raw_Crop_features.csv` (108,295 × 662) | 159.87 GB | about 161 GB | about 2 GB | 2.0 | — |
| `fig7_feat_br` | `BROffsetCorrected_Crop_features.csv` | 158.46 GB | about 160 GB | about 2 GB | 2.2 | `fig7_feat_raw` |
| `fig7_feat_zatt` | `BROffsetCorrected_AttenuationCorrected_Crop_features.csv` | 151.29 GB | about 153 GB | about 2 GB | 2.4 | `fig7_feat_br` |
| `fig7_feat_den` | `BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv` (117,288 × 1,321). Post: steps 4–5, the intensity-and-texture tables and the headline data version `sisters_reviewed 2026-11-10` | 103.11 GB | about 106 GB | about 3 GB | 3.0 | `fig7_feat_zatt` |
| `s1_megaseg` | S1's MegaSeg mask. Post: `compare.py` over the whole S1 Beaker run | 0.36 GB | under 1 GB | under 1 GB | 0.1 | `s1_segment` |

About 9.7 GPU hours in all.

- **Upload sizes** are from `regen.py plan-all` on v2.40.0 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/routes/fig7_s1_plan_all_v2.40.0.out`).
- **Workspace peak** is the inputs plus one copy of the outputs.
- **Node scratch peak:** the Figure 7 jobs read their inputs in place from `/data`, so the node holds only the table,
  its logs and `SHA256SUMS`. That is well inside the about 239 GB free.
- **Storage fit:** the largest other route, `fig3_F3L_pre`, peaks at about 386 GB. Each Figure 7 route then still
  fits: 825 − 386 = 439 GB, which is more than 161 GB. Under the queue's own budget (450 GB, minus the 50 GB
  reserve), a Figure 7 route runs only while the workspace holds less than about 238 GB of other runs.
- **GPU hours** are scaled from the workstation runs (step 3 of the guide): 4,962 / 6,529 / 7,276 s for raw /
  + black reference / + z attenuation while another run shared the GPU, and 8,748 s for the denoised stage alone.
  The margin covers the cluster reading its inputs lazily from S3 through FSx.

## Figure 7

### What the figure reads, and which route makes it

These are the Figure 7 rows of the provenance trace (`archive_rows.tsv`, `trace/fig7.tsv`), all on the VAST archive
under `Fig7_mitotic_phase_classifier\`:

| What the figure reads | Kind | Made here by |
|---|---|---|
| The four feature tables in `classifier annotations_8816_nikon_mitotic\features\` (6.2 GB) | regen output | the four `fig7_feat_*` routes, compared with each published table by `compare_tables.py` |
| `features\intensity_texture\` (four tables + `feature_verdicts.csv`, 3.6 GB) | regen output | `fig7_feat_den` post, step 4, each file's sha256 against the published one |
| The headline classifier data version `leaf{3,1}_sisters_reviewed_2026-11-10` in bfs-paper-figures PR #13 (`data/`) | figures repo | `fig7_feat_den` post, step 5, through the guide's tier-2 script, every table against the committed one |
| `annotations\mitotic_annotations_20261110_150913.csv` (the export with the reviewed sisters), `mitotic_annotations_review.csv` | human annotation | not regenerated. The post reads them from the VAST archive and checks their sha256 |
| The 526 July masks (`segmented\..._Denoised_Crop_3d_flows`) | input | not regenerated (see below). Uploaded |
| The four stage folders on F:, C0 + C1 of the 263 masked scenes (567 GB) | input | not regenerated (see below). Uploaded |

### The feature routes

`bfs batch` cannot run this step. It measures only the stage that matches the mask folder (guide, step 3). Each job
therefore runs the guide's own driver, [`run_features_8816.py`](../../fig7_mitotic/verification/run_features_8816.py),
unchanged (sha256 `d262741e…`, the copy that made the tables). It runs through
[`../jobs/fig7_s1/fig7_features.sh`](../jobs/fig7_s1/fig7_features.sh), using `beaker_run.py plan --script`. The
script:

- reads the stage and the mask folder from the route's CSV, and checks the input counts (526 images and 263 + 263
  masks);
- builds the driver's `RUN_ROOT` on the node from symlinks to the inputs. The root sits outside the delivered
  project and the links are removed afterwards, so nothing is copied;
- runs the driver with the project as its output folder, and checks that it wrote `features/<stage>_features.csv`.

The CSVs are the two the guide pins:

- `features_three_stages_nuclei_20261031_113555.csv` for raw, + black reference and + z attenuation;
- `features_denoised_nuclei_cell_20261028_131525.csv` for the denoised stage.

`--set feat_input_source=preprocessed/<stage>` selects one stage per route. The driver calls `run_features` once per
source, so the three-stage CSV makes the same table whether it runs one source or three.

The rows these runs never read (`br_path`, `bead_path`, `seg_model_*`, `cls_*`) are cleared. The file list names the
plate's ND2s, which the feature run never opens, so the routes plan with `--allow-local`.

**Upload only what is read.** The stage folders on F: also hold the C3 channel and 116 scenes that were never
segmented, which comes to 416 / 428 / 210 / 144 GB per folder. The new `plan --upload-subset <folder>=<list>`
uploads only the files that
[`../jobs/fig7_s1/stage_files_263scenes.txt`](../jobs/fig7_s1/stage_files_263scenes.txt) names: C0 and C1 of the
263 scenes in the mask manifest. See [`../../common/BEAKER.md`](../../common/BEAKER.md#steps).

**One stage at a time.** The four uploads (158 / 157 / 150 / 102 GB) would together nearly fill the storage. The
routes therefore chain with `after`. A route starts only once the one before it is collected, and collect deletes
the earlier route's run folder after its verified delivery. A failed route keeps its storage, as every route does,
and holds up the routes after it.

**The masks.** The E: drive that held the July masks is disconnected; it failed in November 2026. This does not
block the routes. The VAST archive holds the 526 masks at
`Fig7_mitotic_phase_classifier\inputs\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\`.
They were copied there from the `\\allen\aics\lumenoid\bfs_workflow_outputs\3500008816_nikon_mitotic_classifier`
backup. The routes upload a local copy of the archive (`F7M` in the route file). It was made on 2026-11-08, and all
526 files match [`mask_manifest.tsv`](../../fig7_mitotic/verification/runs/mask_manifest.tsv):

```bash
mkdir -p /mnt/d/BFS_regen_inputs_20261108/fig7/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows
robocopy.exe '\\allen\aics\bfs\BFS_paper_2026\Fig7_mitotic_phase_classifier\inputs\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows' \
  'D:\BFS_regen_inputs_20261108\fig7\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows' /E /COPY:DAT /DCOPY:T /MT:16
# then: sha256sum -c against mask_manifest.tsv (scene/file and sha256 columns): 526/526 OK
```

### The post steps (workstation CPU)

- **Every feature route:** [`fig7_post_table.sh`](../jobs/fig7_s1/fig7_post_table.sh) runs
  [`compare_tables.py`](../jobs/fig7_s1/compare_tables.py) on the delivered table against the published one.
  - It first checks the published table against the sha256 recorded in
    [`input_hashes.tsv`](../../fig7_mitotic/verification/runs/input_hashes.tsv).
  - It then joins the rows on scene, timepoint and object, and compares every column: NaN pattern, then
    `|a − b| ≤ 1e-12 + 1e-6 |a|`.
  - It records any difference by column. The verdict is one of BYTE-IDENTICAL, EQUAL WITHIN TOLERANCE, DIFFER or
    STRUCTURE DIFFERS.
  - The references are byte copies of the published tables, in the two rerun folders on D:.
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/classifier annotations_8816_nikon_mitotic`, where another session works, is neither read nor written.
- **`fig7_feat_den` also runs** [`fig7_classifiers.sh`](../jobs/fig7_s1/fig7_classifiers.sh) on all four delivered
  tables (`{local:<route>}`, the copies each collect kept):
  - It builds its own classifier project: links to the four tables, plus the two annotation CSVs from the VAST
    archive, checked by sha256.
  - It clones bfs-paper-figures at `338bd72`, the PR #13 commit that published Figure 7.
  - Step 4 runs `filter_classifier_features.py` and compares each output's sha256 with the published one.
  - Step 5 runs the guide's [`tier2/classifiers.sh`](../../fig7_mitotic/verification/tier2/classifiers.sh). It
    rebuilds the headline, `leaf{3,1}_sisters_reviewed_2026-11-10` (25–40 min), and compares every table with
    the committed one: bytes, or labels equal and numbers within 1e-12.
  - Until 2026-11-10 it rebuilt `features_rerun_2026-11-07` at `ab80d2a` instead, because the VAST archive did not
    yet hold the headline's annotation export. The four feature tables and the step 4–5 scripts are the same in
    both versions; only the export differs.
  - The rebuilt `data/`, the step-4 tables and a `SUMMARY.txt` are filed.
- [`post_checks.sh`](../jobs/fig7_s1/post_checks.sh) runs each check with `OUT` set to a new folder under
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/`. That is never inside the run's own staging copy, whose `SHA256SUMS`
  `repro_out.py remove-local` checks. The folder is then delivered with `repro_out.py deliver --verify-hash`, which
  refuses a target that already holds files, whatever the check found. The post's exit status is the check's.

## Figure S1

The validation routes `s1_run1` → `s1_run3` → `s1_segment` run BFS's three S1 stages on Beaker: preprocessing
run 1, the label-free run 3 and the label-free segmentation. The workstation rerun
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/s1/bin/run_s1.sh`, `republish_v5/s1`) has two more steps that
S1 reads, and no route ran them:

| S1 step (run_s1.sh) | Route |
|---|---|
| 1 preprocess run 1 | `s1_run1` (validation) |
| 2 preprocess run 3, after moving run 1's label-free C2/C3 aside | `s1_run3` (validation) |
| 3 segment T1–T100 | `s1_segment` (validation) |
| 4 MegaSeg (figure panel 2, right) | **`s1_megaseg`** |
| 5 `compare.py` against the published sources and frozen figure assets | **`s1_megaseg` post** |

**`s1_megaseg` (step 4).** MegaSeg is not a `bfs batch` stage: it is the figures repo's runner,
`run_tom20_megaseg.py` (sha256 `800ed2ad…`, the copy in `regen_main/s1/bin`). The route runs it through
[`../jobs/fig7_s1/s1_megaseg.sh`](../jobs/fig7_s1/s1_megaseg.sh) (`--script`), as `run_s1.sh`'s `megaseg()` does,
in a project of its own.

Inputs:
- the denoised C1 T0001 of `s1_segment`'s delivered project (`{local:s1_segment}`);
- the published Nellie labels (the runner checks only their shape);
- the checkpoint `last.ckpt` (sha256 `bd9ebc62…`);
- the published MegaSeg CSV (`67506af7…`).

The runner records the sha256 of the CSV it reads, so the published CSV replaces the plan's rewritten copy in the
project. The rewritten copy is kept beside it as `processing_parameters.beaker_plan.csv`. The image has MegaSeg's
dependencies: the `label-free` extra (hydra-core, omegaconf, monai). `s1_megaseg` waits for `s1_segment` and fails
at its plan, uploading nothing, if `s1_segment`'s local copy has been removed with `remove-local`. In that case give
it a copy with `--var S1RUN=<project>`.

**The post (step 5).** [`s1_compare.sh`](../jobs/fig7_s1/s1_compare.sh) runs
[`compare.py`](../../regen_main/s1/compare.py) with the workstation rerun's arguments (`--timepoints 1-6`) on both
delivered projects. It writes `compare.out`, `differences.tsv` and `compare.json`, as for the workstation rerun.

## What was tested (2026-11-08, and 2026-11-10 for the switched post; nothing was submitted, uploaded or written to VAST)

- **Plans:** `regen.py plan-all --only <the five routes>` on v2.40.0 passes **5/5**
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/routes/fig7_s1_plan_all_v2.40.0.out`).
  - beaker-py parses every spec, and no rewritten CSV names a workstation path.
  - Every upload exists here: each Figure 7 subset is 526 of 526 files.
  - `s1_megaseg` was planned with `--var S1RUN=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s1/project`, because a
    dry run delivers nothing.
- **The upload filter:** [`selftest_upload_subset.py`](../jobs/fig7_s1/selftest_upload_subset.py)
  (`.out` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig7_s1/selftest_upload_subset.out`)). It runs the real `aws s3 sync --exclude '*' --include …`
  with `--dryrun` against a prefix that does not exist, so nothing is uploaded.
  - It selects exactly the listed files: of the test folder, and the 526 of Raw_Crop's 1,137.
  - The list reader refuses `..`, absolute paths, glob characters and duplicates.
- **The job scripts, end to end on this workstation:** [`local_job_test.sh`](../jobs/fig7_s1/local_job_test.sh)
  (record: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig7_s1/local_job_test.out`). It runs the generated `job.sh` and route
  script against a stand-in `/data`, with BFS at `f0dec5b6e` (the image's commit) on one local GPU.
  - **Figure 7, scene 284, raw:** 569 rows. **Denoised:** 601 rows. Both have the published keys and column order.
    `compare_tables.py --scenes-of-new` gives EQUAL WITHIN TOLERANCE for both. Every non-Zernike value is within
    3.1e-16 relative of the published table. The Zernike moments differ by at most 3.9e-15 absolute (Linux here,
    Windows for the published run), which looks large in relative terms only because the values are near zero.
  - **S1 MegaSeg** on the workstation rerun's denoised C1 T0001: the mask is byte-identical to the rerun's
    (`c0381365…`, 972,216 voxels).
- **The post steps,** against the published outputs, with VAST replaced by a local Windows folder through
  `BFS_REPRO_VAST_ROOT` (the same robocopy and PowerShell hash path). Record: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig7_s1/post_selftest.out`.
  - `fig7_post_table.sh` on the published raw table gives BYTE-IDENTICAL, and is filed.
  - A second post into the same folder is refused.
  - The one-scene test table gives STRUCTURE DIFFERS, exits 2, and is still filed.
  - `s1_compare.sh` on the workstation rerun reproduces its recorded `compare.out` exactly (OK 71, DIFF 118,
    MISSING 0, INFO 27).
  - `fig7_classifiers.sh` on the four published tables (58 min, 40 of them the tier-2 rebuild):
    - step 4: all five files are byte-identical to the published ones (the four tables and `feature_verdicts.csv`);
    - step 5: 15 tables are identical and 2 are equal within 1e-12. Those two are the leaf-3 out-of-fold
      probabilities (517 values by at most 4.4e-16, the forest's threaded sum the guide describes) and
      `learning_curve.csv`, whose bytes differ but whose values are equal.
  - **2026-11-10, after the switch to the headline:** `fig7_classifiers.sh` again, on the same four tables, now
    reading `mitotic_annotations_20261110_150913.csv` from the VAST archive (sha256 as recorded) and rebuilding
    `sisters_reviewed` at `338bd72` (36 min, 25 of them the tier-2 rebuild):
    - step 4: the same five byte-identical files;
    - step 5: 16 tables are identical and 1 is equal within 1e-12, the leaf-3 out-of-fold probabilities (415
      values by at most 4.4e-16).
- **`{local:<route>}` and `plan-all --only`:** [`selftest_regen_refs.py`](../jobs/fig7_s1/selftest_regen_refs.py)
  (`.out` (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/jobs/fig7_s1/selftest_regen_refs.out`)), 8/8.
- **Existing self-tests:** `selftest_regen.py` passes 33/33 and `../../common/selftest_cleanup.py` passes
  118/118, the same checks as before. `beaker_run.py`'s `job_script` is unchanged, so `job.sh` stays byte-identical without the new
  options.

## Not covered, and why

- **The four preprocessing stages themselves** (crop, black reference, z attenuation, Cellpose 3 denoise of the
  plate's ND2s; guide step 1). The local regeneration (`republish_v5`) did not rerun them either: it measured the
  archived August stages on F:, and so does this group. A Beaker route from raw would have to upload many hundreds
  of GB of ND2s for 263 scenes (all 379 in the file list). It would also reproduce the stages only up to GPU
  differences in the denoise, against masks that were segmented on the July denoise.
- **The July masks** (guide step 2). Re-segmenting would renumber the objects the annotations name, and the BFS
  version that made them is not recorded (guide open issues 1–2). They are inputs, as in the guide.
- **The annotations:** human labels, read as inputs.
- **The other 17 folders in the figures repo's `data/`.** These include `leaf3_rerun_july_denoise`, whose denoised
  table measures the July E: denoise. That denoise was superseded, and its folder was on the failed E: drive (a
  backup is under `\\allen\aics\lumenoid\bfs_workflow_outputs\3500008816_nikon_mitotic_classifier\3500008816\preprocessed\`).
  The guide's tier 2 rebuilt three of them on the workstation: `features_rerun` and `sisters`, which read the same
  four tables with earlier exports, and `rerun_july_denoise`
  ([`../../fig7_mitotic/verification/runs/`](../../fig7_mitotic/verification/runs/)).
- **The Figure 7 PDF** (tier 1). It builds from the tables committed in the figures repo, not from a run. Tier 2 shows
  whether the rebuilt tables match them.
- **S1's Nellie labels.** The Nellie run was never recorded (S1 guide open issue 2), so the published labels are
  reused, exactly as in the workstation rerun.

## Running them

The queue reads every `routes/*.yaml`. This file sorts before `validation.yaml`, so in queue order the Figure 7
routes come before the validation routes that do not depend on anything. To keep the validation run first, start
these by name once it is done:

```bash
R="/home/derekt/miniforge3/bin/python reproducibility/regen/regen.py"
$R run --only fig7_feat_raw,fig7_feat_br,fig7_feat_zatt,fig7_feat_den   # about 10 GPU h, one stage at a time
$R run --only s1_megaseg                                                # after s1_segment is collected
```

The running queue (`/home/derekt/bfs_wt/regen_queue`) reads its own checkout's `routes/` folder. It picks these
routes up only once this branch is merged and that checkout is updated. The workstation needs the local mask copy
(`F7M`) and the F: stage folders.
