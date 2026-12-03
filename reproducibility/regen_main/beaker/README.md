# The guides' Beaker routes, run on BFS main `df2b8ce56`, 2026-10-31 to 11-01

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

Each guide's Beaker route was run for real, one job at a time, in workspace `ai1/aihub-cell-bioimage-suite2` on
`ai1/octo-hub-aws-l40s` (NVIDIA L40S, SM 8.9). Each run's outputs were then compared with the local run on the same
commit (and with the published run where one exists). All 8 planned routes and one added route ran to exit code 0,
and on 11-01 so did the two preprocessing routes first left out (Figure 1 panel B / Figure 2 F2-L, and Figure 3
F3-L). Every run folder on the workspace storage was removed afterwards.

- **Image**: `derekt/bfs2-gpu-main-df2b8ce56` (Beaker image `01M696VVEDJPFYAAF6RYE41C93`), uploaded from the release
  image `ghcr.io/allencell/bfs2-gpu:2.39.0` (podman id `0c99b2f80bf0`; `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/beaker_image_upload.out`).
  Checked on the CPU before use:
  - bfs2 source hash equal to a `df2b8ce56` checkout;
  - models: H2B cpdino `614022963be86e76`, cell cpsam `f9807c3daf11569c`, denoise_cyto3 `2d78729118f7ab0a`;
  - Cellpose 3 env 3.1.1.3, monai 1.6.1;
  - `NVIDIA_REQUIRE_CUDA=cuda>=13.0`.
- **Helper**: [`../../common/beaker_run.py`](../../common/beaker_run.py), run from a `git archive` of this branch at
  `73b4b538d` (at `bcc0d2ddb` for the two preprocessing routes), so edits to the guides during the campaign could not
  change a run.
- **Before each submit**, on the CPU:
  - `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/tools/check_params.py` runs main's `migrate_params_csv` and `load_params_csv` on the
    planned CSV;
  - `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/tools/preflight_seg.py` runs main's `validate_segmentation_config` and resolves the input
    folders.
- **GPUs**: Beaker gave each 1-GPU request a 2-GPU node; BFS stayed on device 0.
- **Records**: each route folder has `commands.sh` (the exact plan / run / status / fetch / compare / clean commands, with
  every row added to or changed from the guide's command and why), `plan*.out`, `run*.out`, `job_info*.out` (timings
  and exit code), the comparison outputs, and the stage folder's `spec.yaml`, `rewrites.tsv` and `beaker_run.json`.
  Failed attempts are under `attempt1*/`. `SHA256SUMS` maps every copy to its original on D:. The Beaker job logs
  (up to 17 MB) and the fetched outputs stay on D: only, except the 5 KB log of the S1 network diagnosis.

## Results

"Local" is the run on the workstation on the same commit: `republish_v5\` for Figures 2–4 and the other reruns, the
headless runs for Figure 6. Owner-changed voxels are foreground voxels assigned to a different object.

| Route | Guide | Workload | Queue / run (min) | Identical | Differences |
|---|---|---|---|---|---|
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig6_window/` | Figure 6, window T95–T115, denoised arm | `01M698QRN4W0KXSG21BD2E8EX4` | 3.3 / 14.8 | Raw crop 42/42 against headless; denoised 42/42 against the 2026-10-28 Beaker run | Against headless: denoised max 206 ADU; masks 182/182 matched, 3,418 owner-changed voxels (1.2e-5). Tracked: same counts and id sets in 21/21 frames; 14 tracks and 186 detections both; 25 of 178 links keyed differently, from 14 objects whose label ids are permuted |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s10a_F/` | S10 A, variant F | `01M69B26BYCYRPWQPMKDXQ4PD6` | 0.3 / 2.0 | Inputs: sha256 equal to the published S10 inputs | Against the local rerun: nuclei 181/181 matched (mean IoU 0.9989), cells 198/198 (0.9991). For scale, local against the October 22 run differs by 2,128 / 8,800 owner-changed voxels; Beaker against local by 3,736 / 20,468 |
| [`fig2_cpsam_raw`](fig2_cpsam_raw/) | Figure 2, cpsam on raw F2-L | `01M69BN3Y1JCRHRMA1EBDQWV1M` | 0.3 / 37.7 | none | 24 stacks: 479 against 479 objects, 478 matched; Dice median 0.994, min 0.978. F2-L-S23 excluded (below) |
| [`fig3_cpsam_raw`](fig3_cpsam_raw/) | Figure 3, cpsam on raw F3-L | `01M69XGHA2W140WMB33W58RD29` | 0.3 / 176.2 | none | 23 stacks: cells 11,289 against 11,292, 11,288 matched, Dice ≥ 0.99984; nuclei 10,674 against 10,675, 10,650 matched. S14/S24 in the last row |
| [`fig4_F3L_cpsam_br_atten`](fig4_F3L_cpsam_br_atten/) | Figure 4, cpsam on F3-L BR + z-attenuation | `01M69EWNZQ1P11C769DW8CWKMJ` | 0.3 / 226.5 | none | 23 stacks: cells 11,336 against 11,334, 11,331 matched, Dice ≥ 0.99959; nuclei 10,834 against 10,834, 10,809 matched. S14/S24 in the last row |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/tableS3_rejoin_fix/` | Table S3, BFS rejoin fix (Figure 5 tracking) | `01M6A8HS0B7RPAG3VNSNMY4SWD` | 0.4 / 62.5 | `tracking_data.json` byte-identical (374 tracks, 38,143 detections); 206/207 tracked-folder files, all 200 tracked masks included | `tracking_statistics.csv` only: `integrated_distance` ≤ 7.6e-5 and `linearity` ≤ 1.2e-7 |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s1/` | S1, run 1 + run 3 + label-free segmentation | `01M6ADJ1AK5S563NJDJFQAK7VM`, `01M6AGEBT1AEHNHFEWCBT58FWV`, `01M6AH45DAC9QN73353S58A4VZ` | 0.4 / 33.7, 8.4, 49.5 | Raw crop 200/200, black reference 200/200, BR + attenuation 100/100 voxel-identical; `detected_crops.csv` identical | Denoised: 12.6% of voxels differ, max 554, correlation 1.000000. Label-free prediction: max 2,566, p99.99 ~330, correlation 0.999997. Nuclei T1–T100 4,012 against 4,011 (4,009 matched); cells 5,600 against 5,579 (5,503 matched). `compare.py` against the published run gives every image, mask and render item the same status as the local rerun |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig6_ft_dn/` | Figure 6, full denoised arm | `01M6ANFB0DQ9H7CR8T7YESAYS3` | 0.3 / 521.4 | Raw crop 1,200/1,200 voxel-identical to the published arm | Masks 25,836 against 25,838, 25,815 matched (1.8e-5 owner-changed). Tracks 382 → 384, divisions 133 → 134. 99.36% of matched objects follow their track's majority mapping (164 switches); for scale, published against local is 98.12% (481). Against published via the S11 `compare.py`: 25,803 matched, Dice 0.9985 |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig2_F2L_pre/` (11-01) | Figure 1 panel B and Figure 2, F2-L preprocessing (one pin, 25 scenes) | `01M6C1DQGDH1F5402ATV7JCH43` | 0.3 / 16.0 | Raw crop 75/75, black reference 79/79, BR + attenuation 50/50 byte-identical; `detected_crops.csv` the same 25 boxes | Denoised: 82.3% of voxels differ, max 1,803, p99.99 67, correlation ≥ 0.9999975 |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/fig3_F3L_pre/` (11-01) | Figure 3, F3-L preprocessing (the two pins in order, 25 scenes) | `01M6C4G3Y5YVRQS21VZJEM69RY`, `01M6C71VPVG7AGVZ3GB2EC89VD` | 0.3 / 39.7, 0.2 / 35.4 | Raw crop 75/75, black reference 79/79, BR + attenuation 50/50 byte-identical; the same 25 crop boxes | Denoised: 29.3% of voxels differ, max 3,044, p99.99 68, correlation ≥ 0.9999996 |
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s14_s24_roi_off/` (added) | Figures 3 and 4, the replacement scenes F3-L-S14/S24 with `seg_roi_enable=false` | `01M6BP095QWY9M0GJEB08SD7H6`, `01M6BQHN24HNW0XWJ51KKB717V` | 0.3 / 22.4, 0.2 / 20.8 | none | Figure 3: cells 605/605, nuclei 569/569 matched. Figure 4: cells 605 against 605 (604 matched), nuclei 556/556 |

**Where Beaker matches exactly, and where it does not.** Every CPU stage was voxel-identical wherever it was checked
(crop, black reference, z-attenuation, raw extraction), and tracking was byte-identical. GPU stages differ slightly
because the L40S builds its own TensorRT engines; the size of the difference is the same as between two local runs.
The F2-L and F3-L denoise has no second local run to compare with. Its difference is larger than S1's (12.6%, max 554)
because those pins build TensorRT fp16 denoise engines, where S1's compat CSV runs the net in eager mode.

**Preprocessing against the published images.** Both preprocessing routes give the published raw crop and black
reference byte for byte (F2-L 75/75 and 75/75; F3-L 75/75 and 50/50, plus a C3 black-reference image main now
writes). Z-attenuation and the denoised stage differ, on Beaker and on the workstation alike, since those stages are
byte-identical between the two:

| Cohort | BR + attenuation against published | Denoised against published |
|---|---|---|
| F2-L | 0/50 identical; C0 max 1,629, mean 7.06; C1 max 757, mean 0.28; min correlation 0.892 | max 60,621, mean 433, min correlation 0.929 |
| F3-L | 0/50 identical; C0 max 10,547 (S20), mean 0.27; C1 max 1,087, mean 2.49; min correlation 0.716 | max 65,355, mean 261, min correlation 0.633 |

The cause is the pins, not Beaker. The paper pins predate rows main added later, and main fills its newer defaults
(the z-attenuation rows of [`../preprocessing/RESULTS.md`](../preprocessing/RESULTS.md) §4.1, among them
`zatt_z_fit_end_auto`, `zatt_gain_taper`, `zatt_debris_mask`, `zatt_debris_clamp_fit_end` and
`zatt_trust_crop_extent`). The final pins in [`../preprocessing/pins/`](../preprocessing/pins/) (`F2-L_main.csv`,
`F3-L_main.csv`) set them back; on 3 scenes per cohort they gave byte- (F2-L) or voxel-identical (F3-L)
z-attenuation (§C there). They were not run here.

**F3-L-S14, F3-L-S24 and F2-L-S23 are left out of the main counts.**

- **F3-L-S14 and S24** are the documented replacement cases in [the Figure 3 guide](../../fig3_caax/README.md). There
  the automatic ROI excluded every retained reference centroid, so the published cases ran with `seg_roi_enable=false`
  (and `seg_roi_extend_dim_edges=False`). The guides' single Figure 3/4 command runs them with the ROI on: S14 came back
  empty in Figure 4, and in Figure 3 S14 gave 375 against 379 cells and S24 218 against 226. Rerun with the ROI off
  (last row), both match the local masks.
- **F2-L-S23**: its published replacement is `D_F2_LS23_…_no_extra_stretch` (`seg_flow_enable_percentile_stretch=false`).
  The single pin keeps the stretch on, and reproduces the empty output that led to the replacement (Beaker 0, local 14).

## Failed attempts

- **`s10a_F` attempt 1** (`01M69A5HB02BJGPNFNQN60W2KC`): main refused the segmentation because the guide's
  `--set label_free_model_dir=` empties the row while `label_free_enabled` is true ("Label-free enabled but
  label_free_model_dir is empty"). Fixed with `--set label_free_model_dir=models/labelfree`, the image's model folder.
- **S1 run 1 attempt 1** (`01M6ACHDJ65DEB0T9K7GQFFDK0`): the raw ND2's public S3 URL returns HTTP 403 from the cluster.
  A diagnosis job (`01M6ACNJSH5846RE6Z6ZXB579V`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/s1/diag_network/`) showed curl, fsspec and
  `RemoteND2Reader` all get 403 there, and so do the workspace credentials, while the workstation gets 200. The
  75,098,226,688-byte ND2 was streamed through the workstation into the run folder; three sampled 64 MiB ranges hash equal.
- **S1 run 3 attempt 1** (`01M6AFPH9M72PBBY61C9DFJK7M`): an unquoted `;` in a step added for this campaign. The move it
  belonged to had completed, so the retry was safe.

## Rows changed from the guides' commands

Each is also written in that route's `commands.sh`.

- **Figures 2, 3, 4**: the two-column pins are converted with `four_columns.py` (copied as
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/tools/four_columns_9561b3edf.py`), which adds `seg_roi_extend_dim_edges=False`.
  The converted copies are `<route>/params/*_4col.csv`.
- **S10 A, variant F**: `seg_tile_grid=anchored` instead of the guide's `cellpose`, to match the local rerun (the
  October sweep had no tile-grid row, so main filled `anchored`); `seg_roi_extend_dim_edges=True` written out;
  `label_free_model_dir=models/labelfree`.
- **S1**: the compat CSVs of the local rerun; the ND2 path points at the workspace copy; the black-reference and
  label-free models are uploaded; run 3 moves run 1's C2/C3 label-free output aside and passes `--force`.
- **Figure 6, Table S3**: none.
- **Figure 1 panel B / Figure 2 F2-L and Figure 3 F3-L preprocessing**: the pins and file lists went to `plan`
  unchanged. `--alias '\\allen=<mount>'` was used as printed, with `<mount>` a tree of symlinks that spells the
  `\\allen` paths and points at copies downloaded from the public S3 URLs (FMS objects; the cluster gets HTTP 403 for
  them). F3-L's second pin was planned with the first plan's rewritten file list and no `--upload-from-filelist`, so
  the 255.9 GB ND2 was uploaded once (guide problem 8). Two `df` lines were added to each job spec, as a diagnostic.
  The local baselines ran the guides' headless commands on GPU 0 only (issue #869).

## Routes not run

- **Figure 5 from raw.** It does not fit the workspace storage. The raw stitched series is 718 GiB, and its stage
  outputs take about 311 GiB more (Raw_Crop 100, FixedOffsetCorrected_Crop 82, + attenuation 75, denoised 48,
  segmented 2, tracked 4; measured on the published run's folders). That is about 1,030 GiB at the peak, against
  825 GiB free on 2026-11-01 (8.2 of 9.0 TiB used, storage shared with other projects). Running fewer timepoints at
  a time is not the same run: the z-attenuation time model (`zatt_time_model=auto`) is fitted across all 200
  timepoints.

Uploads and fetches on 11-01 ran at ~273–300 MB/s up and ~105–135 MB/s down.

## Guide problems this found (fixed in the guides on 2026-11-01)

1. The Figure 2–4 Beaker commands passed the two-column pins, which `bfs batch` refuses; `bfs tune analyze` accepts
   them, so only the migration check shows it.
2. The S10 command's `--set label_free_model_dir=` breaks segmentation on main.
3. The S1 raw ND2's public URL is unreachable from the cluster (HTTP 403).
4. The single Figure 2–4 commands leave out the replacement cases (F2-L-S23, F3-L-S14, F3-L-S24).
5. `BEAKER.md` and `beaker_run.py` defaulted to the `568fced4e` image, which predates #864.
6. `run` uploads every input again with `s3 cp`, and `fetch` syncs the uploaded inputs back; Figures 2–4 used an
   outputs-only fetch (`fetch_outputs` in their `commands.sh`).

Found by the 11-01 preprocessing routes (fixed in the guides the same day):

7. The Figure 1–4 guides said the F2-L ND2 and the black references are not FMS files and need `\\allen`. All of
   them are FMS files with public S3 copies; an FMS file-name search found them, and the `\\allen` black-reference
   folders are empty.
8. The Figure 3 F3-L Beaker loop planned both pins with `--upload-from-filelist`, so the second `run` would upload
   the 255.9 GB ND2 again.
9. The preprocessing routes name the paper pins, which on main do not reproduce the published z-attenuation (above).
   The guides now say so and point at the `*_main.csv` pins.

## Tools

[`tools/`](tools/), run on the workstation:

- `ws_active.py`, `job_info.py`, `wait_final.sh`, `watch.py`: workspace and job status;
- `cmp_masks.py`, `seg_compare.py`, `summarize_tsv.py`, `s14_s24_compare.py`: mask comparisons;
- `track_compare.py`, `track_identity.py`, `label_perm.py`: tracking comparisons;
- `check_params.py`, `preflight_seg.py`: the CPU checks before each submit;
- `img_stats.py`, `cmp_files.py`: image and file comparisons of the preprocessing routes;
- `diff_params.py`, `local_from_plan.py`: compare a Beaker plan's CSV and file list with the local run's, and map a
  plan's rewritten rows back to local paths;
- `spec_add_df.py`: adds the diagnostic `df` lines to a job spec.

The Figure 2 `commands.sh` named a `tools/fig2_compare.py` that never existed; its `compare.out` came from
`seg_compare.py fig2`, and the record was corrected on D: before it was copied here.
