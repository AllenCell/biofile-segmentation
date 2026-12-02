# Public data manifest of the BFS2 paper

Built 2026-11-17 (UTC). This manifest lists every raw source behind the display items of the BFS2 manuscript
(Figures 1-7, Figures S1-S14, Tables S1-S5, the graphical abstract and Video S1), the models trained for it, and
the workflow recipes. Each public raw file is identified by its public URL, size, S3 ETag, Last-Modified time and
S3 version id. A sha256 is given only where an earlier run had already recorded one.
No raw file was downloaded or hashed to build this manifest.

[`public_data_manifest.csv`](public_data_manifest.csv) is a byte copy of the manifest published on the paper's data
archive as `00_index/public_data_manifest_20261206.csv` (sha256 `c58e4fcd64eb4568549d2ea8a0f0b271b7aea981dc1c2ecf6e4bb7e5c97f93e0`). That version
is the 2026-11-17 manifest with these updates (the archive's `00_index` keeps only the current version and its
`public_data_manifest_README_20261206.md`; the earlier dated copies were moved out of it):
- the recipe examples, and the label-free benchmark's raw data;
- the 1,601 lattice tile and concatenated CZI rows moved to
  [`public_data_manifest_provenance.csv`](public_data_manifest_provenance.csv), because no BFS run read them;
- the Figure 5 OME-Zarr store added, as the copy to deposit;
- 125 figure-asset rows from `datasets.csv` (`asset_<dataset_id>`, role `figure_asset`, `public_status` `vast_only`): the
  processed datasets the display items are composed from, on the VAST archive;
- three of them recounted (2026-12-04 update): `asset_F_final_figures`, `asset_F_final_figures_jobs` and
  `asset_F_seg_boundary_alignment` now count the two S3/S5 manifests and the 8 published Figure 2 reference masks
  that `regen/jobs/fig2_4/post.py fig3` reads, archived on 2026-12-01.
- location notes of 7 rows rechecked against the archive index (2026-12-05 update): two rows' `notes` change here
  (`ann_fig6_finetune_train_v5`, `ann_s3_s5_debris_ledger`); the rest is in the internal companion.

It is the authoritative list of raw sources. [`raw_data_manifest.csv`](raw_data_manifest.csv) does not list sources of its own: each of its rows names
one `source_id` of this manifest and says how one display item uses it (panels, scenes, the parameter CSV and file list,
the BFS stages and the guide). [`common/check_manifests.py`](common/check_manifests.py) checks that the two agree, and
[`fetch_raw.py`](fetch_raw.py) lists, checks and downloads the sources from this manifest
([QUICKSTART.md](QUICKSTART.md#the-raw-files)).

## Files

| File | Contents |
|---|---|
| `public_data_manifest.csv` | 866 rows (741 raw sources and 125 figure assets), one per object (a folder, zip or annotation set counts as one row). Public columns only: no storage paths and no internal file ids. |
| `public_data_manifest_README.md` | This file. |

All files are UTF-8 with LF line endings. The CSV uses RFC 4180 quoting, and a cell holding several values separates them with `; ` or ` | `.
Rows are sorted by primary role, then by the first display item they serve, then by `source_id`.

The Allen Institute keeps an internal companion with the same rows and four more columns (storage locations, the
file id in the Allen Institute's file management system (FMS), the plate barcode and the evidence for each value). It is not part of this repository.

## Columns

| Column | Meaning |
|---|---|
| `source_id` | Stable row id. For rows found in both inventories, the figures inventory's id is used. |
| `file_name` | Object name. A folder or annotation set is described in words. |
| `public_url` | Anonymous HTTPS URL. For S3 objects: `https://s3.us-west-2.amazonaws.com/production.files.allencell.org/<key>`, percent-encoded (spaces become `%20`). For external sources: the provider's URL. Empty when there is no public copy yet. |
| `size_bytes` | `Content-Length` from the HEAD request. For a row with no public object, the recorded size when it is a single number. |
| `s3_etag` | S3 ETag without quotes. A `-N` suffix marks a multipart upload: that ETag is not an MD5 of the file content, but it does identify this upload. For the Cell Tracking Challenge zips, this column holds that web server's HTTP `ETag` header instead. |
| `s3_last_modified` | `Last-Modified` from the same HEAD, in ISO 8601 UTC. |
| `recorded_sha256` | A sha256 recorded by an earlier run or receipt. Never computed for this manifest. Multi-file rows name the file each hash belongs to. |
| `role` | Role tokens, most specific first: `black_reference`, `raw_acquisition`, `external_public_dataset`, `ground_truth_annotation`, `training_data`, `evaluation_data`, `recipe_example`. A token may carry a qualifier in parentheses. |
| `modality`, `microscope`, `objective`, `sample`, `acquisition_date` | Descriptive metadata. Where a value is suffixed `(FMS ...)` it was read from the Allen file management system (FMS) record. Values marked *inferred* were not read from file metadata. |
| `scenes_used`, `timepoints_used`, `channels_used` | What the figures and models actually use. When the two inventories differ, the models inventory's text follows `\| models:`. |
| `used_by_figures` | Display items, in manuscript order. The qualifier `(indirect)` means the file trained a model whose output the item shows. `(plate container only)` means the file belongs to the plate's file list but its scene was not segmented. |
| `used_by_models` | Models this file trained or evaluated: the figures inventory's description first, then, after `\|`, the model names used by the model summary below. |
| `used_by_recipes` | BFS workflow recipes that use the file as their example dataset. |
| `public_status` | `public_s3`: the object answers an anonymous HEAD in the public Allen bucket. `external_public`: it is public at a third-party site. `not_public_yet`: it has no public copy. |
| `notes` | Free-text caveats. Sentences carrying internal references (storage paths, issue and PR numbers, file names of internal records) were removed, and rows with no public object have notes written for this manifest. |
| `s3_version_id` | S3 `VersionId` from the HEAD request. It pins the exact object version. |
| `public_url_check` | Result and UTC time of the check: `HEAD 200 on 2026-11-17 (...)`, or `no public URL`. |

The columns `s3_version_id` and `public_url_check` were added after `notes`. Every column requested for the public file keeps its order.

## Agreement with raw_data_manifest.csv

`python3 -I reproducibility/common/check_manifests.py` (add `--vast` to compare the bytes with the archive copy) fails
when the two tables disagree: a row without a known `source_id`, a URL, size, URL check or sha256 that differs, a
display item the source's `used_by_figures` does not name, a qualifier that differs (`(plate container only)` is
Figure 7's `in_figure=no`, `(earlier versions only)` is a `panels` value starting `earlier versions only`), or a raw
source (role `raw_acquisition`, `black_reference` or `external_public_dataset`) that the manifest names for a display
item with no `raw_data_manifest.csv` row for that item. Use that is only `(indirect)` (files that trained a model the
item shows) needs no row, and the 1,600 lattice tile CZIs and the concatenated CZI are covered by the rows of the
stitched OME-TIFF folder they were stitched into.

**Known gap of the 2026-11-17 manifest.** Table S4 carries the Figure S9 segmentation scaling rows, and row s3 of
S9 is scene S0 of `nikon_3500008161_20251118_hi`, but that source's `used_by_figures` names Figure S9 and not
Table S4. The check prints this as a known gap rather than failing. The published CSV is not edited in place; a
corrected copy would be published under a new name.

## How the public objects were checked

- **S3 objects:** all 2,260 were checked with an anonymous `aws s3api head-object --bucket production.files.allencell.org --key <key> --no-sign-request --region us-west-2`, 16 at a time, between 2026-11-17T07:03:33Z and 07:04:45Z.
  - **0 failures:** every object returned 200. Together they total 32,793,904,213,664 bytes. Each has a `VersionId`, the storage class is INTELLIGENT_TIERING, and no object carries user metadata. The FMS file id is therefore not published in the S3 metadata and is left out of the public file.
  - **The URL strings themselves:** every `public_url` in the CSV was also requested with an anonymous `curl -sI` between 07:16:27Z and 07:16:46Z. All 2,260 returned 200 with the same `Content-Length` and `ETag`, so the percent-encoding is correct.
- **External URLs:** the 20 Cell Tracking Challenge zips, the CTC home page and the HOCT preprint page were checked with `curl -sI -L` and a generic user agent, without credentials, between 07:05:01Z and 07:05:20Z.
  - **0 failures:** every URL returned 200. The CTC zips total 390,533,462,429 bytes.
- **Size mismatches: 0.** Every `Content-Length` was compared with every size on record:
  - each size recorded in the two inventories;
  - the FMS file size;
  - for 2,089 of the 2,260 objects, the HEAD the inventories made a few hours earlier (2026-11-17T06:35Z and 2026-11-16). The other 171 are the ZSD CZIs below, which had no S3 key before.
- **ETag and Last-Modified changes since those earlier HEADs: 0 and 0.**
- **FMS file id checks: 0 disagreements.** Each S3 key encodes its FMS file id: the key's 3-character folders, in reverse order, spell the id. That id was compared with every FMS id the inventories recorded.
- **171 raw files resolved by file name.** These ZSD 20x time-lapse CZIs train the ZSD_20x_air base label-free models, and the models inventory had no S3 key for them. They were matched to their FMS records through a read-only FMS query by plate barcode (3500008393 and 3500008386), and every file name had exactly one match. All of them are public.

## Counts

866 rows: 741 raw sources (695 `public_s3`, 23 `external_public`, 23 `not_public_yet`) and 125 figure assets
(`vast_only`). The table below counts the 2,303 rows of the 2026-11-17 version, before the 1,601 lattice tile rows
moved to the provenance file; the nine rows added at 19:00 that day are seven Nikon ND2s of the 40x recipe examples
(`raw_acquisition`, `public_s3`) and the two EMT release rows (`external_public_dataset`, `external_public`).

| Primary role | Rows | public_s3 | external_public | not_public_yet |
|---|---:|---:|---:|---:|
| raw_acquisition | 2,260 | 2,255 | 0 | 5 |
| black_reference | 5 | 5 | 0 | 0 |
| external_public_dataset | 21 | 0 | 21 | 0 |
| ground_truth_annotation | 14 | 0 | 0 | 14 |
| evaluation_data | 3 | 0 | 0 | 3 |
| **total** | **2,303** | **2,260** | **21** | **22** |

A row's primary role is its first role token. These are the rows carrying each token anywhere in `role`:

| Role token | Rows |
|---|---:|
| raw_acquisition | 2,265 |
| black_reference | 5 |
| external_public_dataset | 21 |
| ground_truth_annotation | 34 |
| training_data | 437 |
| evaluation_data | 296 |
| recipe_example | 5 |

## Sources not yet public (`not_public_yet`)

None of these has a public copy, so each needs a deposit before publication: an FMS upload, which makes the file public in the Allen bucket, or another route the authors choose.

| source_id | What it is | Display items | Where it is held now |
|---|---|---|---|
| `lls_3500008842_stitched_tp100_299` | stitched_with_metadata/stitched_TP100_stitched.ome.tif ... stitched_TP299_stitched.ome.tif (200 externally ... | Figure 1; Figure 5; Figure S9; Figure S11; Figure S12; Figure S14; Table S3; Table S4; Video S1; Graphical abstract | internal archive (two copies) |
| `calib_argolight_slpm115_nikon1_20250923` | Nikon1_ArgoPower_SLPM115_20250923.csv (Argolight ArgoPower export; plus the derived Nikon1_10X_power_conver... | Figure 2; Figure 3; Figure 4; Table S1 | author workstation only |
| `liberali_w1p11_roi00_fused_omezarr` | fused.ome.zarr (W1-P11 roi00; OME-Zarr directory, 8,246 files) | Figure 6; Figure S10; Table S4 | internal archive (external owner) |
| `rec_s11_video_s1_screen_recording` | page@cd3c42e674d3c93c6e2e0ea9aa0d5121.webm (raw 31-minute Playwright screen recording) + full stills rec/fr... | Figure S11; Video S1 | internal archive |
| `rec_s12_data_viewer_screenshots` | data_viewer_screenshots_2026-11-12/{A1,A2,B,C,D,E}.png + receipt.json (crops; full frames not kept) | Figure S12 | figures repository |
| `ann_fig5_lattice_review` | Fig 5 human lineage review: reviewer sheets (user_annotations, 6 files) and curator verdict sheets ANNOTATE... | Figure 1; Figure 5; Figure S12; Table S3 | internal archive + figures repository |
| `annot_8816_mitotic_20260814_083239` | mitotic_annotations_20260814_083239.csv (1,409 training objects) | Figure 1 | not located |
| `labels_caax_finetuning_3d_flows` | CAAX_FineTuning/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows (C0 cell + C1 nucle... | Figure 1; Figure 3; Figure 4 | author workstation (3 files in the internal archive) |
| `labels_h2b_nuclei_train_cp_masks` | Training/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train/*_cp_masks.tif (25 files, dated ... | Figure 2; Figure 4; Table S1; Table S2 | author workstation only |
| `ann_fig6_finetune_train_v5` | train_v5/ (18 hand-corrected whole frames liberali_T00NN_whole.tif + _whole_masks.tif; 37 files) | Figure 6 | author workstation only |
| `ann_fig6_gold_reference` | Fig 6 gold reference: goldmask_fix10 (251 files), gold_v7_divisions.json, founder_reference.json, curated l... | Figure 6 | internal archive |
| `ann_fig7_mitotic_phase` | Fig 7 mitotic-phase annotations: mitotic_annotations_20261110_150913.{csv,json} (headline), earlier exports... | Figure 7 | internal archive + figures repository |
| `ann_s3_s5_debris_ledger` | excluded_objects.csv / hand_reviewed_exclusions.csv (human debris and fragment decisions) + review crops ap... | Figure S3; Figure S5 | author workstation only (crops); ledger in an older figures-repo commit |
| `ann_s5_membrane_perimeter_rounds` | human membrane perimeter markings, rounds 1 and 2 (BFS_membrane_perimeter_review_20261023, BFS_membrane_per... | Figure S5 | internal archive |
| `annot_3500007355_debug` | mitotic_3class_annotations_20260512_121436/_124046.json (274-397 objects, S12) | none | author workstation only |
| `annot_lattice_20260220_aics61_h2b` | mitotic_3_class_annotations_20260613_145549/_203206, 20260614_081455/_165143.json (287-2,281 objects, S0) | none | author workstation only |
| `annot_no_batch_norm_multiclass_mitotic_20260719_095432` | multiclass_mitotic_annotations_20260719_095432.json (718 objects, 10 scenes) | none | author workstation only |
| `annot_project_3p13_wininstaller_allscenes_gui` | annotations_20260329_214618.json (338, S0); annotations_20260329_215552.json (338, S0); annotations_2026041... | none | author workstation only |
| `labels_labelfree_gold_masks_no_batch_norm` | no_batch_norm_trainingset/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows (19 volumes) | none | author workstation only |
| `ref_fig2_fig3_restored_cpdino` | restored cpdino predictions used as the Figs 2/3 reference (50 + 50 scenes) | Figure 2; Figure 3; Figure 4; Table S1; Table S2 | author workstation only |
| `syn_ooc_tile_r6` | synthetic nuclei tile tile_r6 (300 nuclei) repeated/zoomed: z<k> ladders, 512-tile 155 Gvox frames, 33x10x1... | Figure S8; Table S4 | generated; large frames deleted (generator inputs in the internal archive) |
| `syn_tracking_ladder_50k_1m` | synthetic ten-frame series syn{50k,100k,250k,500k,1000k} + control ctl1000k_r7 (generated by gen_synth.py; ... | Figure S8; Figure S14; Table S4 | generated; images deleted |

Notes on this table:
- **Lattice series:** for `lls_3500008842_stitched_tp100_299` (the Figure 5 lattice inputs), every parent tile CZI and the concatenated CZI are public (`lls_3500008842_*` rows). Only the stitched OME-TIFFs are missing.
- **Liberali OME-Zarr:** `liberali_w1p11_roi00_fused_omezarr` belongs to the Liberali laboratory, and its access route is an open author decision.
- **Synthetic sets:** the two synthetic rows hold generated data, not acquisitions.

## Models whose training-data provenance is unrecorded

Source: the model inventory (45 rows).

**No training record of any kind found:**

- `cpsam_20250926_160202`: Cellpose 4 nuclear fine-tune. No current display item (historical low-power reference masks).
- `cpsam_20250930_083829`: Cellpose 4 cell fine-tune. Used for the Figure 1C cell masks. Its outputs are the training labels of all four CAAX_cell_3D_compare checkpoints and the gold masks of the label-free cell runs.
- `anm_v2`: CytoDL label-free model. Present only in the 2.38.0 Windows installer; no config.
- `acm_v3`: CytoDL label-free model. Present only in the 2.38.0 Windows installer; no config.
- `Nikon_40x_WI_cytodl_v2_beta nuclei`: CytoDL label-free model. Present only in the 2.38.0 Windows installer; no config.

**Partly recorded, with a gap in the training data:**

- `H2B_3D_compare_{cpsam,cpsam_v2,cpdino,cpdino-vitb}`: The scene split is recorded (23 training scenes of 3500008161, with S4 and S13 held out; 6,573 objects), but how the 25 training masks were made is not. The split table and the masks are not deposited.
- `CAAX_cell_3D_compare_{cpsam,cpsam_v2,cpdino,cpdino-vitb}`: The command and split are recorded, but the labels are outputs of `cpsam_20250930_083829`, which has no training record.
- `random_forest_classifier_20260814_084058 (Figure 1C classification)`: Its pickle names a 3500008816 annotation file of 1,409 objects that was not located, so its scene list is unknown.
- `fig7_intermediate_denoised_mitotic_classifier`: Its proposals and review sheets are archived, but the model file itself was not identified.
- `Nikon_40x_WI_case0-3 (nuclei, cell) and ZSD_20x_air (nuclei, cell)`: These CytoDL base models were trained outside BFS. Their training data is known only from the config beside each checkpoint, and the match between checkpoint and config was not verified. ZSD nuclei was resumed from a base whose data is unknown.

**External pretrained models:** the Cellpose 4 built-ins (cpsam, cpsam_v2, cpdino, cpdino-vitb), Cellpose 3 denoise_cyto3, MegaSeg and HOCT general_v1. Their training data is the upstream authors' and is not inventoried here.

## Recipes without an example dataset

Source: the recipe inventory. The example datasets will be chosen on 2026-11-17; none is proposed here.

- `zeiss-20x-labelfree-epithelium`: no recipe folder and no dataset (status: none (no recipe folder)).
- `fixed-cell-immunostain`: no recipe folder and no dataset (status: none (no recipe folder)).

Related: `mitotic-classification` has a dataset (the 2026-02-20 lattice CZI) but is still a draft with no validation run. All eight recipes that name a dataset point at objects that answered an anonymous HEAD with 200 on 2026-11-17, although each `recipe.json` says `public: false`.

## Display item -> source_ids

Rows whose `used_by_figures` names the item. Ids that differ only in their numbers are collapsed into a range, with a row count, so the CSV is the exact list.
Qualifiers are shown in brackets. For the lattice tiles, Figures S9 and S14 use timepoint TP200 only, so only the TP200 tiles list those two items. The stitched folder row lists them as well.

| Display item | Rows | source_ids |
|---|---:|---|
| Figure 1 | 1,628 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `nikon_3500008816_B2_1`; `br_nikon0_20260622`; `br_nikon1_20251118`; `br_nikon1_20260428`; `ann_fig5_lattice_review`; `annot_8816_mitotic_20260814_083239`; `labels_caax_finetuning_3d_flows` <br> **[indirect, 17 rows]:** `nikon_3500008807_001_B2-1`; `nikon_3500008807_002_B2-2`; `nikon_3500008807_004_B2-4`; `nikon_3500008807_005_B2-5`; `nikon_3500008807_003_B2--3`; `nikon_{3500008811-3500008817}_{001-005}_B2_{1-5}` (7 rows); `nikon_3500008816_B2_2`; `nikon_3500008816_B2_3`; `nikon_3500008816_B2_4`; `nikon_3500008816_B2_5`; `br_nikon0_20260616` |
| Figure 2 | 7 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `calib_argolight_slpm115_nikon1_20250923`; `br_nikon1_20251118`; `br_nikon1_20260428`; `labels_h2b_nuclei_train_cp_masks`; `ref_fig2_fig3_restored_cpdino` |
| Figure 3 | 7 | `nikon_3500008161_20251118_hi`; `calib_argolight_slpm115_nikon1_20250923`; `nikon_3500008161_20251118_lo`; `br_nikon1_20251118`; `br_nikon1_20251119`; `labels_caax_finetuning_3d_flows`; `ref_fig2_fig3_restored_cpdino` |
| Figure 4 | 10 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `nikon_3500008161_20251118_lo`; `calib_argolight_slpm115_nikon1_20250923`; `br_nikon1_20251118`; `br_nikon1_20260428`; `br_nikon1_20251119`; `labels_caax_finetuning_3d_flows`; `labels_h2b_nuclei_train_cp_masks`; `ref_fig2_fig3_restored_cpdino` |
| Figure 5 | 1,603 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `ann_fig5_lattice_review` |
| Figure 6 | 3 | `liberali_w1p11_roi00_fused_omezarr`; `ann_fig6_finetune_train_v5`; `ann_fig6_gold_reference` |
| Figure 7 | 381 | `nikon_3500008816_B{2-11}_{1-88}` (88 rows); `nikon_3500008816_{284-353}_F{3-11}_{284-353}` (70 rows); `nikon_3500008816_{354-383}_G{7-11}_{354-383}` (30 rows); `nikon_3500008816_C{2-11}_{89-148}` (57 rows); `nikon_3500008816_D{2-4}_{149-166}` (18 rows); `br_nikon0_20260622`; `ann_fig7_mitotic_phase` <br> **[plate container only, 116 rows]:** `nikon_3500008816_{167-209}_D{4-11}_{167-209}` (43 rows); `nikon_3500008816_{210-274}_E{2-11}_{210-274}` (65 rows); `nikon_3500008816_{275-282}_F{2-3}_{275-282}` (8 rows) |
| Figure S1 | 20 | `nikon_3500008832_20260623_tom20`; `br_nikon0_20260622` <br> **[indirect, 18 rows]:** `nikon_3500008161_20251118_hi`; `nikon_3500008807_001_B2-1`; `nikon_3500008807_002_B2-2`; `nikon_3500008807_004_B2-4`; `nikon_3500008807_005_B2-5`; `nikon_3500008807_003_B2--3`; `nikon_{3500008811-3500008817}_{001-005}_B2_{1-5}` (7 rows); `nikon_3500008816_B2_2`; `nikon_3500008816_B2_3`; `nikon_3500008816_B2_4`; `nikon_3500008816_B2_5`; `br_nikon0_20260616` |
| Figure S2 | 4 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `br_nikon1_20251118`; `br_nikon1_20260428` |
| Figure S3 | 5 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `br_nikon1_20251118`; `br_nikon1_20260428`; `ann_s3_s5_debris_ledger` |
| Figure S4 | 4 | `nikon_3500008161_20251118_hi`; `nikon_3500008161_20251118_lo`; `br_nikon1_20251118`; `br_nikon1_20251119` |
| Figure S5 | 6 | `nikon_3500008161_20251118_hi`; `nikon_3500008161_20251118_lo`; `br_nikon1_20251118`; `br_nikon1_20251119`; `ann_s3_s5_debris_ledger`; `ann_s5_membrane_perimeter_rounds` |
| Figure S6 | 6 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `nikon_3500008161_20251118_lo`; `br_nikon1_20251118`; `br_nikon1_20260428`; `br_nikon1_20251119` |
| Figure S7 | 20 | `ctc_bf-c2dl-hsc`; `ctc_bf-c2dl-musc`; `ctc_dic-c2dh-hela`; `ctc_fluo-c2dl-huh7`; `ctc_fluo-c2dl-msc`; `ctc_fluo-c3dh-a549`; `ctc_fluo-c3dh-a549-sim`; `ctc_fluo-c3dh-h157`; `ctc_fluo-c3dl-mda231`; `ctc_fluo-n2dh-gowt1`; `ctc_fluo-n2dh-simplus`; `ctc_fluo-n3dh-simplus`; `ctc_fluo-n2dl-hela`; `ctc_fluo-n3dh-ce`; `ctc_fluo-n3dh-cho`; `ctc_fluo-n3dl-dro`; `ctc_fluo-n3dl-tric`; `ctc_phc-c2dh-u373`; `ctc_phc-c2dl-psc`; `ext_ctc_published_hidden_test_scores` |
| Figure S8 | 4 | `ctc_fluo-n3dh-ce`; `ctc_fluo-n3dl-trif`; `syn_ooc_tile_r6`; `syn_tracking_ladder_50k_1m` |
| Figure S9 | 12 | `lls_3500008842_TP200_tile0_deskewed`; `lls_3500008842_TP200_tile1_deskewed`; `lls_3500008842_TP200_tile2_deskewed`; `lls_3500008842_TP200_tile3_deskewed`; `lls_3500008842_TP200_tile0_raw`; `lls_3500008842_TP200_tile1_raw`; `lls_3500008842_TP200_tile2_raw`; `lls_3500008842_TP200_tile3_raw`; `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `nikon_3500008161_20251118_hi`; `br_nikon1_20251118` |
| Figure S10 | 21 | `nikon_3500008816_B2_1`; `liberali_w1p11_roi00_fused_omezarr`; `br_nikon0_20260622` <br> **[indirect, 18 rows]:** `nikon_3500008161_20251118_hi`; `nikon_3500008807_001_B2-1`; `nikon_3500008807_002_B2-2`; `nikon_3500008807_004_B2-4`; `nikon_3500008807_005_B2-5`; `nikon_3500008807_003_B2--3`; `nikon_{3500008811-3500008817}_{001-005}_B2_{1-5}` (7 rows); `nikon_3500008816_B2_2`; `nikon_3500008816_B2_3`; `nikon_3500008816_B2_4`; `nikon_3500008816_B2_5`; `br_nikon0_20260616` |
| Figure S11 | 1,603 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `rec_s11_video_s1_screen_recording` |
| Figure S12 | 1,604 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `rec_s12_data_viewer_screenshots`; `ann_fig5_lattice_review` |
| Figure S13 | 4 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `br_nikon1_20251118`; `br_nikon1_20260428` |
| Figure S14 | 12 | `lls_3500008842_TP200_tile0_deskewed`; `lls_3500008842_TP200_tile1_deskewed`; `lls_3500008842_TP200_tile2_deskewed`; `lls_3500008842_TP200_tile3_deskewed`; `lls_3500008842_TP200_tile0_raw`; `lls_3500008842_TP200_tile1_raw`; `lls_3500008842_TP200_tile2_raw`; `lls_3500008842_TP200_tile3_raw`; `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `nikon_3500008161_20251118_hi`; `syn_tracking_ladder_50k_1m` |
| Table S1 | 9 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `nikon_3500008161_20251118_lo`; `calib_argolight_slpm115_nikon1_20250923`; `br_nikon1_20251118`; `br_nikon1_20260428`; `br_nikon1_20251119`; `labels_h2b_nuclei_train_cp_masks`; `ref_fig2_fig3_restored_cpdino` |
| Table S2 | 8 | `nikon_3500008161_20251118_hi`; `nikon_3500008568_20260501_lo`; `nikon_3500008161_20251118_lo`; `br_nikon1_20251118`; `br_nikon1_20260428`; `br_nikon1_20251119`; `labels_h2b_nuclei_train_cp_masks`; `ref_fig2_fig3_restored_cpdino` |
| Table S3 | 1,603 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `ann_fig5_lattice_review` |
| Table S4 | 1,608 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `nikon_3500008816_B2_1`; `liberali_w1p11_roi00_fused_omezarr`; `ctc_fluo-n3dh-ce`; `ctc_fluo-n3dl-trif`; `syn_ooc_tile_r6`; `syn_tracking_ladder_50k_1m` |
| Table S5 | 21 | `nikon_3500008807_001_B2-1`; `nikon_3500008807_002_B2-2`; `nikon_3500008807_004_B2-4`; `nikon_3500008807_005_B2-5`; `nikon_3500008807_003_B2--3`; `nikon_{3500008811-3500008817}_{001-005}_B2_{1-5}` (9 rows); `nikon_3500008816_B2_1`; `nikon_3500008816_B2_2`; `nikon_3500008816_B2_3`; `nikon_3500008816_B2_4`; `nikon_3500008816_B2_5`; `br_nikon0_20260616`; `br_nikon0_20260622` |
| Video S1 | 1,603 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `rec_s11_video_s1_screen_recording` |
| Graphical abstract | 1,607 | `lls_3500008842_TP{100-299}_tile{0-3}_deskewed` (800 rows); `lls_3500008842_TP{100-299}_tile{0-3}_raw` (800 rows); `lls_3500008842_concatenated_tp100_299`; `lls_3500008842_stitched_tp100_299`; `nikon_3500008568_20260501_lo`; `nikon_3500008832_20260623_tom20`; `br_nikon1_20260428` <br> **[earlier versions only, 2 rows]:** `nikon_3500008161_20251118_lo`; `br_nikon1_20251119` |

**262 rows serve no display item:**
- training data of the base label-free models (ZSD_20x_air, Nikon_40x_WI_case*);
- annotations behind classifiers bundled with the installer;
- the recipe example datasets;
- a few label-free training references.

## Merging

The manifest merges two inventories:
- the figures inventory: 2,040 rows, with the 1,643-row additions file as a subset;
- the models and recipes inventory: 514 rows.

Rows were joined on the S3 key or the external URL.
Four object pairs had no shared key and were joined by hand, because both inventories describe the same object: liberali_w1p11_roi00_fused_omezarr = liberali_raw_omezarr; ann_fig6_gold_reference = annot_liberali_gold; ann_fig6_finetune_train_v5 = annot_liberali_train_v5; ann_fig7_mitotic_phase = annot_8816_mitotic_20261110_150913.
The fallback join on file name plus size found 0 further duplicates.
For merged rows:
- `used_by_*` and `role` are unions;
- descriptive columns take the figures inventory's FMS-based value and fall back to the models inventory's.

## Unresolved metadata disagreements

These were carried over from the inventories and need the author:
- **3500008568:** its FMS Instrument is Nikon-0, while the BFS guides call it the Nikon1 acquisition.
- **3500008832:** its FMS Instrument is Nikon-2, while the Figure S1 guide says Nikon0.
- **Imaging dates:** 169 files carry an FMS Imaging Date one day after the date in their file name (plates 3500008816 and 3500008807, among others). `acquisition_date` shows both.
- **Lattice plate 3500008842:** FMS lists the condition '3D Rapamycin 100 nM', which the manuscript does not mention.

