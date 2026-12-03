# Supplementary Figure S5 and the membrane perimeter review: CAAX cell boundaries, shape and human perimeters

**What these two documents are.** Neither makes an accuracy claim.

- **Figure S5** (`figures/supp_figure_5.pdf`, 3 pages) is labelled a *review draft*. Pages 1–2 (panels A–E) are the
  archived whole-mask boundary and shape curves for the Figure 3 CAAX masks, scored against a restored-image ridge
  map by an automatic edge selector that has **not** passed validation. Page 3 (panels F, G) compares the masks with
  human-marked membrane points.
- **The membrane perimeter review** (`figures/membrane_perimeter_review.pdf`, 3 pages) is a development review. Page 1
  holds the same human comparison as S5 page 3 (here labelled A, B). Pages 2–3 (C) show eight native image examples.

Both documents use the same **8 CAAX stacks**: F3-H-S00, S07, S13, S17 (1,120 mW/cm²) and F3-L-S00, S08, S12, S18
(140 mW/cm²). Both also use the **published Figure 3 masks and preprocessed images**. Everything upstream of those
masks (acquisition, preprocessing, the four fine-tuned models, the restored-cpdino reference) is documented in
[`../fig3_caax/README.md`](../fig3_caax/README.md) and is not repeated here.

**Since 2026-10-30 both documents are regenerated.** The Figure 3 masks were regenerated on BFS main `defadd9e6`
([`../regen_main/`](../regen_main/README.md#results-of-the-republish-run)). S5 pages 1–3 and the review were
recomputed on them and published in bfs-paper-figures PR #17, merged as `4955410`. That merge's `supp_figure_5.pdf`
has sha256 `5a2c2825…` and `membrane_perimeter_review.pdf` has `e6787c10…`. How each step was redone, and what
changed, is in [Regeneration](#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30). The sections before it
describe the originally published documents (figures `958e372`) and stay as their record. Neither document was rerun
on BFS main `1f79d49aa` (v2.41.0); what that means for each route is in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

In WSL, `F:\` is `/mnt/f/`. Every source location below is read-only.

## Regenerate: three tiers

- **Figures repository:** [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
  `fcd6c8ee3e760b5063f4b5e72b7c24b50e1d5b18` (`FIGREPO_COMMIT`). Tier-1 commands run in `$FIGREPO` as
  `uv run --frozen --extra images bfs-figures <target>` ([setup](../QUICKSTART.md#1-set-up-once)).
- **Inputs:** under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows `\\allen\aics\bfs\BFS_paper_2026`); raw acquisitions from their S3/FMS URLs
  ([`fetch_raw.py`](../fetch_raw.py)). [QUICKSTART.md](../QUICKSTART.md#3-every-display-item-three-tiers) has the same
  rows for every display item.
- **How to read the rest of this guide.** It was written on the workstation. The folders it names are given at
  their VAST location; a path that still begins with a drive letter is a workstation folder that was not archived,
  and no tier reads it. `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/<folder>` stands for a folder split across the figure group's kinds of subfolder.
  Commits of the earlier figures repository (`958e372`, `4955410`, `b9e05d5`, `3cc50a8` and others) and hashes of
  published files given for dates before 2026-11-16 record past checks; they are not instructions. Recorded outputs
  are cited at their VAST path under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. Sections that call the
  route from raw data "tier 2" use the earlier two-tier split; in the table below that route spans tiers 2 and 3.

| Item | Tier 1: committed tables (CPU) | Tier 2: processed outputs on VAST | Tier 3: full reprocessing |
|---|---|---|---|
| Figure S5 | `bfs-figures supp-figure-5`, 26 s; with the comparison: `verification/tier1.sh` | In `$FIGREPO`: `uv run python scripts/rebuild_from_vast.py --only boundary_alignment perimeter_human` re-derives `data/boundary_alignment_2026-10-15` (its `figure3/` tables) and `data/perimeter_human_2026-10-23` from `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/{s3s5,s5_perimeter,fig2,fig3}` and compares them with the committed copies. **No stager input from BFS**: BFS writes no pre-harmonization cell mask, which the `supp_figure_5` stager needs. CPU reductions `verification/tier2_population.py`, `tier2_replay.py` and `tier2_membrane_cnr.sh` on `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s5_perimeter`, with the original metric tables in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/seg_boundary_alignment_score` | GPU edge metrics: Beaker `fig3_rep_s5` and `s5_s18_h200` (collected; the post step that reduces them exited 1) |
| Membrane perimeter review | `bfs-figures membrane-perimeter-review`, 15 s | `verification/tier2_replay.py` (CPU) from the human perimeters `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/BFS_membrane_perimeter_{review,round2}_20261023`; **no stager** for the human comparison | as S5 |

**Published bytes at `FIGREPO_COMMIT`.** A tier-1 rebuild of this guide's items must give these sha256
(PDF, AI and TIF bytes hold with the Windows Arial files the [README](../README.md#environments-fonts-and-gpu)
lists; another Arial or sans font gives different bytes with the same content). Every display item is in
[`common/figrepo_published.sha256`](../common/figrepo_published.sha256) (`sha256sum -c` format, run in `$FIGREPO`).

| File | sha256 |
|---|---|
| `figures/supp_figure_5.pdf` = `.ai` | `380a8ac99980338fadbef225edf0bae941bef47c2b21358c8f25bac85bb0b455` |
| `figures/supp_figure_5_page1.pdf` | `9a33afa10c905c2987a47fff1c7dd3311da0cee044849c86cc7d15df3efe5dc8` |
| `figures/supp_figure_5_page2.pdf` | `2571f32df11992b774bb8b9f0db37ab13cd34affa92894465250e7f0da8ff7fe` |
| `figures/supp_figure_5_page3.pdf` | `18863de9294f2fef0172313f49cf70bb46b26477093c66c19dc515bf6b5b1842` |
| `figures/membrane_perimeter_review.pdf` = `.ai` | `6ea4c9dd6d8a500a69e6f7b23bc4329a85fe2ba00d463b982a6db6c0ecbbe8e6` |
| `figures/membrane_perimeter_review_page1.pdf` | `42ab2bc7b62ab544b82af5ced74b3f9ca5a06d80b40098f4d0b9e7e7844ee2ec` |
| `figures/membrane_perimeter_review_page2.pdf` | `e2cb18d468fa7b6630f045381062f78362d9a753061743e98177833abcf76f4e` |
| `figures/membrane_perimeter_review_page3.pdf` | `ce7aa4990861980cc70003eaaa506cf3cb0393c84008f0239d6807e521fba304` |

## Where every panel comes from

| Document, page | Panels | Data file(s) in bfs-paper-figures `data/` | Code |
|---|---|---|---|
| S5 p1 | A: edge fraction and lateral \|offset\| vs cell z-centroid. B: the same vs membrane-shell CNR. C: signed offset (nm) vs membrane-shell CNR. The dark curve is the empirical edge ceiling | `boundary_alignment_2026-10-15/figure3/curves.csv` (rows `scoring == restored_image`) | `library/visualize/boundary_alignment_panels.py::render_v2(3, …)` |
| S5 p2 | D: within-object roughness change, restored minus raw, as 4 stack medians per model and irradiance | `boundary_paired_2026-10-22/stack_summary.csv` | `library/visualize/boundary_paired.py::paired_panel` |
| S5 p2 | E: shared-wall \|offset\| and roughness distributions over paired objects | `boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz` (`restored_image`, `paired`) | `boundary_alignment_panels.object_distributions` |
| S5 p3 | F: paired raw/restored mean mask-to-human error per cell plane. G: the same vs cell depth and vs per-edge raw membrane CNR | `perimeter_human_2026-10-23/{boundary_cells,boundary_cnr_bins,paired_edges,all_edges}.csv`, `provenance.json` | `library/visualize/perimeter_human_panels.py::append_human_page` |
| Review p1 | A, B (same as S5 F, G) | same | `perimeter_human_panels.summary_page` |
| Review p2–3 | C: 8 native XY crops (raw and restored) with human points and CPSAM/cpdino outlines | `perimeter_human_2026-10-23/examples.{npz,json}` | `perimeter_human_panels.examples_panel` |

The PSF reference lines (lateral FWHM 0.208 µm, axial 0.868 µm) are read from
`boundary_alignment_2026-09-28/figure3/provenance.json`.

## Tier 1: rebuild from the frozen figures-repo data

Use bfs-paper-figures PR #8, branch `docs/manuscript-review-sync`, head **`958e372ae92762d2ba15a16d0a063737fad42f5e`**.
No GPU and no F: drive is needed.

```bash
cd "$FIGREPO"                                    # at $FIGREPO_COMMIT
uv sync --frozen --extra images                  # --extra images is required: both figures import scikit-image
uv run --frozen bfs-figures supp-figure-5              # -> results/<date>/supp_figure_5/
uv run --frozen bfs-figures membrane-perimeter-review  # -> results/<date>/membrane_perimeter_review/
```

To do the rebuild and every comparison in one go, run
`FIGREPO=<checkout> PUBLISHED=<checkout>/figures bash <BFS checkout>/reproducibility/supp_s5_cell_boundary/verification/tier1.sh`
(call it with `bash`: a fresh clone of the BFS repo does not keep the executable bit).

**`uv sync --frozen` without `--extra images` does not work.** It installs no scikit-image, and both commands then
stop with `ModuleNotFoundError: No module named 'skimage'`.

**Fonts.** `use_crm_style(strict=True)` registers Arial from `/mnt/c/Windows/Fonts`, and both PDFs embed ArialMT
subsets. The files used here are `arial.ttf` (sha256 `5f9f2d81…`) and `arialbd.ttf` (`3680a1bb…`). Without Arial or
Avenir the strict style is meant to refuse the build. A machine with different Arial files may give different PDF
bytes. This was not tested.

**Expected outputs** (all reproduced here, see `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s5_cell_boundary/verification/tier1.out`):

| File | sha256 | Rebuild |
|---|---|---|
| `supp_figure_5.pdf` (= `.ai`) | `b5f4013e2c2661ac4fd2433bdba1e318c2db9aa524f4137823ce1b9cea8c326e` | byte-identical |
| `supp_figure_5_page1.pdf` | `7946909fcd0d6cb9e315f0b8e9c1d3dc2913649b7db642894d03e84ef6a2f0e8` | byte-identical |
| `supp_figure_5_page2.pdf` | `612fb18559a8b3b98c492f5b36e18f6eaa54b0d13701afc3ed55e7fe11188bc6` | byte-identical |
| `supp_figure_5_page3.pdf` | `30cf66c0bce0784f718c5ab306142bcd501837d209824cae7664b318f8bd433e` | byte-identical |
| `membrane_perimeter_review.pdf` (= `.ai`) | `ee307ff63a41b254ee7e8b1b7719a4551d7520cfb98bb3efe5d7f91b9942d733` | byte-identical |
| `membrane_perimeter_review_page1.pdf` | `c14cdbfe392037445cad91b467549734bd8f4ccdab4dd76bc306fc96a41b5ff8` | byte-identical |
| `membrane_perimeter_review_page2.pdf` | `6481c4a2b04639bfe2e158e3bb13936798b11f44783651ef0264492349c3acf4` | byte-identical |
| `membrane_perimeter_review_page3.pdf` | `89dd3ad052a5109e2f22d4e652b27c35551f313a76f151ce2df8ffad7f290072` | byte-identical |
| the six `.svg` files | — | bytes differ; **equal after normalisation** |

Why the SVG bytes differ: matplotlib writes the build time into `<dc:date>`, and with `svg.hashsalt = None` it draws
clip-path, marker and glyph ids from a random salt. `verification/svg_equal.py` removes the date and renumbers ids
in order of first appearance, and the published and rebuilt text are then identical for all six SVGs. The PDFs
carry no date (their only metadata is `/Producer pypdf`), so they are byte-stable.

The published PDFs are provenance **S5 v26** (built 2026-10-27, figure repo `995c91b`) and **review v4** (built
2026-10-27, `995c91b`). Their PDF bytes equal S5 v25 (2026-10-26) and review v3 (2026-10-23).

`958e372` is on figures `main`. The documents published now are the regenerated ones (`5a2c2825…`, `e6787c10…`,
figures `main` since `4955410`). The same commands rebuild them from a checkout of figures `main`, and `tier1.sh`
compares that build with the checkout's own `figures/`; that rebuild has not been run
([Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12)).

## Tiers 2 and 3: from raw data to the frozen tables

Two separate chains feed the documents. Both start from the published Figure 3 masks and preprocessed C0 images.

### 2.0 Shared inputs: the Figure 3 masks and images

`F:\seg_boundary_alignment_score\optimized\manifest.json` (sha256 `9fc12705…`) lists, for each stack, the raw and
restored C0 TIFF, the restored-cpdino reference `cell.tif` and the 8 prediction `cell.tif` files (4 models × raw and
restored). The review crops record the same paths in `source_paths`.

- **All 72 masks** (8 references + 64 predictions) have the sha256 that Figure 3's `stack_scores.csv` records for
  them (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s5_cell_boundary/verification/masks_vs_figure3.out`). F3-H-S07 and F3-L-S00 come from `F:\BFS_CAAX_z_smoothing_20260919\…\a3.09_p-6_normal_z2_xy0\`,
  and the other 6 stacks from `F:\BFS_final_figures_20260921\jobs\…\a3.09_p-6_normal\`. Figure 3 uses the same paths.
- The 16 C0 images are 117–1,013 MB each. Their size and full sha256 are in the same output.
- For the code, models and environment that made these masks, see `../fig3_caax/README.md`. It records commit
  `ef0a2c2` (not on BFS main; public since 2026-10-27 as branch `archive/fig2-4-ef0a2c2b`) and native Windows
  with the BFS 2.34.0 venv. BFS2 `2.32.0` / `458e2bfe` in
  `figures/provenance/*.json` is the BFS checkout that the figures repo recorded at build time, not the code that
  made the masks.

### 2.1 Population chain: S5 pages 1–2 (panels A–E)

| Step | What | Where / code | Re-checked here |
|---|---|---|---|
| a | Per-object normal offsets, edge fraction and alignment for every mask, on the restored-image Meijering (σ 1–3) ridge map. Search ±1.5 µm, step 0.05 µm, edge ≥ 3 SD of per-z gradient noise | `F:\seg_boundary_alignment_score\optimized\boundary_alignment_metric.py` (sha256 `414be59f…`, the value `provenance.json` records), driven by `run_matched_benchmark.py` (`e5be6d84…`) `--gpu --dtype float32 --offsets-only --search-um 1.5`. Driver scripts `run_jobs_v3.sh` (`85cca782…`) and `run_offsets_v4.sh` (`6bdb5d34…`). Outputs in `matched_benchmark_results{,_raw_image,_preharmonization}\<stack>\<model>_<input>{,_normal_offset}.csv` | **Not re-run (GPU).** The offsets every S5 curve uses come from the v4 run on 2026-09-28, 21:02:39–22:14:44 (`matched_benchmark_logs/offsets_v4.log`). The script reached its recorded hash at 21:00, before that run. The `<model>_<input>.csv` alignment files are older (15:00) and come from an earlier script version, but S5 draws none of their columns. |
| b | Edge ceiling: each mask grown and shrunk by 1–2 px in XY and re-scored, keeping the best edge fraction per reference cell | `scripts/boundary_alignment_shift_ceiling.py` (`96cfc534…`), `--gpu` for CAAX, 2026-10-15 (`matched_benchmark_logs/shift_caax_*.log`). Output in `matched_benchmark_results_shifts\` | Not re-run (GPU). All 256 CAAX shift CSVs (8 stacks × 8 masks × 4 shifts) are present. |
| c | Shape: roughness = surface area over the area of the 0.4 µm-smoothed surface; touching the stack edge → NaN | `bfs-figures boundary-alignment-shape` → `F:\…\matched_benchmark_tables\figure3_shape.csv.gz` (sha256 `6b627bf1…`, 2026-10-15 13:32) | Not re-run; the cache was read and hashed. |
| d | Membrane-shell CNR (the panel B and C x-axis): shell mean minus the Figure 3 background mean, over the background SD | `scripts/boundary_alignment_membrane_cnr.py` (`4bcc95bf…`, CPU) → `data/boundary_alignment_2026-10-15/figure3/membrane_shell.csv` | **Re-run on CPU: byte-identical** (`b90d8bc2…`, 158 s). |
| e | Human-reviewed exclusions: debris and pieces of other cells | `data/boundary_alignment_2026-10-15/excluded_objects.csv` (sha256 `de7f8efd…`). It lists 699 Figure 3 rows, and **128** fall in the 8 scored stacks: 105 debris, 21 "piece of a viable cell (merge)", 2 "debris (parent of debris piece)" | Counts recomputed. The reviewer and dates are **not recorded** (see Gaps). |
| f | Reduction: join to the Figure 3 reference table, pair raw and restored on detection, bin (10 µm depth, 1-unit CNR, n ≥ 30), add the ceiling and membrane CNR | `bfs-figures boundary-alignment-reviewed` (`workflows/production/boundary_alignment_reviewed.py` → `boundary_alignment.main(…, ceiling=True)`) | **Re-run on CPU: `reference_objects.csv.gz`, `curves.csv`, `summary.csv` and `provenance.json` are all byte-identical** (48 s). The run used `verification/tier2_population.py`, which redirects the workflow's `FULL_TABLES` writes away from F:. |
| g | Paired within-object changes (restored minus raw), median per stack | `scripts/stage_boundary_paired.py` → `data/boundary_paired_2026-10-22/` | **Re-run: all 5 files byte-identical.** |

**Do not run step f as shipped against the archive.** `boundary_alignment.main` writes
`figure3_reference_objects_full_reviewed.csv.gz` into `F:\seg_boundary_alignment_score\matched_benchmark_tables`.
Use `verification/tier2_population.py`, or point `FULL_TABLES` at a copy.

### 2.2 Human chain: S5 page 3 (F, G) and the membrane perimeter review

| Step | What | Where / code | Re-checked here |
|---|---|---|---|
| a | Native crops. Round 1 has 24 cell planes, each with 24 radial guides at 15° (576 guides). Round 2 has 32 planes at 50–90 µm depth with 24 guides each (768 guides) | `scripts/build_perimeter_review.py`, `scripts/build_perimeter_round2.py` → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/BFS_membrane_perimeter_review_20261023/{manifest.json, crops\}` (24 crops) and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/BFS_membrane_perimeter_round2_20261023/{manifest.json, crops\}` (32 crops). Manifests: round 1 `584eb8fd…` (= `reviews/perimeter-validation-2026-10-23/manifest.json`), round 2 `ba867bff…` (= the decompressed `reviews/perimeter-round2-validation-2026-10-23/manifest.json.gz`) | **All 56 crops pass all three checks:** file sha256 = manifest, each array's sha256 = `roi_array_sha256`, and each array equals the source TIFF cut at `origin_voxel` (raw and restored image, reference, CPSAM and cpdino raw/restored) (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s5_cell_boundary/verification/crops_vs_sources.out`) |
| b | **Human annotation** (the human input) | Viewer `START_PERIMETER_REVIEW.cmd` → `view_membrane_review.py`, run with `C:\dev\BFS2_2.34.0_3.13\BFS\.venv`. One shared point per guide serves raw and restored and both models | See *Human inputs* below |
| c | Mask-to-human radial crossing error per edge, model and input (target label must own the ray origin and exit once); per-edge raw membrane CNR along the normal from adjacent human points | `scripts/score_perimeter_human.py` (round 2 → `reviews/perimeter-round2-human-2026-10-23/`). Round 1 was scored earlier by `score_perimeter_review.py` plus a coverage step → `reviews/perimeter-validation-2026-10-23/{mask_measurements_with_coverage,cnr_orientation_diagnostic}.csv` | **Round 2: all 3 CSVs and `receipt.json` byte-identical.** Round 1 rescored with the round-2 scorer: all 2,304 mask rows agree to ≤ 4.4e-16 µm on the 17 shared columns. CNR values and the 546 measured statuses are identical. The 30 guides whose neighbours are unlocated are blank in the committed file and `unavailable` now. |
| d | Staging: pair raw and restored on the same edge; cell, stack and CNR-bin summaries; drop the human-flagged fragmented cell MB15_F3-H-S07_ref336 from the conditional view; extract the 8 examples by depth stratum | `scripts/stage_perimeter_human_review.py` → `data/perimeter_human_2026-10-23/` | **Re-run in a scratch copy of the repo layout: all 11 files byte-identical**, and `examples.npz` holds identical arrays. |

Commands for step c and d, from a figures-repo checkout with the F: crops mounted. Write `--out` to a new folder,
never into `reviews/`:

```bash
uv run --frozen python scripts/score_perimeter_human.py \
  --manifest reviews/perimeter-round2-validation-2026-10-23/manifest.json.gz \
  --csv reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
  --source $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/BFS_membrane_perimeter_round2_20261023 --out <new dir>
# stage_perimeter_human_review.py writes into <repo>/data/perimeter_human_2026-10-23;
# verification/tier2_replay.py runs it (and stage_boundary_paired.py) in a scratch copy and compares.
```

### Human inputs

| File (figures repo) | sha256 | Content | When |
|---|---|---|---|
| `reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv` | `2473b196d1e472ec3d74c8c1369aa2584d2fe7355449721e4b4124ee7030cf75` | Round 1: 576 guides, of which 550 located, 2 ambiguous, 1 no visible boundary, 23 unreviewed. One confidence value ("medium") and one note (`MB15_F3-H-S07_ref336_A180`: "mask fragmented") | Point timestamps (`shared_updated_utc`) run from 2026-10-23 19:54:07 to 20:27:16 UTC. The sheet was frozen at 20:31:31 UTC (`plan.json`) |
| `reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv` | `b9cf5df1abfce2ac5a5133e45e7ab7ae8afc6a5ec26f7842ca6248288e2d5261` | Round 2: 768 guides, of which 664 located and 104 unreviewed; no notes | 2026-10-23 21:57:16 to 22:25:58 UTC |
| `reviews/perimeter-validation-2026-10-23/cell_identity_review.csv` | `5a5d41697526ae269cc1ed5658671311da71a42e0d96f6e6fd2df6c94f3fc0fd` | The MB15 fragmentation audit that removes that cell from the conditional view | committed 2026-10-23 14:52 PDT (`a2317a1`) |
| `data/boundary_alignment_2026-10-15/excluded_objects.csv` | `de7f8efd43bfa3a88e3c5bdc56bd769dfd9e84e51da8705e4203c7e057001678` | Debris and fragment decisions (S5 pages 1–2), with a `reviewed_in` pass label per row | first committed 2026-10-15 (`8377fba`) |

- The two frozen annotation sheets are byte-identical to the live sheets on F:.
- The pre-review empty sheets are `ANNOTATE_PERIMETERS.csv.before-review.bak` in each F: folder: round 1
  `99eeafa1…`, 12:20 PDT, and round 2 `f4945ba7…`, 14:42 PDT.
- The viewer and scorer scripts beside the F: sheets are byte-identical to the repo's `scripts/` copies.
- **Who annotated is not recorded.** No CSV has an annotator column. The figures-repo commits that froze the
  sheets are by Derek Thirstrup, but a commit author is not evidence of who placed the points.

## Run it yourself: GUI and headless

The only data in these two documents that BFS produced are the **Figure 3 masks and preprocessed images**
(section 2.0). The [Figure 3 guide](../fig3_caax/README.md#run-it-yourself-gui-and-headless) gives their parameter
CSVs, file lists, `bfs batch` commands and GUI steps on BFS main (`df2b8ce56` when this was written, 2026-10-31),
with the same caveat: the published masks came from a job runner, not from `bfs batch` or the GUI.

**Route status on BFS main `df2b8ce56` (v2.39.0), 2026-10-31.**

| Step | GUI | Headless (`bfs` CLI) | Beaker |
|---|---|---|---|
| Figure 3 masks and images (BFS) | see the [Figure 3 guide](../fig3_caax/README.md#run-it-yourself-gui-and-headless) | see Figure 3 | see Figure 3 |
| Per-object metrics (2.1a) and edge ceiling (2.1b) | not available (scripts outside BFS) | not available (scripts outside BFS; **executed on GPU** 2026-10-30, below) | not available (no `bfs batch` step) |
| Shape, membrane-shell CNR, reduction, paired changes (2.1c, d, f, g) | not available (figures-repo scripts) | not available (figures-repo scripts; run on CPU 2026-10-30) | not available (no `bfs batch` step) |
| Human points (2.2b) | not available (human input, napari viewer outside the app) | not available | not available |
| Human scoring and staging (2.2c, d) | not available (figures-repo scripts) | not available (figures-repo scripts; rescored on CPU 2026-10-30 with `rescore_perimeter_human_masks.py`) | not available |

This table is the record of 2026-10-31. The Beaker regeneration routes (2026-11-08 to 11-12) and the state on BFS
main `1f79d49aa` are in [Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

- **What ran.** The 2026-10-30 regeneration
  ([Regeneration](#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30)) ran every GPU step on the masks from
  main `defadd9e6`. Nothing that makes a mask changed between `defadd9e6` and `df2b8ce56`.
- **The GPU commands as they ran** (`republish_v5\jobs\s3s5.jobs`, `s5retry.jobs`; archived in
  [`../regen_main/s3s5/`](../regen_main/s3s5/)), from `/tmp` with `~/miniforge3/envs/bfs2/bin/python`:

  ```bash
  # 2.1a, per stack: restored image (A), raw masks on the raw image (B), pre-harmonization offsets (C)
  # (run_matched_benchmark.py was /mnt/f/seg_boundary_alignment_score/optimized/, not archived; the byte-identical copy
  #  is ../common/boundary_alignment_original_scripts/run_matched_benchmark.py, SHA256SUMS there)
  python -u <BFS checkout>/reproducibility/common/boundary_alignment_original_scripts/run_matched_benchmark.py <s3s5>/optimized/manifest.json \
      <s3s5>/matched_benchmark_results --gpu --dtype float32 --min-free-gb 60 --search-um 1.5 --stacks F3-H-S00
  #   B: ... <s3s5>/matched_benchmark_results_raw_image ... --image raw --inputs raw --stacks <stack>
  #   C: ... <s3s5>/optimized/manifest_preharmonization.json <s3s5>/matched_benchmark_results_preharmonization ...
  #      --offsets-only --stacks <stack>
  # 2.1b, per stack (F3-L-S18 split by model into two jobs, and it needs the larger cap):
  MPLBACKEND=Agg BA_GPU_CAP_GB=22 python -u <s3s5>/shift_one.py F3-H-S00 1
  MPLBACKEND=Agg BA_GPU_CAP_GB=32 BA_MODELS=cpsam_raw,cpsam_restored,cpsam_v2_raw,cpsam_v2_restored \
      python -u <s3s5>/shift_one.py F3-L-S18 1
  ```

- **Raw inputs.** The F3-H and F3-L ND2s are public on S3 (Figure 3 guide). Their black references still need
  `\\allen`. The human points are committed in the figures repo.

Everything downstream of those masks was made by scripts outside BFS, so there is no `bfs batch` stage and no BFS
GUI page for it:

| Step | Runner | Command (sections 2.1 and 2.2 give the details) |
|---|---|---|
| Per-object offsets and alignment (2.1a) | `F:\seg_boundary_alignment_score\optimized\run_matched_benchmark.py` (GPU, CuPy) | as in `optimized/run_offsets_v4.sh`: from `optimized/`, with `PYTHONPATH=$PWD`, `python -u run_matched_benchmark.py manifest.json <new folder> --gpu --dtype float32 --min-free-gb 60 --offsets-only --search-um 1.5 --stacks <stacks>` |
| Edge ceiling (2.1b) | figures repo `scripts/boundary_alignment_shift_ceiling.py` (GPU for CAAX) | `python scripts/boundary_alignment_shift_ceiling.py <stacks>` with `--gpu` ([Figure 2 guide](../fig2_h2b/README.md#figure-s3-image-edge-validation-of-nuclear-boundaries), S3 step 4); the exact CAAX call is not recorded beyond the logs `matched_benchmark_logs/shift_caax_*.log` |
| Shape table (2.1c) | `bfs-figures boundary-alignment-shape` | writes into `F:\…\matched_benchmark_tables`; not re-run |
| Membrane-shell CNR, reduction, paired changes (2.1d, f, g) | figures repo, CPU | `verification/tier2_membrane_cnr.sh`, `tier2_population.py`, `tier2_replay.py` (they redirect every write away from F:) |
| Human points (2.2b) | `START_PERIMETER_REVIEW.cmd` → `view_membrane_review.py`, a napari viewer run with the BFS 2.34.0 venv's Python. It is not a page of the BFS app | — |
| Human scoring and staging (2.2c, d) | figures repo `scripts/score_perimeter_human.py`, `stage_perimeter_human_review.py` | the commands under 2.2 |

None of these was run on a GPU for the checks of 2026-10-27. The GPU steps ran in the 2026-10-30 regeneration
(above).

**Beaker (as of 2026-10-31).** The published masks came from a job runner and every later step is a script outside
BFS, so there is no `bfs batch` step to run on Beaker. The tier-1 figure build needs no GPU and runs wherever the
figures repo's environment does. Since 2026-11-08 the regeneration queue runs the run of record's own harness on
Beaker instead (routes `fig3_rep_*` in [`../regen/routes/fig2_4.yaml`](../regen/routes/fig2_4.yaml)); their state is in
[Status on BFS main 1f79d49aa](#status-on-bfs-main-1f79d49aa-2026-11-12).

## Expected numbers

Recomputed from the frozen tables by `verification/legend_numbers.py` (`legend_numbers.out`). The plane and guide
counts of the two review rounds (section 2.2a and the 28 planes of round 2) come from the committed manifests and
sheet, `verification/round_counts.py` (`round_counts.out`).

| Legend statement | Value | Definition that reproduces it |
|---|---|---|
| S5: "1,739 and 2,921 paired cells" | 1,739 high, 2,921 low | distinct (stack, reference cell) paired in at least one model, `restored_image` rows |
| S5: "Human-confirmed debris/fragments (128 cells) are excluded" | 128 | `provenance.json` `n_applied`; the rows of `excluded_objects.csv` in the 8 stacks |
| S5: membrane-shell CNR "runs 1.24–1.39× the whole-cell mean CNR of Figure 3 (per-stack medians)" | 1.2446–1.3893 | per stack, median `local_cnr` ÷ median `local_cnr_whole_cell` over **paired** `restored_image` rows, all models. Over all retained cells the range is 1.198–1.389 instead, because F3-L-S08 then gives 1.198 |
| S5 D: roughness change "−0.010 to −0.013 at low irradiance and −0.002 to −0.003 at high"; every stack smoother | low −0.0105 to −0.0130, high −0.0020 to −0.0030; all 32 stack medians < 0 | `boundary_paired_2026-10-22/summary.csv` |
| S5: selector shared-wall improvement "about 20 nm" at low irradiance | −17.6 to −21.0 nm | same file, `no_abs_offset_shared_median_um` |
| S5: "190–280 nm in the human comparison" | CPSAM 191.3, cpdino 281.0 nm | median over low-irradiance cell planes of (raw − restored) mean error, `boundary_cells.csv`. The equal-stack *mean* is 266 / 430 nm instead |
| S5 F/G and review: 1,214 human-marked edges, 51 cell planes, 8 stacks (4 per irradiance); new round 664 edges, 28 planes at 50–90 µm | 1,214; 51; 8 (4 H, 4 L); 664; 28 planes with centroid depth 55.0–85.2 µm | `perimeter_human_2026-10-23/provenance.json`, `all_edges.csv` |
| Review: 50 planes in the conditional view; MB15 excluded | 50; 27 H per model, 23 L cpdino, 21 L CPSAM | `boundary_cells.csv` |
| Review C: 8 examples, one per irradiance × depth stratum | 8 (H and L × shallow, middle, deep, deepest) | `examples.json` |

## Bit-exact vs tolerance-equal

| Step | Status | Evidence |
|---|---|---|
| S5 and review PDFs (bundle and per page, 8 files) | **Byte-identical** to the published files | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s5_cell_boundary/verification/tier1.out` |
| S5 and review SVGs (6 files) | Bytes differ (date, random ids). **Text-identical after normalisation** | `tier1.out`, `svg_equal.py` |
| Population reduction (`reference_objects.csv.gz`, `curves.csv`, `summary.csv`, `provenance.json`) | **Byte-identical** from the archived per-object CSVs | `tier2_population.out` |
| Membrane-shell CNR | **Byte-identical** | `tier2_membrane_cnr.out` |
| Paired-change tables (5 files) | **Byte-identical** | `tier2_replay.out` |
| Round-2 human scoring (3 CSVs + receipt) | **Byte-identical** | `tier2_replay.out` |
| Round-1 human scoring | **Values equal**, ≤ 4.4e-16 µm. Status labels equal except 30 blank → `unavailable` | `tier2_replay.out` |
| Human staging (11 files) | **Byte-identical** | `tier2_replay.out` |
| Masks read by both chains = published Figure 3 masks (72) | **sha256-identical** | `masks_vs_figure3.out` |
| Review crops (56) = regions of the published images and masks | **Array-identical** | `crops_vs_sources.out` |
| Per-object GPU metric (step 2.1a) and shifted-mask ceiling (2.1b) | **Not re-run** (GPU only, and the GPUs were in use). Bitwise behaviour of the GPU float32 path is not established here | — |
| Shape table (2.1c) | **Not re-run**; the cache was hashed only | `tier2_population.out` |

## Runtime

| Step | Time | Source |
|---|---|---|
| `bfs-figures supp-figure-5` | 61–67 s, 214 MB peak RSS | `tier1.out`, `/usr/bin/time` |
| `bfs-figures membrane-perimeter-review` | 30–47 s, 294 MB | same |
| Population reduction (CPU) | 48 s, 413 MB | `tier2_population.out` |
| Membrane-shell CNR (CPU) | 158 s (the archived log records 97 s) | `tier2_membrane_cnr.out`, `F:\seg_boundary_alignment_score\logs\membrane_cnr.log` |
| Human scoring and staging, both rounds (CPU) | under 2 min | `tier2_replay.out` |
| Crop-vs-source check, 56 crops (CPU) | 175 s, 17.5 GB peak RSS (one stack in memory at a time) | `crops_vs_sources.out` |
| GPU metric, archived | 2026-09-28 run v3 19:23–20:52 and v4 21:02–22:14, 2 GPUs | `matched_benchmark_logs/{jobs_v3,offsets_v4}.log` |

## Environments

| Use | Environment |
|---|---|
| Tier 1, CPU replays (this check) | WSL Ubuntu. uv 0.12.1, `uv.lock` sha256 `fa624b00…`, Python 3.13.12, matplotlib 3.11.1, numpy 2.5.2, pandas 2.3.3, scikit-image 0.26.0, pypdf 6.16.2. Arial from `C:\Windows\Fonts` |
| Published build | figure repo `995c91b`, clean (`figures/provenance/{supp_figure_5,membrane_perimeter_review}.json`). The interpreter and package versions are **not recorded** in those files |
| Per-object GPU metric, shift ceiling | WSL; `python` on `PATH`, CuPy-backed `--gpu`. **The environment and package versions are not recorded** in the logs or scripts |
| Annotation viewer | native Windows, `C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe` (`START_PERIMETER_REVIEW.cmd`) |
| Per-object GPU metric, shift ceiling (2026-10-30 regeneration) | WSL, `~/miniforge3/envs/bfs2`: Python 3.13.13, numpy 2.4.6, scipy 1.18.0, scikit-image 0.26.0, CuPy 14.2.0, printed at the top of every job log (`republish_v5\s3s5\logs\S5_*.log`) |

## Regeneration on the masks from BFS main defadd9e6 (2026-10-30)

**Scope.** Both chains were redone on the regenerated Figure 3 masks
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/fig3/<case>/cell.tif`; for 2.1a's pre-harmonization scoring,
`cell_before_harmonization.tif`). The images, the human points, the guides and the crop boxes are unchanged.

**Published in bfs-paper-figures PR #17**, merged as `4955410`:

| Commit | Content |
|---|---|
| `46fbc96` | Pages 1–2 data |
| `c04beb0` | Rebuild |
| `fd8cf8d` | Page 3 and the review, rescored |
| `2da5c73` | Final rebuild |

### Population chain (pages 1–2, panels A–E)

The tools are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5/`, shared with S3, and archived byte for byte in
[`../regen_main/s3s5/`](../regen_main/s3s5/). The metric scripts are the archived F: copies
([`../common/boundary_alignment_original_scripts/`](../common/boundary_alignment_original_scripts/README.md)), run
from F:. The figures-repo steps run from a checkout of the PR #17 branch with their module roots repointed to the
`s3s5` folder.

| Step | What ran | Result |
|---|---|---|
| 2.0 Inputs | `prepare_s3s5.py` repoints both edge-metric manifests to the regenerated masks and checks them against the regenerated `source_masks.json` (152 path checks; the 64 pre-harmonization masks are not listed there) | — |
| 2.1a Metrics (GPU) | `jobs\s3s5.jobs`: `S5_A_<stack>` (restored image), `S5_B_<stack>` (raw masks on the raw image) and `S5_C_<stack>` (pre-harmonization masks, `--offsets-only`), each `run_matched_benchmark.py … --gpu --dtype float32 --min-free-gb 60 --search-um 1.5` | 24 jobs, 2026-10-30 |
| 2.1b Edge ceiling (GPU, as published for CAAX) | `S5_shift_<stack>`: `shift_one.py <stack> <gpu>`, i.e. `boundary_alignment_shift_ceiling.run(stack, gpu=True)` with `ROOT`/`OUT_ROOT` repointed, `BA_GPU_CAP_GB=22`. F3-L-S18 is split by model into `S18a` and `S18b`. | 9 jobs. F3-L-S18 needed a larger cap (below). |
| 2.1c Shape | `cpu_steps.sh` (CPU) | rc 0 |
| 2.1d Membrane-shell CNR | `cpu_steps.sh` (CPU) | `membrane_shell.csv` `865cdbc6…`, as committed in PR #17 |
| 2.1e Exclusions | `prepare_s3s5.py` writes `exclusion_remap_candidates.csv`. All 128 S5 exclusions have a mutual best match in the regenerated references (IoU 0.973–1.000), and all are retained. 15 were renumbered, some as swaps. `remap_s5_exclusions.py`, run from the figures checkout, rewrites those 128 rows of the repo's `excluded_objects.csv` at once. Rows of other stacks are untouched. | 128 applied, as before. No author decision was needed. |
| 2.1f Reduction | `reduce.py 3 --out boundary_alignment_s5` | The five files in PR #17 are this output byte for byte: `curves.csv` `23d9993e…`, `summary.csv` `de4d80da…`, `reference_objects.csv.gz` `b95d4816…`, `provenance.json` `0fb75c79…`, `membrane_shell.csv` |
| 2.1g Paired changes | figures-repo `scripts/stage_boundary_paired.py` | `data/boundary_paired_2026-10-22/` in `46fbc96` |
| Legend numbers | `legend_numbers_s5.py <figure3 folder> <boundary_paired folder>`, validated on the published folders | below |

**F3-L-S18's edge ceiling needed `BA_GPU_CAP_GB=32`.**

- **The failure.** Its two shift jobs stopped twice with `MemoryError: GPU Meijering: not enough free GPU memory for
  a Y-slab with a 142-voxel halo`: first while sharing a GPU, then alone on one (`s5retry.jobs`, `#retry`).
  `failed.tsv` has both.
- **The cause.** The script holds CuPy under a cap that defaults to 22 GB. Its own comment says that the largest
  stack's smallest Meijering slab needs about 26 GB.
- **The fix.** The `#retry2` lines set `BA_GPU_CAP_GB=32` and finished (12:23–12:41).
- **The numbers do not depend on it.** The cap only sets the slab size, and the function's docstring states that
  slabs reproduce the full-volume result exactly.

| Legend statement | Published | Regenerated |
|---|---|---|
| Paired cells, high / low | 1,739 / 2,921 | **1,734 / 2,851** |
| Membrane-shell CNR over whole-cell CNR (per-stack medians) | 1.24–1.39× | **1.25–1.39×** |
| Roughness change, low irradiance | −0.010 to −0.013 | **−0.0095 to −0.0115** (both ends are medians of four stacks that fall on a half step, so the legend gives four decimals) |
| Roughness change, high irradiance | −0.002 to −0.003 | −0.002 to −0.003 |
| Every stack and model smoother after preprocessing | yes | yes |
| Selector shared-wall improvement, low irradiance | about 20 nm | about 20 nm (−17.4 to −20.9 nm) |
| Debris and fragments excluded | 128 | 128 |

### Human chain (page 3 and the membrane perimeter review)

- **The tool.** Figures-repo `scripts/rescore_perimeter_human_masks.py` (`fd8cf8d`) swaps only the masks. Every
  plane keeps its crop box, guides, human points, images and every human status.
- **Reference cell.** Each plane's reference cell is the mutual best match of the original one in the regenerated
  reference. All 56 match, with IoU ≥ 0.994; three were renumbered.
- **Targets.** Each target is the reference cell's best-overlap prediction in the regenerated boundary-alignment
  table. That rule reproduces all 224 original targets from the table they were drawn from.
- **Crops and records.** The new crops are in `republish_v5\s5_perimeter\v5_round{1,2}`. The outputs and a README
  are in `reviews/perimeter-rescore-defadd9e6-2026-10-30/`. Staging uses `stage_perimeter_human_review.py
  --round1/--round2/--crops`.
- **Validation.** Given the published Figure 3 scores and the published S5 table, `--check` rebuilt every original
  crop array and target label and reproduced every published mask status. Offsets agree to 4.4e-16 µm
  (`republish_v5\s5_perimeter\check_round{1,2}`).

**Results** (`reviews/perimeter-rescore-defadd9e6-2026-10-30/README.md` and the `fd8cf8d` message):

- **Unchanged.** The human counts: 1,344 guides, 1,214 located edges, 51 planes, 8 stacks and 50 planes in the
  conditional view. The MB15 fragment flag is carried over.
- **Targets.** They changed on 6 of 24 round-1 planes and 13 of 32 round-2 planes.
- **Strict offset.** It changed on 170 of 2,304 round-1 and 162 of 3,072 round-2 edge rows.
- **Low-irradiance CPSAM.** It gains two paired cells: 21 → 23 cells, 474 → 512 edges.
- **The legend range.** The median per-cell improvement at low irradiance is now CPSAM 245 nm and cpdino 281 nm
  (published 191 and 281). The S5 legend therefore reads **250–280 nm** (was 190–280 nm), by the same computation
  that reproduces the published range.

### Still open after the regeneration

The list below was written for the published documents. For the regeneration:

- **Still apply.** Items 1, 2, 3, 5 and 7. The reviewers are still unrecorded, the automatic metric is still
  unvalidated, the annotations are still development data, the ceiling keeps the 0.1625 µm spacing, and the legend
  definitions are the same.
- **Item 4** does not apply: both GPU steps ran, and they logged their environment.
- **Item 8.** `reduce.py` points `FULL_TABLES` at the `s3s5` folder, so the regeneration wrote nothing to F:.

## Status on BFS main 1f79d49aa (2026-11-12)

> **Update 2026-11-16.** This section stands as written on 2026-11-12. The Beaker regen queue has since finished ([README](../README.md#the-beaker-regen-queue-v2400-2026-11-09-to-11-16); status page `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md`). For S5 and the perimeter review: `fig3_rep_s5` was collected (its post step exited 1), and so was `s5_s18_h200`, the three F3-L-S18 items rerun on an H200 (a route only in the queue session's tree). Those results have not been compared in this guide yet.

BFS main is `1f79d49aa` (v2.41.0). **Neither document was rerun on it.** Both stay as published from the
`defadd9e6` regeneration above. The route table of 2026-10-31 (under *Run it yourself*) stays as the record of that
date. This section replaces it for current main.

### What is published

| Document | Published file on bfs-paper-figures `main` (`b9e05d5`) | Built from |
|---|---|---|
| Figure S5 | `supp_figure_5.pdf` `5a2c28255c63020c…`; pages 1–3 `c7bb00d0…`, `be33d2fd…`, `a6a26cd5…` | PR #17 (merge `4955410`, 2026-10-30): Figure 3 masks regenerated on BFS main `defadd9e6` from the frozen published preprocessed stacks (preprocessing not rerun, by design); edge metric and ceiling run on GPU with the F: scripts; reduction, paired changes and the page-3 human rescore run on CPU with the figures-repo scripts |
| Membrane perimeter review | `membrane_perimeter_review.pdf` `e6787c10347da8f7…`; pages 1–3 `50a6051a…`, `e2cb18d4…`, `ce7aa499…` | the same merge; human chain rescored on the same masks |

- **Unchanged since then.** Every one of these 8 PDFs is identical on figures `4955410`, `main`, and the
  branches `feat/stage-all-figures` (#29, open when checked and merged on 2026-11-12 as `3cc50a8`) and
  `feat/republish-current-main` (#30, merged 2026-11-12 as `3fb4b1f`).
- **A later clean build gave the same bytes.** S5 provenance v38 (2026-11-04, figures `b74095b`, clean tree) wrote
  `5a2c2825…` again.

### Checks run on 2026-11-12 (CPU, read only)

| Check | Result | Record |
|---|---|---|
| The 13 tables the legend checks read, on figures `main` `b9e05d5` (`git show`, no checkout); the five S5 reduction files against the run of record `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5/boundary_alignment_s5/figure3` | all five **byte-identical** (`curves.csv` `23d9993e…`, `summary.csv` `de4d80da…`, `reference_objects.csv.gz` `b95d4816…`, `provenance.json` `0fb75c79…`, `membrane_shell.csv` `865cdbc6…`) | `verification/main_tables.sh` → `main_tables_2026-11-12.out` |
| Legend numbers from those tables (`legend_numbers_s5.py`, `legend_numbers.py`) | equal the *Regenerated* column above: 1,734 / 2,851 paired cells; shell CNR 1.2482–1.3896× whole-cell CNR; roughness change low −0.0095 to −0.0115, high −0.002 to −0.003; shared-wall change −17.4 to −20.9 nm; 128 exclusions; human comparison, low irradiance, median per plane CPSAM 245.1 nm and cpdino 281.0 nm (legend 250–280 nm); 1,214 edges, 51 planes, 50 in the conditional view | same |
| Script copies against their originals: the 11 F: metric scripts, the 14 republish tools, the 98 harness files vendored for Beaker | all **match** (copy and original) | `verification/script_copies.sh` → `script_copies_2026-11-12.out` |
| Beaker delivery `fig3_rep_s5` against the run of record: the 8 S5 stacks' masks and edge-metric CSVs | **no file byte-identical**: 0/64 cell masks, 0/64 pre-harmonization masks, 0 of 480 CSVs. F3-L-S18 has no A/B/C CSVs. Voxel spot check: F3-H-S07 cpdino restored (the reference) 342 vs 341 labels, 0.62% of foreground voxels differ; F3-H-S07 cpsam raw 339 vs 339 labels, 3.3% | `verification/beaker_fig3_rep_s5.sh` → `beaker_fig3_rep_s5_2026-11-12.out` |
| BFS main source at `1f79d49aa` (`git grep`, `git diff`) | `bfs2/` holds no edge metric, perimeter scorer or annotation viewer, and nothing writes `cell_before_harmonization.tif`: the orchestrator saves only the harmonized cell mask. The functions the harness wraps (`harmonize_nuclei_cell_masks_fast`, `expand_cells_to_nuclei`, `detect_roi_smart`) are still attributes of `bfs2.segmentation.orchestrator` | this section |

### Can a commit since df2b8ce56 change these documents?

Not on the published route. It reads the frozen preprocessed stacks, the 3-D flows masks and scripts outside BFS.

| Commit | Effect here |
|---|---|
| #882 `b1f202f0a`, #879 `983639877` (segmentation of 2-D and 2D+stitched images) | **none.** Figure 3 segments with `3d_flows`. For `3d_flows` the TensorRT engine still takes 2 channels for cells and 1 for nuclei, as before; the single-plane switch and the stitch thresholds act on other inputs only |
| #900 `10021906b` (z-attenuation debris clamp) | **only from raw.** The restored image is `BROffsetCorrected_AttenuationCorrected_Denoised_Crop`, so a from-raw rerun on main can change the restored images, the masks and every metric. Not measured for these 8 stacks; see the Figure 3 guide |
| #902 `c19af91cd` (`selfcal_reference_tp`) | none: blank by default, and it acts on `denoise_method=selfcal` only |
| #872 `fe77caf1f` (CP3 denoise GPU) | only from raw: it chooses which GPU runs the denoise, not the method. Not measured |
| #880 `b7631c8e3` (crop box for headless TIFF inputs) | none: the Figure 3 raw inputs are ND2 |
| #873 `a591df14a` (host-RAM budgets) | not expected: it changes only how large a slab or chunk is planned. Not measured |
| #894 `978553873` (TensorRT guard on 3.14t) | none: an import wrapper |
| #893, #897, #903 (features, classifier, tracking) | none: S5 and the review use no BFS features, classifier or tracking |

- **The Beaker image segments as main does.** Between v2.40.0 (`af631657c`) and `1f79d49aa` no commit touches
  `bfs2/segmentation/`, and the torch, TensorRT and Cellpose pins are unchanged. Among the libraries that read or
  write these files, only tifffile moved (2026.10.15 → 2026.11.8).
- **The metrics are outside BFS.** The edge metric, the shift ceiling, the reduction and the human scoring are F: and
  figures-repo scripts, so no BFS commit reaches them.

### Routes

| Route | Tier | Document | Status | Evidence and reason |
|---|---|---|---|---|
| Rebuild from figures `958e372` (`tier1.sh`) | 1 | both, as first published | valid (static) | Byte-identical on 2026-10-27 (`tier1.out`). It reads only frozen figures data, and `958e372` is on figures `main`. Not rebuilt today: figures are frozen for submission |
| Rebuild from figures `main` `b9e05d5` (2026-11-12 check; use `FIGREPO_COMMIT` now): `FIGREPO=<checkout> PUBLISHED=<checkout>/figures bash verification/tier1.sh` | 1 | both, as published now | valid (static) | `bfs-figures supp-figure-5` and `membrane-perimeter-review` exist on `main` (workflow discovery), the `images` extra is there, and the tables equal the run of record. Not run (figure freeze) |
| Masks from the frozen stacks: the run of record's harness (`republish_case.py` on BFS's orchestrator) | 2 | both | valid (static) | Ran on `defadd9e6` (published), and on Beaker v2.40.0 (below). Not run on `1f79d49aa`, whose `3d_flows` segmentation code is the same (above). Commands and pins: [Figure 3 guide](../fig3_caax/README.md#status-on-bfs-main-1f79d49aa-2026-11-12) |
| GPU edge metric and edge ceiling (2.1a, b): `republish_v5\jobs\s3s5.jobs`, `s5retry.jobs` | 2 | S5 | valid (static) | Executed 2026-10-30 on the `defadd9e6` masks. Outside BFS; the script copies match their originals today. F3-L-S18's ceiling needs `BA_GPU_CAP_GB=32` |
| CPU chain (2.1c–g): `cpu_steps.sh`, `prepare_s3s5.py`, `remap_s5_exclusions.py`, `reduce.py 3`, `stage_boundary_paired.py`, `legend_numbers_s5.py` | 2 | S5 | valid (static) | Its output is the published data byte for byte (checks above) |
| Human rescore and staging: figures `scripts/rescore_perimeter_human_masks.py --round 1` and `--round 2`, then `stage_perimeter_human_review.py` | 2 | S5 p3, review | valid (static) | Ran on CPU 2026-10-30. Both scripts are on figures `main` |
| Human points (2.2b) | 2 | S5 p3, review | not available | Human input from a napari viewer outside BFS; the frozen sheets are committed in the figures repo |
| GUI | 2 | both | not available | No BFS page computes these metrics, and the viewer is not a BFS page. The masks' GUI route is Figure 3's |
| Beaker `fig3_rep_H`, `fig3_rep_L_cpsam`, `fig3_rep_L_cpsam_v2`, `fig3_rep_L_dino` (masks), `fig3_rep_s5` (33 GPU items) and post `fig3`, image `derekt/bfs2-gpu-v2-40-0` ([`fig2_4.yaml`](../regen/routes/fig2_4.yaml)) | 2 | both | **broken (open)** | See *The Beaker run* below. 30 of 33 GPU items ran; F3-L-S18 runs again on an H200; the post step crashed before the S5 reduction and the human rescore |
| Your own BFS run (`bfs batch` or GUI, from raw or from the frozen stacks) → figures #29 `scripts/stage_from_run.py --figure supp_figure_5` (`stage_boundary_from_run.py`) | 2 | S5 pp 1–2 | **broken (open)** | BFS writes no pre-harmonization cell mask, and the stager raises `BfsRunError` without `raw_before_harmonization` and `restored_before_harmonization` segment rows. No S5 panel plots those rows (`render_v2` keeps `restored_image` rows; they are only in `curves.csv` and `summary.csv`), but the reduction loads them. The stager also needs a CuPy interpreter (`BFS_FIGURES_EDGE_PYTHON`) for the GPU metric |
| Your own BFS run → the human comparison | 2 | S5 p3, review | not available | #29 does not stage `perimeter_human_2026-10-23` (its notes say so). A run-folder rebuild keeps the published human comparison, which was scored on the `defadd9e6` masks |

### The Beaker run (2026-11-10 to 11-12)

The state is in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/2026-11-08_regen_queue/REGEN_QUEUE.md` and `regen_state.json`.

- **The masks.** `fig3_rep_H` and `fig3_rep_L_dino` were collected. `fig3_rep_L_cpsam` and `fig3_rep_L_cpsam_v2` are
  filed as failed, but each job ran its 50 items clean and ended with status 0. The queue's `go` step then exited 1
  for both: they ran at the same time in one run folder and overwrote each other's `SHA256SUMS` (the queue
  session's note on the `after:` lines it added). Their masks stayed in the run folder, and the delivered
  `fig3_rep_s5` project holds all 400 Figure 3 cases, each with its `cell.tif` and `DONE`.
- **The GPU items.** `fig3_rep_s5` (workload `01M763FM7KRYC5F3PXRJ9P4V8M`, L40S 48 GB, 480 min) ran 30 of its 33
  items clean. S5 A, B and C on F3-L-S18 stopped after about 20 s each with
  `MemoryError: GPU Meijering: not enough free GPU memory for a Y-slab with a 142-voxel halo`. The workstation run
  of record ran them with the same arguments. Its edge-ceiling jobs, F3-L-S18 included, finished.
- **The H200 rerun.** `s5_s18_h200` runs only those three items, on `ai1/octo-hub-aws-h200`, image v2.40.0. It is
  workload `01M78D1SWGSQ97HNA44N1Q3PTH`, submitted 2026-11-12 17:31 UTC, and was running when this was written. It
  was collected (`reproduction_runs/2026-11-08_s5_s18_h200_v2.40.0`). Since 2026-12-01 the route is on this branch,
  in [`../regen/routes/followups.yaml`](../regen/routes/followups.yaml), with its inputs listed as archive paths
  (`../regen/jobs/fig2_4/lists/s5_s18_h200.txt`) and the delivered `fig3_rep_s5` project as its project. Post `fig3`
  now runs as its post, after both follow-ups, with `--followup`.
- **The post step.** Post `fig3` stopped inside the Figure 3 assembly with a segmentation fault (`assemble.sh`
  exit 139) after scoring all 50 stacks (`posts/fig3_rep_s5_1.out`, `post_work/fig2_4/logs/fig3_assembly.log`). The
  S5 reduction, the legend numbers and both human rescores come after the assembly in `post.py`, so none of them ran.
  The cause was pandas 2.3.3 parsing a `prediction_sha256` that starts `7800e3583510374…` as a float; the queue
  session's fix (`../regen/jobs/fig2_4/hash_columns_as_text.py`: checksum columns are read as text) is on this branch
  since 2026-12-01.
- **Not bitwise.** The Beaker masks differ from the run of record in bytes and, in the two pairs checked, in about
  0.6–3.3% of foreground voxels. The routes build their TensorRT plans on the L40S (a cluster GPU never reuses a
  workstation plan, [`fig2_4.md`](../regen/routes/fig2_4.md)), which is the likely cause; that is not shown. The
  masks have not been compared object by object.

### What remains

1. **The Beaker comparison.** When `s5_s18_h200` is collected, the Figure 3 assembly crash must be fixed first. Then
   run post `fig3`: it does the S5 reduction and both human rescores on the Beaker masks. Then compare them in value
   with the run of record. Byte identity is not expected.
2. **A rebuild of the published documents** from figures `main` with `tier1.sh`, once the figure freeze allows.
   Expected: all 8 PDFs identical.
3. **A BFS writer for the pre-harmonization cell mask** (for example, an option that saves
   `cell_before_harmonization` beside the cell mask), or a stager that does without those rows. This needs a
   decision; no S5 panel plots them. Untested alternative: a second segment run with `seg_relabel_mode=none`, which
   skips harmonization. It would first have to be shown to equal the masks the harness captures.
4. **A from-raw route on main.** It goes through Figure 3's preprocessing, which #900 can change. No documented chain
   joins a from-raw preprocessing run to these masks: the harness reads the frozen stacks named in Figure 3's study
   records.
5. **Gaps 1–3, 5 and 7** below still apply.

## Discrepancies and gaps

1. **Who placed the human points is not recorded.** Only the times are. The same is true of the 128 debris and
   fragment decisions: `excluded_objects.csv` names a review pass (`round1_blinded`, `pass3_removals`, …) but no
   person and no date. Their review sheets were not traced beyond the candidate folders
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/seg_boundary_alignment_score/{apoptotic_debris, f3_reference_debris}`
   (archived 2026-11-17, from `F:\seg_boundary_alignment_score`).
2. **The automatic metric on pages 1–2 is unvalidated.** `reviews/perimeter-round2-validation-2026-10-23/README.md`
   records that the frozen locator **failed** its prespecified gates: 16.9% coverage on the new marks and 8 accepted
   errors over 1 µm. The legend says so, and the S5 curves must not be read as boundary accuracy.
3. **The human annotations are development data, not a held-out test.** All 8 stacks were previously inspected, and
   the 1,214 edges are correlated within 51 planes.
4. **The GPU steps were not re-run** (2.1a, 2.1b), and their Python/CuPy environment is not recorded. The tables
   downstream of them do rebuild byte-identically from the archived CSVs. This applies to the published run; the
   2026-10-30 regeneration ran both steps on the regenerated masks and logged its environment (above).
5. **The shift-ceiling script hard-codes XY spacing 0.1625 µm** for every stack. The high-irradiance stacks are
   0.161888 µm, and the main metric run uses the per-group spacing (`run_matched_benchmark.py` `SPACING`). The
   effect on the edge-fraction ceiling was not measured.
6. **The round-1 mask and CNR tables predate `score_perimeter_human.py`.** They were made by
   `score_perimeter_review.py` plus a coverage step, which was not replayed as such. Re-scoring with the current
   scorer reproduces them up to the 30 blank-vs-`unavailable` status labels.
7. **Two legend numbers depend on an unstated definition.** The 1.24–1.39× ratio uses paired rows only, and
   190–280 nm is a median of per-cell improvements, not the stack-mean aggregation used for the CNR bins. Both
   reproduce exactly with those definitions.
8. **`boundary_alignment.main` writes to F:** (`FULL_TABLES`) as shipped; see §2.1.
9. **`reviews/perimeter-round2-human-2026-10-23/figure_verification.json` describes an older S5 PDF.** It records
   `41f5dccb…`, which is provenance v24 (2026-10-23, `9fe4c15`). The published S5 is `b5f4013e…`, first built as v25
   (2026-10-26, `ce243f1`); this check reproduced that file. What changed between v24 and v25 was not traced. For
   the review, the recorded `ee307ff6…` equals the published file.
