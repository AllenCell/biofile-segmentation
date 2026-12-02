# Graphical abstract guide: evidence

> **Where these checks ran.** On the workstation, against the earlier figures repository
> `derekthirstrup/bfs-paper-figures` (the commits named below record those checks) and the workstation drives. The
> figures repository is now [AllenCell/bfs2-paper-figures](https://github.com/AllenCell/bfs2-paper-figures) at
> `8f7b9936f0ac0a0a590185dcfbbcfed9178132cd`. The files the checks read are archived under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows
> `\\allen\aics\bfs\BFS_paper_2026`) at the paths given below; a path that still begins with a drive letter was
> not archived. The recorded outputs are on VAST under `reproduction_guide_records/BFS_PR841_4074fbfcf/`. To
> regenerate an item, use the tiers in [README.md](README.md#regenerate-three-tiers).

Every check below ran on 2026-10-27, in WSL on the workstation, on the CPU only. The repositories are:

- **FIGREPO**: a detached copy of bfs-paper-figures at PR #8 head `958e372`.
- **PUBLISHED**: a read-only copy of that commit's `figures/`.

Each line pairs a claim from `README.md` with the file or command that checked it.

**Re-running.** `<BFS>` is the root of the BFS checkout that holds this folder.

- Tier 1, from any directory:
  `FIGREPO=<figures checkout> PUBLISHED=<its figures/> OUT=<new dir> bash <BFS>/reproducibility/graphical_abstract/verification/run_tier1.sh`.
- The two other checks run from the figures checkout, because `uv run` uses that project's environment:

  ```bash
  cd <FIGREPO>
  uv run --frozen --extra images python <BFS>/reproducibility/graphical_abstract/verification/t2_abstract.py $PWD
  git show cbc2069:figures/graphical_abstract.pdf > <new dir>/graphical_abstract_cbc2069.pdf
  SOURCE_DATE_EPOCH=1793135429 uv run --frozen --extra images python \
      $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/pdf_date_check.py \
      figures/graphical_abstract.pdf <new dir>/graphical_abstract_cbc2069.pdf results/<date>/graphical_abstract/graphical_abstract.pdf
  ```

  The last argument is the rebuild that `run_tier1.sh` leaves in `results/<date>/`.

The previous version of this list gave `verification/…` paths relative to this folder while the working directory
had to be FIGREPO, and it did not say which PDFs `pdf_date_check.py` takes. Both commands above were run on
2026-10-27 in a clean shell (`env -i`):

- `t2_abstract.py` printed output equal to `t2_abstract.out`. The record has two extra lines, the timing and
  `exit=0`, appended by hand.
- `pdf_date_check.out` was re-recorded with the command in its header.

## Build and tier 1

- **Provenance.** Version 18 was built at 21:10 UTC at `995c91b`. Its inputs were `low_sections.npz` and
  `metadata.json`.
  → `figures/provenance/graphical_abstract.json` (last version) and the first lines of `t2_abstract.out`.
- **Published hashes and last changes.**
  → `sha256sum` of PUBLISHED and FIGREPO copies, and `git log -1 -- figures/graphical_abstract.{pdf,tif}`.
- **The hash guard.** `load_views` asserts the npz sha256 against `metadata.json`.
  → `src/bfs_figures/library/visualize/cell_orthogonal.py`, lines 25–41.
- **Section 3 is drawn.** The abstract draws index 3 of the low sections.
  → `index = 3` in `graphical_abstract.py`.
- **It is the plane Figure 3F draws.** Index 3 has z = 190, and `image_panel` draws indices 0 and 3.
  → `metadata.json` `sections[3].z`, and `selected = (0, 3)` in `cell_orthogonal.image_panel`.
- **TIFF and PDF comparison.** The TIFF is byte-identical. The PDF is identical once its date is masked, and it is
  pixel-identical at scales 2 and 4. The preview is pixel-identical, and the build PNG equals the provenance hash.
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/tier1/compare.out`.
- **Isolated rebuild.**
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/crm_report.json` (entry `graphical_abstract`).
- **CreationDate behaviour.** Under `SOURCE_DATE_EPOCH` the field is written in UTC, and `metadata=None` omits it.
  The published PDF, the `cbc2069` PDF and the rebuild are identical once the date is masked.
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/pdf_date_check.out`.
- **Build time.** About 7–10 s.
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/tier1/build.log` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/build.log`.

## Tier 2

- **Source and receipt hashes.** All six sources and three receipts match.
  → `t2_abstract.out`, lines `source …` and `receipt …`.
- **Re-extraction.** Raw, restored and filtered labels at z = 190 are array-identical. There are 83 labels before
  the eligibility filter and 80 after.
  → `t2_abstract.out`, and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier2/t2_reextract.out` (GA lines).
- **Crop.** y0 = 349, x0 = 229, a 700 px (113.8 µm) side, with 80 labels in view.
  → `t2_abstract.out`, line `crop:`.
- **Legend settings.** CP −6, anisotropy 3.09, z/xy smoothing 2/0, eval calls −3 then −6, downsample 2, cell_by_nuclei
  with expand_cells, and the two models.
  → `t2_abstract.out` (read from `result.json` and `processing_parameters.csv` beside `cell.tif`).
- **Display windows.** Raw 90–200 and restored 0–48205.
  → `metadata.json` `image_limits`.
- **Upstream chain, commit `ef0a2c2`, the 16 z-smoothing masks and no regeneration.**
  → `../fig3_caax/README.md`, sections "Where the 400 published masks are" and "Bit-exact vs tolerance-equal".
- **Staging rule** (eligible-label LUT).
  → `scripts/stage_figure3_orthogonal.py::source_and_labels`.

## Run it yourself and commit (checked 2026-10-27)

- **`ef0a2c2` is public.** Branch `archive/fig2-4-ef0a2c2b` on github.com/AllenCell/biofile-segmentation has head
  `ef0a2c2b37f9a4fd5e45344a0dc69d41eb3f4b7e` → `gh api`, recorded in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/github_archive_branches.out`. It is
  not an ancestor of `origin/main` → `git merge-base --is-ancestor`.
- **Runner, subcommands, `exist_ok=False` and `SOURCES`** → `git show ef0a2c2b37f9:scripts/caax_smoothing_sweep.py`
  (`main`, `prepare`). That it calls `orchestrator.run_segmentation` with `nuclei_input_override`,
  `cyto_input_override` and preloaded models → `scripts/caax_parameter_sweep.py` lines 588–598 at the same commit.
- **Commit and file hashes in the study's provenance** → `F:\BFS_CAAX_z_smoothing_20260919\provenance\code_version.json`.
- **No launch command recorded** → `logs/{supervisor,cpsam_console,cpdino_console}.log` and `provenance/` (read).
  The first lines are a traceback and model log lines, not a command.
- **The runner writes the case CSV, sets `invert` on the model object and passes the loaded models** →
  `scripts/caax_parameter_sweep.py` lines 558–600 at `ef0a2c2`. The CSV has the header `Parameter,Value` → `head`.
- **The pinned CSV equals the run folder's CSV without CR** → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/paper_params/SOURCES.out`. It has no `seg_tile_grid`
  row → `grep -c`. `tune analyze` gives no findings → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/paper_params/tune_analyze.out`.
- **Tier-1 script placeholders.** `run_tier1.sh` now writes `<FIGREPO>` and `<PUBLISHED>` itself; the recorded files
  had been edited by hand. A clean-shell re-run differs from `tier1/` only in wall time and the PDF's date and hash
  → `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/tier1/rerun_2026-10-27.out`.

## Not checked

- The ND2 acquisition.
- The preprocessing of the crops.
- Mask regeneration.
- Fonts other than the workstation's Windows Arial.

## Status on BFS main 1f79d49aa (2026-11-12)

CPU only, on 2026-11-12. Each `.out` file in `verification/main_1f79d49aa/` starts with its command.

- **Published files** (TIFF `1959a5e7…`, PDF `22292872…`, provenance v21 at `5526b2c`, unchanged since `4955410`).
  → `git show <ref>:figures/graphical_abstract.{tif,pdf} | sha256sum` at `4955410` and `origin/main`;
  `figures/provenance/graphical_abstract.json` (last version).
- **The PDF is byte-stable.** → `metadata={"CreationDate": None}` in
  `git show origin/main:src/bfs_figures/workflows/figures/graphical_abstract.py`; `git log -- <that file>` (`3590b76`,
  then `418613d` for the colours).
- **The section asset: 36 image and comparison arrays equal, labels 80 → 73.** → `section_diff.py` → `section_diff.out`.
- **The label case's receipt** (pin `603916d8…`, `seg_roi_extend_dim_edges=False`, ROI z end 105 against 112 with #825,
  682 cells; Beaker 681) → `ga_case.py` → `ga_case.out`.
- **The version-18 CSV against the Figure 3 pin** → `pin_vs_fig3_pin.py` → `pin_vs_fig3_pin.out`. That the version-18
  CSV still equals its F: source → `pin_sources.out` (`common/pin_params.py --check`).
- **Hashes, the migration check and the Beaker chain** → `../fig3_caax/verification/main_1f79d49aa/` (`figmain_hashes.out`,
  `check_pins.out`, `beaker_vs_republish.out`).
- **The tier-1 dry run** → `../regen/routes/fig2_4.md`, "Post dry run", row `final`.

**Not run here (deferred):** `verification/run_tier1.sh` at figures main `b9e05d5`, and any GPU route.
