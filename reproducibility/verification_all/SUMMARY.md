# Clean-shell re-run of every verification command (2026-10-27)

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/verification_all/` (for example `fig2_input_hashes.py`, `fig3_input_hashes.py`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/`.

Every check that a group report lists as passing was run again by the integrator. The command was taken as written
in the guide named in each row: its README, its EVIDENCE.md "Re-running" section, or the script's own usage line.
Each command ran in a new process through `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/run_job.sh`:

```
env -i PATH=<login PATH> HOME=$HOME CUDA_VISIBLE_DEVICES= GIT_OPTIONAL_LOCKS=0 bash --noprofile --norc -c "cd <cwd> && <command>"
```

- **Environment.** No other variable was inherited. The only variables set were the ones the guide's command sets
  itself (`FIGREPO`, `PUBLISHED`, `OUT`, `WORKSPACE`, `WORK`, `SCRATCH`, `PY`, `SOURCE_DATE_EPOCH`).
  `GIT_OPTIONAL_LOCKS=0` only stops `git status` from rewriting index stat caches in other clones. No check reads
  it.
- **Hardware and writes.** No GPU was used. Nothing on D:, F: or in another group's folder was written.
- **Figures checkout.** A detached worktree of bfs-paper-figures at `958e372ae92762d2ba15a16d0a063737fad42f5e`.
  Its `results/` and `.venv/` were moved away first, so every build and environment here is fresh. It was
  `git status`-clean before and after.
- **Published files.** `PUBLISHED` was a read-only checkout of PR #8's current head `1e45cf4`. It differs from
  `958e372` only in `.coderabbit.yaml`. Its `figures/*.pdf`, `*.tif`, `*.csv` and `*.md` have the same sha256 as at
  `958e372`.
- **Guides.** They came from the `feat/reproducibility-workflow` worktree: commit `872929ce1` plus the uncommitted
  work of 2026-10-27.
- **Order.**
  1. Everything that needs the figures-repo `images` extra.
  2. The scripts that run a plain `uv sync --frozen`: Fig 5, S7, S1, performance and tables.
  3. `uv sync --frozen --extra images` again, for `fig4_4`.

  Checks that need only the conda `bfs2` env or the standard library ran alongside. Total wall time was about
  30 minutes on a shared, loaded machine.
- **Paths in the logs.** `<scratch>` stands for the integrator's temporary folder. It is not part of any command a
  reader needs.

**How a row is judged.** Each log's body was compared with the output the group recorded for the same check, after
normalising scratch and checkout paths, wall times, RSS and dates. Every line that still differed was read, and its
cause is in the Note column; the diff is in `<log>.diff`.

- **PASS**: the guide's claim reproduced.
- **FAIL**: the claim did not reproduce, or it reproduced only because of a scratch path, an undocumented variable
  or a manual step.
- **NOT RUNNABLE AS WRITTEN**: the guide gives no command that can be typed.
- **FINDING**: an extra integrator check.

## Result

**64 group checks: 62 PASS, 1 FAIL, 1 NOT RUNNABLE AS WRITTEN.** There are also 2 environment steps, both PASS,
and 4 integrator findings. Two of the passes needed a second attempt because of my own command transcription
(`fig3_3`, `fig5_4`). Each one also exposes a documentation gap, given in
its Note.

- **Tier 1.** Every journal file of every item except Figure 6 rebuilt with the published sha256. The
  graphical-abstract PDF and the xlsx are the exceptions: they are content-identical, with only timestamps
  differing.
  - The builds ran under uv's own CPython 3.13.14. The groups' builds had run under conda-forge 3.13.12. Both give
    the same bytes.
  - The Figure 5, S1, S7, S8–S10 and table builds also succeed after a plain `uv sync --frozen`.
- **FAIL (`s1_10`).** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/model_hashes.out` is a checksum file that names two files in
  `/home/derekt/bfs_wt/figrep_s1/`, a per-agent copy of the figures repo. `sha256sum -c` passes only on this machine.
- **NOT RUNNABLE AS WRITTEN (`fig4_10`).** Fig 4's `prep_runs.py` and `match_snapshots.py` are given only as usage
  patterns, and the arguments behind their 6 recorded outputs are not recorded.
- **Stale records.** These are not failures of the claim:
  - `fig2_1`: `g1.out` says `ef0a2c2b3` is "Not a valid object name" in `/mnt/c/dev/bfs_main/BFS`. It is now present,
    and on GitHub as `archive/fig2-4-ef0a2c2b`.
  - `s5_7`: `legend_numbers.out` ends with 3 lines from an unrecorded command.

## Every command

| Log | Group | Check | Command as documented in | Exit | s | Lines differing from the recorded output (after normalising; explained in Note, diff in `<log>.diff`) | Result | Note |
|---|---|---|---|---|---|---|---|---|
| integrator_0 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_0.log`) | all | Create the figures-repo env from scratch: `uv sync --frozen --extra images` | every tier-1 section | 0 | 1 |  | **PASS** | A fresh `.venv` built from `uv.lock`. In a clean shell uv picked its own CPython **3.13.14**; the groups' builds used conda-forge 3.13.12. Every later build was byte-identical anyway. |
| fig1_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_1.log`) | fig1 | Tier 1 Fig 1 + GA build, compare, isolated CRM rebuild (`tier1/run.sh`) | fig1_platform/EVIDENCE.md 'Re-running' | 0 | 178 | 10 lines differ | **PASS** | `compare.out`: CONTENT IDENTICAL. `figure_1.pdf`/`.ai` `595f5056…` byte-identical. The isolated CRM rebuild passes. The GA PDF differs only in `/CreationDate`, as recorded. |
| fig1_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_2.log`) | fig1 | t2_reextract.py: stage volumes, planes, phenotype CSV, division crops | fig1_platform/EVIDENCE.md 'Re-running' | 0 | 87 | 2 lines differ | **PASS** | Equal to `t2_reextract.out`. The record's extra lines are only the timing and `exit=0` the group appended. |
| fig1_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_3.log`) | fig1 | t2_meshes.py: 3 meshes array-identical | fig1_platform/EVIDENCE.md 'Re-running' | 0 | 15 | 2 lines differ | **PASS** | Equal to `t2_meshes.out` (apart from the appended timing line). |
| fig1_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_4.log`) | fig1 | t2_classifier_replay.py (scikit-learn 1.9.0) | fig1_platform/EVIDENCE.md 'Re-running' | 0 | 7 | 2 lines differ | **PASS** | Equal to `t2_classifier_replay.out` (apart from the appended timing line). |
| fig1_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_5.log`) | fig1 | t2_sources.py: 139 input/source hash checks | fig1_platform/EVIDENCE.md 'Re-running' | 0 | 49 | 2 lines differ | **PASS** | 139 OK, 0 failures. Equal to `t2_sources.out`. |
| fig1_6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_6.log`) | fig1 | t2_perf_logs.py: Fig 1D rows, 43.8x / 3.07x | fig1_platform/EVIDENCE.md 'Re-running' | 0 | 1 | 1 lines differ | **PASS** | 43.76x / 3.067x, 0 failures. Equal to `t2_perf_logs.out`. |
| fig1_7 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_7.log`) | fig1 | Tier 1 GA build + compare (`run_tier1.sh`) | graphical_abstract/EVIDENCE.md 'Re-running' | 0 | 10 | 6 lines differ | **PASS** | CONTENT IDENTICAL. The TIFF `2893228f…` is byte-identical. The PDF differs in 4–5 bytes of `/CreationDate`, as the guide states. |
| fig1_8 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_8.log`) | fig1 | t2_abstract.py: GA sources, receipts, planes, crop, legend settings | graphical_abstract/EVIDENCE.md 'Re-running' | 0 | 10 | 2 lines differ | **PASS** | Equal to `t2_abstract.out`. |
| fig1_9 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig1_9.log`) | fig1 | pdf_date_check.py: /CreationDate is the only PDF difference | graphical_abstract/EVIDENCE.md 'Re-running' | 0 | 0 | 3 lines differ | **PASS** | SOURCE_DATE_EPOCH writes a UTC `Z` date, and `metadata=None` omits the field, as recorded. The guide's `[pdf ...]` does not say which PDFs to pass, so the cbc2069 line of the record was not reproduced. |
| fig2_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig2_1.log`) | fig2 | run_all.sh: a1-a12, g1, rescore, export, S2 sections/restage, S3 inputs/rereduce/legend, tier 1 (Fig 2, S2, S3) | fig2_h2b/README.md 'Every check, in one command' | 0 | 487 |  | **PASS (1 stale record)** | 20 of 21 checks equal their records, and tier 1 status is 0 (12 PDF/AI byte-identical, 7 SVG normalised-identical). `g1` differs: `/mnt/c/dev/bfs_main/BFS` now **has** `ef0a2c2b3`, which was pushed as `archive/fig2-4-ef0a2c2b` on 2026-10-27 23:11 UTC. The record says 'Not a valid object name'. |
| fig3_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_1.log`) | fig3 | Tier 1 Fig 3, montage, S4 build + compare (`tier1/build.sh`) | fig3_caax/README.md step 5 | 0 | 250 | 15 lines differ | **PASS** | `figure_3` `b1aa692f…`, montage `2cd573c3…`, S4 `23a0d2bb…` and its 4 pages IDENTICAL. The SVGs are canonical-identical. |
| fig3_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_2.log`) | fig3 | raster_compare.py rebuilt vs published (Fig 3, montage, S4), 100 dpi | fig3_caax/README.md step 5 / tier1/raster_compare.py usage | 0 | 4 |  | **PASS** | 0 differing pixels on every page (Fig 3, montage, S4 ×4). |
| fig3_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_3.log`) | fig3 | figures repo `scripts/verify_crm_reproduction.py --figures figure_3 --report <file>` | fig3_caax/README.md step 5 | 0 | 42 | 1 lines differ | **PASS (2nd attempt)** | PASS: isolated build matches. The first attempt crashed **after** the build because the `--report` folder did not exist. That was my path choice, but the script does not create the folder, so the guide should say the folder must exist. |
| fig3_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_4.log`) | fig3 | rescore.py F3-H-S00 F3-L-S14 | fig3_caax/README.md step 4 | 0 | 143 | 1 lines differ | **PASS** | Equal to `rescore/rescore.out` (ALL IDENTICAL). |
| fig3_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_5.log`) | fig3 | export_tables.py: 7 tables from 50 scene folders | fig3_caax/README.md step 4 | 0 | 10 | 1 lines differ | **PASS** | Equal to `rescore/export.out` (7/7 IDENTICAL). |
| fig3_6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_6.log`) | fig3 | sections/reextract.py: montage/S4/3E-F sections from F: | fig3_caax/README.md step 6 | 0 | 155 | 1 lines differ | **PASS** | ALL MATCH. Equal to `sections/reextract.out` apart from wall time. |
| fig3_7 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_7.log`) | fig3 | tier1/fonts.sh | fonts.sh usage line | 0 | 1 | equal | **PASS** | Equal to `tier1/fonts.out`. |
| fig3_8 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_8.log`) | fig3 | pr8/compare_heads.sh (1ad05aa78 vs 958e372) | compare_heads.sh usage line | 0 | 42 | equal | **PASS** | Equal to `pr8/compare_heads.out`. |
| fig3_9 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_9.log`) | fig3 | sections/npz_determinism.py | fig3_caax/EVIDENCE.md | 0 | 5 | equal | **PASS** | Equal to `sections/npz_determinism.out`. |
| fig3_10 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_10.log`) | fig3 | release/manifest_coverage.py | manifest_coverage.py usage line | 0 | 0 | equal | **PASS** | Equal to `release/manifest_coverage.out`. The manifest gaps it reports are still there. |
| fig3_11 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_11.log`) | fig3 | rerun_2026-10-27/run_work_checks.sh: all 24 work/ checks | fig3_caax/EVIDENCE.md 'Re-running' | 0 | 105 |  | **PASS** | 24/24 scripts exit 0. 20/24 outputs are byte-equal to `rerun_2026-10-27/out/`. `f`, `j` and `k` differ only in the print order of dict/set items (str hash seed), and `m` differs only in wall time. |
| fig4_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_1.log`) | fig4 | Tier 1 Fig 4, montage, S6 (`tier1/run.sh`) | fig4_ablation/README.md tier 1 | 0 | 104 | 7 lines differ | **PASS** | `figure_4` `fa28318d…`, montage `c13b1418…`, S6 `e8401df4…` BYTE-IDENTICAL. The SVGs normalise identical. |
| fig4_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_2.log`) | fig4 | tier1/hidden_drives.sh: rebuild with D:/E:/F:/allen hidden | fig4_ablation/README.md tier 1 | 0 | 130 | 1 lines differ | **PASS** | With an empty tmpfs over D:, E:, F:, allen and vast_models, the same three hashes were rebuilt. |
| fig4_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_3.log`) | fig4 | tier1/restage_overlays.sh: 4 overlay npz + metadata from F: | fig4_ablation/README.md step 5 | 0 | 134 | 1 lines differ | **PASS** | 4 npz plus `metadata.json` re-staged from F:, ALL IDENTICAL. |
| fig4_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_4.log`) | fig4 | figures repo `scripts/verify_figure4_overlays.py` | fig4_ablation/README.md tier 1 | 0 | 76 | 1 lines differ | **PASS** | PASS: both standard ablation outputs reproduce exactly with F: reads blocked. The script rewrites `docs/figure4-overlay-verification.json` inside the figures checkout, so I restored that file from a copy afterwards and `git status` is clean. |
| fig4_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_5.log`) | fig4 | tier1/render_diff.py published vs rebuilt, 150 dpi | render_diff.py usage line | 0 | 2 |  | **PASS** | 0 differing pixels at 150 dpi for all three PDFs. |
| fig4_6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_6.log`) | fig4 | make_workspace.sh + run.sh a1-a10, pin, mask_locations, rescore_shown_restored, rescore | fig4_ablation/EVIDENCE.md 'Re-running' | 0 | 208 |  | **PASS** | a1–a10, mask_locations and rescore are equal to `runs_2026-10-27/`. a6, a7 and rescore_shown_restored differ only in wall time and the scratch path. `pin.out` differs only in dict print order. All 20 regenerated pins equal `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/paper_params/fig4`, and all 11 committed files (10 pins plus `INDEX_fig4.json`) are byte-equal. |
| fig4_7 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_7.log`) | fig4 | g.sh, g2.sh, py.sh | fig4_ablation/EVIDENCE.md 'Re-running' | 0 | 17 |  | **PASS** | g.sh, g2.sh and py.sh are equal to their records. |
| fig4_8 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_8.log`) | fig4 | build_prep_index.py <out> vs committed paper_params/preprocessing | fig4_ablation/EVIDENCE.md | 0 | 1 |  | **PASS** | 7 pins plus `INDEX_preprocessing.json` rebuilt from F:, identical to `paper_params/preprocessing/`. |
| fig4_9 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_9.log`) | fig4 | f2h_prep_windows.py | fig4_ablation/EVIDENCE.md | 0 | 2 |  | **PASS** | Equal to `runs_2026-10-27/f2h_prep_windows.out`. |
| fig5_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig5_1.log`) | fig5 | pr8/tier1.sh: Fig 5 build, PDF/AI, SVG, 44 numbers | fig5_lattice/README.md PR #8 tier 1 | 0 | 25 | 1 lines differ | **PASS** | `figure_5.pdf`/`.ai` `6ffbf9fb…` BYTE-IDENTICAL. The SVG is identical after normalisation, and 44/44 numbers reproduce. Built after a plain `uv sync --frozen`. |
| fig5_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig5_2.log`) | fig5 | pr8/hash_chain.py | fig5_lattice/README.md PR #8 tier 2 (a) | 0 | 44 | 1 lines differ | **PASS** | Equal to `pr8/hash_chain.out`. |
| fig5_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig5_3.log`) | fig5 | pr8/rescore.sh: 11 tables | fig5_lattice/README.md PR #8 tier 2 (b) | 0 | 2 | 1 lines differ | **PASS** | 11 tables IDENTICAL. Equal to `pr8/rescore.out`. |
| fig5_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig5_4.log`) | fig5 | v33 compute_fig5_numbers.py --arm published + verify_numbers (figure, frozen) | fig5_lattice/verification/pr8/v33_rerun_2026-10-27.out header | 0 | 4 | 196 lines differ | **PASS (2nd attempt)** | BYTE_IDENTICAL `fig5_numbers.csv`, and 92/92 in figure and frozen mode. The record's header gives `--out-dir <scratch>`, but its body writes `<scratch>/numbers/fig5_numbers.csv` and compares `<scratch>/fig5_numbers.csv`. I followed the header and my `cmp` path was wrong, so the guide needs one exact command. |
| fig5_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig5_5.log`) | fig5 | S7 tier1.sh | ctc/README.md S7 | 0 | 17 | 1 lines differ | **PASS** | `supp_figure_7.pdf`/`.ai` `9e30fe8c…` BYTE-IDENTICAL. The SVG is identical after normalisation. |
| fig5_6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig5_6.log`) | fig5 | S7 tier2_checks.sh (source hashes, build_tables, PSC-01 rescore, panels C/D, check_dryrun, SHA256SUMS) | ctc/README.md S7 | 0 | 33 | 3 lines differ | **PASS** | Every step exits as expected, including both negative controls and `sha256sum -c` of models. |
| perf_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/perf_1.log`) | perf | run_all.sh (S8-S10, Table S4 tier 1, legend numbers, verify_sources --masks, reexport, rederive_s10, figures-repo checks) | performance/EVIDENCE.md 'Re-running' | 1 | 230 |  | **PASS (exit 1 as documented)** | S8 (4 PDFs), S9, S10 and `table_S4.csv`/`.md` are byte-identical, the SVGs normalise identical and the xlsx is cell-identical. `legend_numbers`, `verify_sources`, `reexport` and `rederive_s10` are equal to their records. The script exits 1, which EVIDENCE.md predicts: 6 FAIL lines for the S8 '4.5% dividing per frame' wording, plus the stale figures-repo `verify_segmentation_scaling_reproduction.py` (AssertionError). **`run_all.sh` overwrites the `*.out` records beside it**, so I ran a copy of `verification/`. Run in place, it would replace the evidence it is checked against. |
| s1_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_1.log`) | s1 | S1 tier1.sh | supp_s1_labelfree/README.md step 5 | 0 | 47 | 4 lines differ | **PASS** | `supp_figure_1.pdf`/`.ai` `59064c66…` BYTE-IDENTICAL. The 15/15 embedded PNGs are identical. Built after a plain `uv sync --frozen`. |
| s1_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_2.log`) | s1 | s1_restage.py: 11 sources, 18 assets, re-staging | supp_s1_labelfree/README.md step 4 | 0 | 37 | 5 lines differ | **PASS** | Equal to `s1_restage.out` (18/18 npz) apart from `time` lines. |
| s1_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_3.log`) | s1 | nellie_input.py | nellie_input.py usage line | 0 | 3 | equal | **PASS** | Equal to `nellie_input.out`. |
| s1_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_4.log`) | s1 | figures-repo pytest (3 files) | supp_s1_labelfree/EVIDENCE.md | 0 | 8 | 3 lines differ | **PASS** | 7 passed, the same tests as `pytest.out`. Only the pytest banner format differs. |
| s1_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_5.log`) | s1 | s1_params.py | s1_params.py usage line | 0 | 0 | equal | **PASS** | Equal to `s1_params.out`. |
| s1_6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_6.log`) | s1 | s1_log_extract.py | s1_log_extract.py usage line | 0 | 1 | equal | **PASS** | Equal to `s1_log_extract.out`. |
| s1_7 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_7.log`) | s1 | s1_timeline.sh | supp_s1_labelfree/EVIDENCE.md | 0 | 0 | equal | **PASS** | Equal to `s1_timeline.out`. |
| s1_8 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_8.log`) | s1 | venv_vs_tag.py (2 files differ from v2.34.0, exit 1 by design) | venv_vs_tag.py usage line | 1 | 95 | equal | **PASS** | Equal to `venv_vs_tag.out`. It exits 1 **by design** because the same 2 files differ from v2.34.0. |
| s1_9 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_9.log`) | s1 | megaseg_epoch.py | megaseg_epoch.py usage line | 0 | 4 | equal | **PASS** | Equal to `megaseg_epoch.out` (epoch 750). |
| s1_10 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_10.log`) | s1 | model hashes: `sha256sum -c verification/model_hashes.out` | supp_s1_labelfree/EVIDENCE.md | 0 | 58 |  | **FAIL (scratch path)** | Every hash matches on this machine. But 2 of the entries in `model_hashes.out` are `/home/derekt/bfs_wt/figrep_s1/data/platform_examples/*.json`, a per-agent copy of the figures repo. A colleague's `sha256sum -c` fails on those lines. They should name `<figures repo>/data/…`. |
| s5_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_1.log`) | s5 | S5 + perimeter review tier1.sh | supp_s5_cell_boundary/README.md tier 1 | 0 | 101 | 15 lines differ | **PASS** | 5+5 PDFs IDENTICAL (S5 `b5f4013e…`, review `ee307ff6…`). The 6 SVGs are EQUAL after normalisation. |
| s5_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_2.log`) | s5 | pdf_fonts.py | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 1 | 1 lines differ | **PASS** | Equal to `pdf_fonts.out`. |
| s5_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_3.log`) | s5 | masks_vs_figure3.py | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 65 | 2 lines differ | **PASS** | 72 masks have the Figure 3 sha256, and 0 differ. |
| s5_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_4.log`) | s5 | tier2_population.py | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 33 | 4 lines differ | **PASS** | Equal to `tier2_population.out` (4 tables BYTE-IDENTICAL). |
| s5_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_5.log`) | s5 | tier2_membrane_cnr.sh | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 115 | 1 lines differ | **PASS** | `membrane_shell.csv` BYTE-IDENTICAL. |
| s5_6 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_6.log`) | s5 | tier2_replay.py | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 30 | 3 lines differ | **PASS** | Equal to `tier2_replay.out` apart from the Python version line (3.13.14 vs 3.13.12). |
| s5_7 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_7.log`) | s5 | legend_numbers.py | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 0 | 4 lines differ | **PASS (record has unscripted lines)** | Every line the script prints is equal. The record also ends with 3 lines that `legend_numbers.py` does not print: round-2 32 planes/768 guides/depth 55.02–85.21, 4 planes with 0 located, and round-1 24 planes/576 guides. The command that produced them is not recorded. |
| s5_8 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_8.log`) | s5 | facts.sh | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 12 | 1 lines differ | **PASS** | Equal to `facts.out`. |
| s5_9 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_9.log`) | s5 | crops_vs_sources.py (56 crops) | supp_s5_cell_boundary/EVIDENCE.md 'Re-running' | 0 | 122 | 2 lines differ | **PASS** | Equal to `crops_vs_sources.out` (56/56 crops). |
| s5_10 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s5_10.log`) | s5 | figures-repo pytest (8 files) | supp_s5_cell_boundary/EVIDENCE.md | 0 | 7 | 1 lines differ | **PASS** | 69 passed, as recorded. |
| s1_11 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_11.log`) | s1 | Tables tier1.sh (S1-S4 CSVs, md, xlsx) | tables/README.md tier 1 | 0 | 3 | 4 lines differ | **PASS** | `table_S1`–`S4.csv` and `supplementary_tables.md` are BYTE-IDENTICAL. The xlsx differs only in `docProps/core.xml` created/modified, and all 4 sheet XMLs are identical. Built after a plain `uv sync --frozen`. |
| s1_12 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_12.log`) | s1 | tables_check.py | tables_check.py usage line | 0 | 1 | equal | **PASS** | Equal to `tables_check.out`. |
| s1_13 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_13.log`) | s1 | s3_rescore.sh | tables/README.md Table S3 | 0 | 8 | 4 lines differ | **PASS** | 11/11 + 11/11 byte-identical. Equal to `s3_rescore.out` apart from `time` lines. |
| s1_14 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_14.log`) | s1 | s3_review_update.py | tables/README.md Table S3 | 0 | 4 | equal | **PASS** | Equal to `s3_review_update.out` (8/8). |
| s1_15 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_15.log`) | s1 | s3_inputs.py | s3_inputs.py usage line | 0 | 9 | equal | **PASS** | Equal to `s3_inputs.out`. |
| s1_16 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/s1_16.log`) | s1 | s1_training_sets.py | s1_training_sets.py usage line | 0 | 0 | equal | **PASS** | Equal to `s1_training_sets.out`. |
| integrator_3 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_3.log`) | all | Restore the images extra after the plain-sync guides: `uv sync --frozen --extra images` | fig3/fig4/S5 tier-1 sections | 0 | 0 |  | **PASS** | Restored the images extra after the plain-sync guides. |
| fig4_10 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig4_10.log`) | fig4 | prep_runs.py / match_snapshots.py (arguments not given in the guide) | fig4_ablation/EVIDENCE.md | 0 | 0 |  | **NOT RUNNABLE AS WRITTEN** | The guide gives `prep_runs.py` and `match_snapshots.py` only as usage patterns. The arguments behind the 3+3 recorded outputs are not recorded. I rebuilt the F3-L `match_snapshots` call from the log path in its `.out` and it reproduced the first 9 of 18 lines, which shows the record holds two invocations. prep_runs was not attempted. |
| integrator_1 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_1.log`) | all | Fresh-clone simulation of PR #841 head (`git archive 872929ce1`) | integrator | 0 | 6 |  | **FINDING** | A fresh `git archive` of PR #841's head (872929ce1) holds only common, ctc and fig2–fig6. None of the 2026-10-27 work is committed. Every `*.sh` is mode 644, so `verification/run.sh a1.py` (Fig 4 EVIDENCE) and `./run_bfs.sh --dry-run` (CTC README) both exit 126, 'Permission denied'. |
| integrator_2 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_2.log`) | perf/fig1 | Hash inputs the guides call unhashed (S9 WSL engines; S10/Fig 1D inputs) | integrator | 0 | 65 |  | **FINDING** | The S9 WSL engines, recorded by size only, are now hashed: `h2b_cpdino_wsl` `cb86ba64c01a6d28…` (617,422,564 B) and `caax_cpdino_wsl` `824a13a88c2d61f3…` (617,943,756 B). The `h2b_cpdino_f2` engine re-hashes to `4a54a844…`, matching manifest.json. The S10 inputs C4/C5 hash to `57914aa8…`/`fd68346a…`, the values the Fig 1 guide records, but performance/README.md says the folder 'was not hashed'. |
| integrator_4 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_4.log`) | fig2 | Full sha256 of all 100 Fig 2 inputs vs the receipts' `input_sha256` (`fig2_input_hashes.py`) | integrator (closes a Fig 2 gap) | 0 | 335 |  | **FINDING (gap closed)** | All 100 Figure 2 inputs (50 scenes, raw and restored) hashed in full. Each one equals the single `input_sha256` that its 4 model receipts record, and each size equals `study.json`: **100 OK, 0 mismatch**. The guide had full hashes only for F2-H-S24 and F2-L-S21; the others were checked by size and mtime. |
| integrator_5 (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/integrator_5.log`) | fig3 | Full sha256 of the Fig 3 raw (verified vs study.json) and restored (newly listed) inputs (`fig3_input_hashes.py`) | integrator (closes a Fig 3 gap) | 0 | 576 |  | **FINDING (gap closed)** | 100 raw Figure 3 inputs: **100/100 equal the sha256 in `study.json`**. The 100 restored inputs had no recorded hash. They are now hashed and listed in the log, which a later check can compare against. The two S00 `caax_denoised` hashes (`e176e43b…`, `a1e649df…`) equal the values in `fig3_caax/README.md` and `figure3_matched_review/metadata.json`. |

## Completeness critic

Scope: every `README.md` and `EVIDENCE.md` under `reproducibility/`, plus the figures in bfs-paper-figures PR #8.

### 1. Broken relative links

The checker `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/critic.py`, re-run after this index was written, resolved every Markdown link and anchor in the
guides and in this index: **0 broken links and 0 broken anchors.**

Backticked paths such as `work/segooc/analyze_ooc.py` and `rejoin_fix_full_2026-10-22/…` are relative to D:, F: or
the figures repo, not to the guide. The `work/…` ones were checked and exist under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/work/`.

### 2. Scratch, `/tmp` and per-agent paths in guides and in records that checks read

| File:line | Path | Why it matters |
|---|---|---|
| `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/supp_s1_labelfree/verification/model_hashes.out` | `/home/derekt/bfs_wt/figrep_s1/data/platform_examples/{tom20_label_free,metadata}.json` | It is a `sha256sum -c` input, and it fails off this machine (`s1_10`). |
| `ctc/README.md:65`, `ctc/EVIDENCE.md:28` | `/tmp/bfs-figure-integration/` | The S7 run's scoring script came from a deleted worktree. The figures-repo copy is not proven to be the file that ran. |
| `fig2_h2b/EVIDENCE.md:62` | `/tmp/rmb.py` | A claim's evidence is an unarchived scratch script. |
| `ctc/README.md:301,375,376` | `/tmp/t`, `/tmp/div.parquet`, `/tmp/links.parquet`, `/tmp/lodo`, `/tmp/ship.json` | Example output locations. Harmless, but they should read `<new dir>`. |
| `fig2_h2b/EVIDENCE.md:13`, `supp_s5_cell_boundary/EVIDENCE.md:8` | `/home/derekt/bfs_wt/figures-review`, `/home/derekt/bfs_wt/figrep_s5` | Per-agent checkout paths stated as where checks ran. |
| `fig3_caax/EVIDENCE.md:4` | "session scratchpad that no longer exists" | Says the original `work/` runs cannot be repeated in their original folder. `run_work_checks.sh` replaces them. |
| `fig6_liberali/curation/README.md:155,295` | `/tmp/x`, "scratchpad" | Figure 6, not edited here |

### 3. Inputs that are practical to hash but had no full hash

| Item | State before | Integrator result |
|---|---|---|
| Figure 2: 100 benchmark input TIFFs | Full sha256 only for S24/S21; size and mtime for the rest | **Closed.** `integrator_4`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig2_input_hashes.py`: 100/100 equal the receipts' `input_sha256` |
| Figure 3: 100 restored input TIFFs | Hashes only for the two S00 scenes | **Closed.** `integrator_5`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/fig3_input_hashes.py`: the 100 raw inputs equal `study.json`, and the 100 restored inputs are now hashed and listed in the log |
| S9: two WSL fp16 engines (617 MB each) | Size only | Hashed: `cb86ba64…`, `824a13a8…` (`integrator_2`). Add them to `performance/`. |
| S10: input folder `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/bfs_3.14t_ProcessingTest` | performance/README says "not hashed" | The two TIFFs are `57914aa8…` / `fd68346a…` (`integrator_2`), the same values the Fig 1 guide records. Cross-reference them. |
| S1: raw ND2 and black-reference ND2 on `\\allen` | Not hashed | Not reachable from WSL here (`/mnt/allen` is empty). Needs someone with share access. |
| Figure 5: the 2.37.2 re-segmentation's local preprocessed copy | Deleted | Cannot be hashed any more. The authors must state its identity to F:. |

### 4. Commands that cannot run as written

1. **Every committed `*.sh` is mode 644** (`core.filemode=false`). A fresh clone gives exit 126, "Permission
   denied" (`integrator_1`), for:
   - `./run_bfs.sh`, `./run_hoct.sh` and `./score.sh` (ctc/README.md);
   - `verification/run.sh <script>.py` (fig4_ablation/EVIDENCE.md);
   - `FIGREPO=… OUT=… verification/tier1/restage_overlays.sh` (fig4_ablation/README.md);
   - `<BFS checkout>/reproducibility/fig2_h2b/verification/run_all.sh` and `…/tier1/run.sh` (fig2_h2b/README.md).
     These will also be 644 once committed.

   Fix with `git update-index --chmod=+x` on each, or write `bash <script>` in the guides.
2. **The tier-2 lines in the fig1_platform and graphical_abstract EVIDENCE files have the wrong relative path.**
   They read "From FIGREPO: `uv run … python verification/tier2/t2_reextract.py <FIGREPO>`", but `verification/…`
   is relative to the guide folder while the working directory must be FIGREPO. Use
   `<BFS>/reproducibility/fig1_platform/verification/…`.
3. **The Fig 4 `prep_runs.py` and `match_snapshots.py` arguments are not recorded** (`fig4_10`). I rebuilt one
   `match_snapshots` call from its `.out` header, and it reproduced the first 9 of 18 lines. The rest of the record
   comes from a second invocation.
4. **The Fig 5 v33 command record is inconsistent.** Its header says `--out-dir <scratch>`, while its body writes
   `<scratch>/numbers/fig5_numbers.csv` and compares `<scratch>/fig5_numbers.csv`. Put one exact command in
   `fig5_lattice/README.md` (`fig5_4`).
5. **`performance/verification/run_all.sh` writes its `*.out` beside itself.** Run in place, it overwrites the
   recorded evidence it is compared with, so it was run here from a copy. It should write to `$SCRATCH`.
6. **The figures repo's `verify_crm_reproduction.py --report <file>` crashes after a full build** if the report's
   folder does not exist (`fig3_3`, first attempt). The Fig 3 guide should say the folder must exist.
7. **`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/pdf_date_check.py [pdf ...]` does not say which PDFs to pass.** The record
   also reads `git show cbc2069:` output.
8. **The `uv sync --frozen` variants conflict.** The Fig 5, S1, S7, tables and performance guides use plain
   `uv sync --frozen`, which uninstalls scikit-image. Figures 1–4, S2–S6, the GA and the review then fail until
   `--extra images` is synced again. One instruction in [the index](../README.md#before-you-start) now covers this.
9. **`<python with pandas>` in fig5_lattice/README.md is unspecified.** Base `python3` worked.
10. **Figures-repo verifiers fail at the PR #8 head** (documented by the groups, not re-run):
    - `scripts/verify_figure1_reproduction.py`;
    - `scripts/verify_submission_defaults.py`;
    - `scripts/verify_segmentation_scaling_reproduction.py` (re-confirmed inside `perf_1`: AssertionError).

### 5. Items in figures PR #8 that no guide covers

- **Figure 6.** `figure_6.pdf`, `figure_6_draft_status.json` and provenance `figure_6.json` / `figure_6_companion.json`
  are in progress in a separate run. The draft status says `submission_ready: false`.
- **`figures/matched_*_20260922*`.** These are 10 folders, about 180 files, of the 2026-09-22 Figure 2/3 review
  builds (for example `matched_figure2_integrated_20260922_r09`). They sit inside `figures/`, and no guide covers or
  rebuilds them. The authors should remove them from `figures/` or label them as superseded.
- **`figures/preview/*.png`.** Only `figure_1.png` and `graphical_abstract.png` were compared (fig1 group). These
  are browsing copies, not journal files.
- **The release manifests.** The groups found gaps in `release/manifests/by-figure/`: S1 lists the historical H2B
  sources, S3 is over-inclusive, and S4 omits the high-power inputs. They are not figures, but a per-figure data
  bundle built from them would be wrong.

### 6. Packaging (PR #841)

`git check-ignore -v`, `git ls-files` and `integrator_1` show the following.

- **None of the 2026-10-27 work is committed.** That covers every new guide (fig1_platform, graphical_abstract,
  performance, supp_s1_labelfree, supp_s5_cell_boundary, tables), every edit to fig2–fig5/ctc, and this index.
  PR #841's head `872929ce1` holds only common, ctc and fig2–fig6.
- **`env/` is ignored.** The pattern `.gitignore:115 ENV/` matches because `core.ignorecase=true`. The pip records
  and `check_env.py` are therefore not in the PR, although the PR description says they are.
- **`ctc/original_scripts/` is ignored** (`.gitignore:181`).
- **Three cited logs are ignored** (`.gitignore:203 *.log`):
  - `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/fig1_platform/verification/tier1/out/build.log`;
  - `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/graphical_abstract/verification/tier1/build.log`;
  - `ctc/models/lodo_eval.log`.
- **The old `fig2_h2b/verification/build/` is ignored** (`.gitignore:11 build/`). It is no longer cited.

Add the ignored paths with `git add -f`, or add negations to `.gitignore`.
