# Evidence behind `datasets.csv` and `DATASETS.md`

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

> **Files named here by name only.** The scripts, logs and tables this page names without a folder that are no longer in `reproducibility/datasets_verification/` (for example `coverage.md`, `coverage_map.tsv`) are on VAST, in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/datasets_verification/`.

Every number in `../datasets.csv` comes from one of the commands below, run on 2026-10-27 (US Pacific) on
the paper workstation, read-only on every data drive. No command uses a GPU or imports a GPU library. Run
them from this folder.

## Files here

| File | What it is |
|---|---|
| `datasets_spec.py` | The hand-written part of every row: path, figures, role, source of record, copy decision and its reason. |
| `build_datasets.py` | Builds `../datasets.csv`, `filelists/*.tsv.gz`, `symlinks.tsv` and `totals.tsv` from the spec plus the listings, hashes and network checks below. |
| `walk_all.sh`, `walk_roots.txt` | The read-only `find -printf` listing of every walked root (type, size, mtime, path, link target, inode, link count). |
| `sha256/single_files.sha256` | `sha256sum` of every single-file row (models, engines, small annotation files) and of the VAST model copies. |
| `sha256/F_final_figures_engines.sha256` | `sha256sum` of the 12 plans in `F:\BFS_final_figures_20260921\engines`, relative to that folder. |
| `network_check.sh`, `stat_unc.ps1`, `probe_unc.ps1`, `network_paths.txt`, `network_stat.tsv` | Size and presence of every `\\allen` path (PowerShell from this workstation's Windows account) and of the Allen FMS S3 object behind each `proj0` path (`curl -I`). |
| `github_commits.sh`, `github_commits.out` | Whether each producing commit is on GitHub, and on which branch; which local branches hold the ones that are not. |
| `verify_manifests.sh`, `verify_manifests.out` | Re-checks the existing hash manifests the CSV points to, the figures repo's `BUILD.json` sources, and that no new file is git-ignored. |
| `recorded_hashes.py`, `recorded_hashes.out` | For each hashed single file, the guide files that already record that hash (prefix match). |
| `extract_paths.py`, `path_occurrences.tsv` | Every path named in the provenance records, manifests, receipts and guides. |
| `coverage.py`, `coverage.md`, `coverage_map.tsv` | Maps every extracted path to a row, lists what maps nowhere and why, checks symlink targets, and totals the bytes to copy. |
| `filelists/<dataset_id>.tsv.gz` | Relative path, type, size, mtime (UTC) and link target of every file and symlink of a folder row, written for every folder row that no ancestor row already lists. |

## Checks

1. **Paths named anywhere.** `python3 extract_paths.py .. <figures checkout> path_occurrences.tsv` (run on 2026-10-27 with bfs-paper-figures `958e372`)
   scans every `*.md` in `..` (all guides, `common/`, `env/`, `ctc/`, `fig5_lattice/{review,truth}`,
   `fig6_liberali/`, `verification_all/`; not `regen_main/`, which another workflow was writing), every other
   text record under `..` below 2 MB, and in the figures repo: `figures/PROVENANCE.md`, every
   `figures/provenance/*.json` `primary_data` entry (current and superseded versions separately),
   `figures/BUILD.json` `sources`, every manifest's `source_path`, `local_path` and `local_paths` (parsed with
   PyYAML), every `data/**/receipt*.json`, and the four files that prose `source_path` values delegate to
   (`data/figure2_followup/{audit,reference_and_calibration_evidence}.json`,
   `data/figure3_colonies/metadata.json`, `data/review_views/metadata.json`). Windows paths are mapped to
   `/mnt/<drive>`, and each path is resolved to its longest prefix that exists on disk.
2. **Sizes and file counts.** `bash walk_all.sh <listing folder>` (listings are about 1 GB and are not
   committed). The listings were taken between 17:23 and 19:03 PDT; the first pass had no inode fields
   (`walk_all.sh` now always writes them). Rows marked "in progress" were walked directly at build time
   instead (about 20:30 PDT). `size_bytes` is the sum of `find %s` over regular files: the bytes a copy that
   does not keep hard links writes. Symlinks are counted in `symlinks`, never followed, and their bytes are not
   in `size_bytes`.
3. **Hard links.** The 300 largest files of every walked root were `stat`-ed for their link count. Roots with
   multi-linked files were listed again with inode and link count: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/{scaling2,
   fig5_main, final_trif, final_trif_merged, CTC, exp/combined_r6, exp/labelfix_final, exp/r5_base,
   repro_main_d41, supp7_validation_20261022, segooc, work}`, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_tracking_figure`,
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/single_tp_3500008568_20260501_25_5` and the four `C:\dev\BFS2_*` installs. For those rows
   `unique_bytes` counts each inode once (`hardlinked_files` is the number of files with more than one link).
   No other root had a multi-linked file among its 300 largest; smaller multi-linked files there were not
   looked for.
4. **Single-file hashes.** `xargs -d '\n' -n1 -P4 nice -n 15 sha256sum < <list>` for 56 files (39 distinct hashes), all under 20 GB
   (`sha256/single_files.sha256`). `recorded_hashes.out` shows which guide already records each hash; every
   one the guides record matched (for example the four H2B checkpoints `c5a5f0b2`, `9351f5aa`, `61402296`,
   `7374a854`; the four CAAX checkpoints `8ffcbad4`, `79776ce9`, `b287c73d`, `0ee92104`; the Fig 2 plans
   `4a54a844`, `9cb2eb1a`, `2c750137`, `249137c0`; S1's `fad0dda2`, `5ea96286`, `0c02e196`, `bd9ebc62`,
   `31fdac85`, `814a24d0`, `15dcbc2c`, `8ebc0438`, `2d787291`).
5. **Copies already on VAST.** `/mnt/vast_models` is `\\allen\aics\lumenoid\bfs_models\models` (`mount`). Its
   `H2B_3D_compare_cpdino` (`61402296…`), `cpsam_20250930_083829` (`f9807c3d…`),
   `CAAX_cell_3D_compare_cpdino` (`b287c73d…`) and the two `Nikon_40x_WI_l1grad_boundary` checkpoints
   (`5ea96286…`, `0c02e196…`) have the same sha256 as the local copies, so those local rows have
   `copy_needed = no`.
6. **Network and cloud data.** `bash network_check.sh <output folder>` writes `<output folder>/network_stat.tsv`
   and compares it with the recorded `network_stat.tsv` here, exiting 1 if they differ. The record itself is never
   rewritten. Until 2026-10-27 the script wrote over its own record, so the clean-shell re-check ran it from a copy
   (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/verification_all/rerun2/lane_d.sh`). The new version was re-run from a clean shell on 2026-10-27 into a
   scratch folder, and its table equals the record. On 2026-10-27:
   - present on `\\allen`: the F2-L ND2 (103,129,694,208 B), the S1 ND2 (75,098,226,688 B), the FMS copy of
     `br_20260622.nd2` (5,118,656,512 B) and the B2_1 label-free acquisition (3,469,488,128 B);
   - **not found**: the two Nikon1 20251118 ND2s at their `proj0` paths (the deepest existing folder lists 0
     entries), and all four OpticalControl black references `br_20251118_Nikon1`, `br_20251119_Nikon1`,
     `br_20260428`, `Nikon0\br_20260622` (their `Nikon1` / `Nikon0` folders list 0 entries);
   - the Allen FMS S3 objects for every `proj0` path answer `HTTP 200` with `x-amz-replication-status:
     COMPLETED`, including the two ND2s that are gone from `proj0` (255,885,279,232 B each).
   - No `*.nd2` file is in any walked listing, so no local copy of a black reference was found.
   - The ND2s were not hashed: no record holds a hash to compare with.
7. **Code.** `bash github_commits.sh > github_commits.out`. `175cfb187` and `dd9e9218` (S7's published BFS
   columns) and figures commit `4011961` are **not on GitHub** (HTTP 422). The first two are only on local
   branches of `C:\dev\BFS_main_local_github_runners\BFS` (`exp/combined-r6`, `exp/fixes-on-780`, …), and
   `4011961` only on `backup/boundary-alignment-v2-prerebase` of `C:\dev\bfs-paper-figures`. The F: worktree
   `bfs-paper-figures-boundary-alignment` that the Fig 2 guide named "the clean checkout at 4011961" is at
   `e55b851` (`feat/boundary-alignment-v2`), and `4011961` is not an ancestor of it. `ef0a2c2b37f9`,
   `fb976f7e7`, `7285986cf`, `e29bda9bc`, `8ec5ffe75` and `14a93ff8b` are on GitHub as `archive/*` branches.
   For the S9 ones, an earlier `gh api` call in this session (output not saved) returned
   HTTP 422 for `fb976f7e7`, and the later saved check (`github_commits.out`) finds the archive branches, so they
   were most likely pushed on 2026-10-27. The index's commit table and the performance guide said they were not
   on GitHub. Both were corrected on 2026-10-27, and the Fig 2 guide's "at 4011961" too.
8. **Existing manifests.** `FIGREPO=<figures checkout> bash verify_manifests.sh | sed "s#$FIGREPO#<figures checkout>#g" > verify_manifests.out`:
   - Fig 6 `models/SHA256SUMS`: 4/4 OK;
   - `regen_test/engines/SHA256SUMS.txt`: 8/8 OK (4 copies and the 4 originals it names on F:);
   - `sha256/F_final_figures_engines.sha256`: 12/12 OK;
   - `ctc/data_manifest.sha256`: all 38,184 listed files exist (37,140 under `F:\BFS_tracking_figure\CTC`,
     1,044 under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/CTC_Tracking_Data/BFS_tracking_figure/CTC`); their hashes were not recomputed;
   - `figures/BUILD.json`: 2,242 sources, all tracked at `958e372`, all with the recorded git blob. The
     tracked `data/` is 1,923 files, 801,429,375 B.
9. **Figures-repo review sheets.** `reviews/lattice-annotations-2026-10-06/user_annotations/` is ignored by
   the figures repo (`.gitignore` line 37, `git check-ignore -v`), so the reviewer's original sheets on C: are
   in no repository. The BFS sheet's sha256 (`73bcfdfb…`) equals the frozen
   `data/lattice_tracking_2026-10-06/completed_bfs_review/annotations.csv`; the HOCT sheet (`5fdd6142…`)
   differs from the frozen deduplicated `completed_hoct_review/annotations.csv` (`a6052b21…`).
   `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/annotations/dev/BFS_cell_fragment_harmonization/BFS/review/` is git-ignored in that checkout (`git status
   --ignored`).
10. **Worktrees.** The six `F:\seg_boundary_alignment_score\bfs-paper-figures-*` folders each have a `.git`
    file pointing into `C:\dev\bfs-paper-figures\.git\worktrees\` (`cat <dir>/.git`).
11. **Symlinks.** `build_datasets.py` resolves every symlink in every row with `os.path.realpath`
    (`symlinks.tsv`); `coverage.md` shows the row each target lies in. The Figure 6 runs reach
    `sweeps/seg/G_seg_b`, `sweeps/dncyto4_b1/preprocessed/...`, `sweeps/dncyto4_b2/preprocessed/...`,
    `sweeps/mitofix/masks_full` and `sweeps/finetune/eval/cpsam_v5_seg` only through symlinks; those five are
    rows of their own. After that, every link target is inside a copied row, except the ones `coverage.md`
    lists (deleted run inputs, `/home/derekt/million_dev`, and virtual-environment links).
12. **Not git-ignored.** `verify_manifests.sh` runs `git check-ignore` on every file written here: none is
    ignored (`__pycache__/` is deleted after each run).
13. **Coverage.** `python3 coverage.py --csv ../datasets.csv --occurrences path_occurrences.tsv --symlinks
    symlinks.tsv --figrepo <figures checkout> --out coverage.md` (after a final `extract_paths.py` run at about
    20:23 PDT, because other workflows were still editing the guides). Every path in the current and
    superseded provenance records, the manifests' `local_path(s)`, the delegated files (504 of 505), the
    receipts (126 of 127) and `BUILD.json` (2,242 of 2,242) maps to a row. What does not map is listed in
    `coverage.md` with its reason: prose `source_path` values, a conda-env file in a receipt, BFS and
    figures-repo checkouts named for their code, drive roots in prose, elided paths (`F:\…`), system fonts,
    and parameter values that point at data no figure reads (a 1.2 TB unrelated project, a bead acquisition,
    a colleague's classifier path, the other wells of plate 3500008816).

## Not verified

- The black references and the two Nikon1 20251118 ND2s on `\\allen`: only their absence at the recorded
  paths, seen from this workstation's account, is shown. Whether they moved, or are hidden from this account,
  was not established. (2026-11-01: the three Nikon1 black references are FMS files with public S3 copies, found by
  an FMS File Name search and recorded in `network_stat.tsv`, the spec and `../datasets.csv`. `coverage.md`'s
  "left to the authors" table was edited to match, not regenerated.)
- Hard links outside the 300 largest files of the roots that were not re-listed with inodes.
- Rows marked "in progress" were sized while another workflow was still writing them; their sizes will grow.
- `D_tracking_figure` (`decide`) has no inode listing, so only its plain size is known, and that counts every
  hard link in full (it is larger than the whole D: drive's used space, `df -h` in `verify_manifests.out`).
- Contents were not read: no image, mask or table was opened to check that it is what its name says, beyond
  the hashes above.
