# Figures 2–4 regenerated on BFS main (the republish run)

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

The authors decided that the published Figure 2–4 masks must be reproducible on main. Where main differs, the
difference must be fixed or shown to be intended, and the figures are republished from main's output. This folder
holds the diagnosis for each area, the republish run and its results. The republished data is in
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/*/*/BFS_repro_main_20261027/republish_v5/` (`/mnt/d/...` in WSL), a run on BFS main `defadd9e6`. It is complete and
was published in bfs-paper-figures PR #17 ([Results](#results-of-the-republish-run)).
`D:\BFS_repro_main_20261027\republish\` holds the first republish (main `f30b1d277` plus #857, TensorRT 11.1). It
is kept for comparison, and its masks are superseded (see [The first republish](#the-first-republish-superseded)).
The `RESULTS.md` reports below hold the diagnosis and the first republish's validation.

| Area | Report | What it settles |
|---|---|---|
| Figure 2, S2, S3 (H2B nuclei) | [fig2/RESULTS.md](fig2/RESULTS.md) | Why main's masks differ, the validation of the republish, and the job list |
| Figure 3, 3E/F companion, S4 (CAAX cells) | [fig3/RESULTS.md](fig3/RESULTS.md) | The same for the 400 cell masks |
| Figure 4, 4G/H companion, S6 (ablation) | [fig4/RESULTS.md](fig4/RESULTS.md) | The same for the 404 masks only Figure 4 uses. Its other 397 masks are Figure 2/3 cases |
| Preprocessing for Figures 2–4 | [preprocessing/RESULTS.md](preprocessing/RESULTS.md) | Settings recovered and byte-compared on main; the republish reads the published stacks as frozen inputs |
| Every other figure and table, on main `df2b8ce56` (v2.39.0, current main on 2026-10-31), and the reruns on main `1f79d49aa` of 2026-11-11 | [MAIN_2_39_RERUNS.md](MAIN_2_39_RERUNS.md) ([2026-11-12 update](MAIN_2_39_RERUNS.md#update-2026-11-12-reruns-on-bfs-main-1f79d49aa)) | What was rerun, the result against the published run, and what would change if it were replotted |
| The guides' Beaker routes, on the image of `df2b8ce56` | [beaker/README.md](beaker/README.md) | Every route whose inputs could be uploaded, run end to end on Beaker and compared with the workstation runs |
| The regen queue, on the image of release v2.40.0 (2026-11-09 to 11-12) | [../regen/README.md](../regen/README.md) | 41 routes, including this republish's chain (`fig2_rep_*`, `fig3_rep_*`, `fig3_rep_s5`, `fig4_rep_*`); results in each guide's status section |

## Why main differs, in one paragraph

Three changes alter the masks on main, and nothing else does. Every other difference traced back to one of them.

- **#825 (`117f1e9c0`) grows the automatic ROI through dim edge tissue.** It changes the network input of
  36 masks in Figure 2, 144 in Figure 3 and 48 that only Figure 4 uses. **#857 (`568fced4e` on main) adds
  `seg_roi_extend_dim_edges`**, and with it set to False main returns the published box. This was checked by
  network-input sha256 on every affected case.
- **#804 (`6dd9432d0`) moves main to TensorRT 11.1 and torch 2.14.1.** TensorRT 11 cannot load the published
  TensorRT 10 plans, so main builds its own engines and every mask changes slightly.
- **The published TensorRT 10 FP16 engines were wrong on raw stacks, and #864 (`defadd9e6`) fixes the export.**
  SAM's neck `LayerNorm2d` (cpsam, cpsam_v2) is hand-written `mean`/`pow`/`sqrt`. On raw low-irradiance tiles
  `(x - mean)^2` reaches 188,356, above fp16's 65,504, so the token collapses to the layer's bias and cellprob just
  below the threshold rises by 5.8 logits. fp16 in only those two layers reproduces the published counts (66, 24,
  119 nuclei); PyTorch fp32 finds 9, 0 and 20. cpdino-vitb's TensorRT 10 engine lost precision in its fp16
  attention softmax (125 nuclei against fp32's 113). TensorRT 11.4 still overflows the same norm. From #864 on,
  every fp16 export keeps norms (including `LayerNorm2d`), softmax and GELU in fp32, which makes TensorRT match
  PyTorch fp32 (evidence: `D:\BFS_repro_main_20261027\fig2\netprobe\`). The published raw-stack cpsam, cpsam_v2
  and cpdino-vitb numbers were this error; the denoised stacks were barely affected.

On the published platform with the original plans, main's code reproduces the published masks byte for byte
wherever #825 does not change the input. The same code with the same engine is deterministic. A plan rebuilt with
its saved timing cache (#834) is byte-identical to the original.

## The republish run

- **Code.** BFS main `defadd9e6` (the #864 merge; it contains #857), worktree `/home/derekt/bfs_wt/main_v5`, env
  `bfs2-t114` (torch 2.15.0+cu134, TensorRT 11.4.0.106; [`../env/bfs2-t114.pip.txt`](../env/bfs2-t114.pip.txt)).
  Every case sets `seg_roi_extend_dim_edges=False` and asserts that it ran in that tree at that commit with no
  edits under `bfs2/`, and that the ROI detector received the setting and returned the published box.
- **Inputs.** The published preprocessed stacks are used as frozen inputs, pinned in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/preprocessing/out/frozen_inputs.sha256` (850 files, 234 GB). Main regenerates raw, black-reference and
  z-attenuation stacks byte- or voxel-exactly with the final pins (`preprocessing/pins/`). It cannot regenerate two
  things: the F2-H black reference (the published run hit a reader bug that #111 fixed) and the denoised stacks
  (GPU arithmetic, mean |Δ| 0.08–2.3 ADU even on the original code).
- **Engines.** TensorRT 11.4 FP16 plans (`TRT_ENGINE_VERSION` 5, the default fast mode; `seg_tensorrt_exact` off),
  one per checkpoint, shared by all three figures in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/models/BFS_repro_main_20261027/republish_v5/engines/<weights
  name>\`. The run builds them itself, once: the first Figure 2 case of each H2B model (`jobs\seed.jobs`) and
  `fig3\tools\build_engine_v5.py` for the four CAAX cell models (`jobs\fig3build.jobs`), with the exact
  `compile_model_trt` call the cases make. `fig3\tools\pin_engines_v5.py` writes their sha256 to
  `republish_v5\fig3\engines.json`; every later case loads and asserts them, and the Figure 4 worker asserts each
  folder's `weights.sha256`.
- **Scheduler.** `republish_v5\sched.py` (unchanged) runs the job lists on both GPUs, two slots each, in priority
  order: the engine seeds and builds, then Figure 2 (`fig2.jobs`), Figure 3 (`fig3.jobs`) and Figure 4
  (`fig4.jobs`, which also reuses Figure 2 and 3 masks). It writes `sched_log.tsv`, with failures in `failed.tsv`.
  The harnesses are the first run's, with only the tree, interpreter, output root, expected commit and plan
  version changed.
- **Assembly.** Each figure has `republish_v5\<fig>\assemble.sh`, which runs on CPU. It rescores every case with
  the figures repo's own scorer, stages the figure's frozen data, and writes `change_report.csv`: every number the
  figure, legend or guide shows, published against republished.
- **S3 and S5.** They score the Figure 2 and 3 masks against image edges, so they were regenerated after this run,
  on its masks ([S3](../fig2_h2b/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30),
  [S5](../supp_s5_cell_boundary/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30)). The
  hand-reviewed debris exclusions, keyed to published label ids, carried over without an author decision: every
  one has a mutual best match in the regenerated references.

| Job list | Cases | Validation case | Result |
|---|---|---|---|
| `seed.jobs` (Figure 2) | 4 | F2-H-S24 cpsam restored, F2-H-S21 cpdino restored, F2-H-S21 cpsam_v2 raw, F2-H-S21 cpdino-vitb raw | Published network inputs on all four; engines built; restored object counts equal the first republish (270, 141) |
| `fig3.jobs` | 400 | F3-H-S00 cpsam restored | Published ROI box; nuclei and cell network inputs and eval kwargs equal published; 302 nuclei, 318 cells after harmonization; 252 s |
| `fig4.jobs` | 404 in 48 lines | `fig4_F3_cpsam_br_00` (10 cases) | 10/10 nuclei and cell network inputs equal published; F3-H-S04 gets the pre-#825 box; cell Dice 0.985–0.990 and nuclei Dice 0.9995–0.9998 against the published masks |

## Results of the republish run

**Complete, and published.** The engine seeds started on 2026-10-29 at 12:28. The last Figure 2 case ended at
17:50, the last Figure 3 case at 02:55 on 10-30 and the last Figure 4 line at 10:39 (`republish_v5\sched_log.tsv`).
One Figure 3 smoke case stopped on a stale absolute output path in `fig3\tools\cases.jsonl`; after the fix it ran
again as `F3-H-S00__cpsam__restored#retry`. No other case of these lists failed (`failed.tsv`). Each figure was then
assembled on CPU, and its staged data and rebuilt artwork went into bfs-paper-figures **PR #17** (branch
`feat/regenerate-figures-2-3-on-main`, commits `0c2fdc5`..`2da5c73`), merged on 2026-10-30 as merge commit
**`4955410`**. The manuscript numbers were updated in bfs-paper **PR #11**, merged as `3f1532a`.

Nothing that makes a mask changed on main after `defadd9e6`: `git diff --stat defadd9e6 df2b8ce56 -- bfs2/segmentation
bfs2/preprocessing bfs2/tracking bfs2/io bfs2/utils bfs2/config` is empty. These masks were therefore also
current main's on 2026-10-31 (v2.39.0). The reruns of the other figures on that commit are in [MAIN_2_39_RERUNS.md](MAIN_2_39_RERUNS.md).

**On main `1f79d49aa` (2026-11-12).** These masks also stand for `1f79d49aa` (v2.41.0), by reading the diffs, not by
a rerun on that commit. Between `df2b8ce56` and `1f79d49aa`, `bfs2/segmentation` changed in 8 files, through #877,
#879, #882, #873 and #894. #877, #879 and #882 act only on single-plane and 2D+stitched inputs: `eval_2d_stitched`
is not on the `3d_flows` path, and a `3d_flows` engine keeps its input channels (cells 2, nuclei 1). #873 sizes RAM budgets for the anchored-grid bands, fragment merge and out of
core, and #894 wraps the TensorRT import. `TRT_ENGINE_VERSION` is 5 throughout. `bfs2/segmentation` is identical at
v2.40.0 (`af631657c`) and `1f79d49aa`. The regen queue's reruns of this run on the v2.40.0 image agree with it:

- **Figure 2.** All 400 cases, every model-summary mean within 0.0013 of the published run.
- **Figure 3.** All 400 cases within 3 cells per stack, 91 cells over 157,112.
- **Figure 4.** In progress on 2026-11-12.

No mask is byte-identical, because each machine builds its own engines. Each guide's "Status on BFS main
1f79d49aa (2026-11-12)" section has the details.

| Figure | Assembly output (under `republish_v5\`) | What changed against the published figure | Figures commit |
|---|---|---|---|
| 2, S2 | `fig2\change_report.csv` (1,440 of 2,584 rows change) | Restored-input AP50 moves by at most 0.0054. Raw-input AP50 falls where the published engines overflowed. At low irradiance: cpsam 0.171 → 0.008, cpsam_v2 0.419 → 0.091, cpdino-vitb 0.548 → 0.420. At high irradiance: cpsam 0.727 → 0.657, cpsam_v2 0.811 → 0.718. cpdino raw moves by less than 0.001. No legend constant changes. F2-L-S01 cpsam raw has no objects and scores AP 0. | `0c2fdc5` data, `0d0079f` artwork |
| 3, 3E/F companion, S4 | `fig3\change_report.csv`, `fig3\change_summary.md` | Cell AP50 moves by less than 0.02 in every arm. The largest move is low-irradiance cpsam_v2: raw 0.821 → 0.840, restored 0.952 → 0.967. Restored cpdino, the reference, is unchanged. Reference counts move by one cell: 7,150 → 7,151 high, 12,030 → 12,029 low. Restored cpsam AP at IoU 0.9 rises: 0.749 → 0.833 high, 0.715 → 0.794 low. | `10ec4ab` |
| 4, 4G/H companion, S6 | `fig4\assembly\final\change_report.csv`, `assembly_status.json` (800/800 cases scored, 0 missing) | Predictions: 404 from `fig4.jobs`, 200 Figure 2 and 196 Figure 3 masks of this run. cpdino moves by at most 0.0015 AP. At low H2B irradiance cpsam raw, black-reference and z-attenuation AP50 fall from 0.171, 0.202 and 0.237 to 0.008, 0.012 and 0.027. At high H2B irradiance they fall by 0.067–0.073. | `0e01bf1` data, `f90bfaf` examples |
| S3 | see the [Figure 2 guide](../fig2_h2b/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30) | 1,468 / 749 → 1,415 / 642 paired nuclei, and five other legend numbers | `0229359` |
| S5 A–E, page 3, perimeter review | see the [S5 guide](../supp_s5_cell_boundary/README.md#regeneration-on-the-masks-from-bfs-main-defadd9e6-2026-10-30) | 1,739 / 2,921 → 1,734 / 2,851 paired cells; the human comparison reads 250–280 nm (was 190–280 nm) | `46fbc96`, `fd8cf8d` |
| Tables S1, S2; graphical abstract | the full rebuilds `d1b396e`, `2213d1b`, `2da5c73` | `table_S1.csv` and `table_S2.csv` are rebuilt from the new score tables. The graphical abstract (Figure 3 low-irradiance section) is rebuilt; it also took figures #19's label colours. | — |

**Figure 4 details.**

- **An empty prediction.** F2-L-S01 cpsam raw finds no nuclei. PyTorch FP32 also returns 0 objects from the
  published network input (below). The published mask's 24 objects came from the fp16 overflow. The figures repo's
  `matched_ablation.check_coverage` refused any empty prediction, so PR #17 adds a registry,
  `DIAGNOSED_EMPTY_PREDICTIONS`. Coverage now fails on an empty mask that is not registered, and on a registered
  case that is no longer empty.
- **Building from the frozen copy.** `fig4\bin\build_figures.sh` builds in an isolated copy of figures commit
  `958e372`. It applies the same registry to that copy with `fig4\bin\apply_fig4_empty_registry.py` before drawing.
- **TensorRT version.** `fig4\bin\stage.py` records TensorRT 11.4.0.106 in `provenance/republish.json`. The run
  receipts report 11.1.0.106, read from a stale `tensorrt` meta-package left in the env. The library every case
  loaded is `tensorrt-cu13` 11.4.0.106 (`tensorrt.__version__`).
- **Reproducibility of the staging.** A restage of the staged tables reproduces them byte for byte.
- **Object examples.** The four object examples were re-extracted with their published labels. Two of them no longer
  showed what their titles say, so `f90bfaf` chooses the cell examples by the documented rule. On the new table the
  rule gives 915 and 928; on the published table it gives the published 1132 and 899.

**Tools.** The v5 Figure 4 harness is archived in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig4/republish_v5/`. The Figure 3 engine
build and pin scripts and `engines.json` are in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish_v5/`. Each folder's
`SHA256SUMS` maps every copy to its original. The other v5 harness files differ from the first run's archived copies
([`fig2/republish/`](fig2/republish/), `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig3/republish/`) only in paths, the version string and
provenance text. `fig3\tools\assemble.py` also expects masks to differ where the engines differ. Each of these
diffs was read on 2026-10-31.

### Is the new raw-stack result the network, or TensorRT? (PyTorch FP32 check, 2026-10-30)

All 100 raw-input cpsam and cpsam_v2 cases of Figure 2 were run again with TensorRT off (`jobs\ptsmoke.jobs`, then
`jobs\fig2pt.jobs`): PyTorch eager with fp32 weights. The runner is `fig2_ptcheck\scripts\regen_case_pytorch.py`,
which is `regen_case.py` with the engine block replaced. Its masks are in `fig2_pytorch\<case>\`. They were scored
with the same scorer through a patched copy of the assembly (`fig2_ptcheck\assemble.sh`), and compared with
`fig2_ptcheck\compare_pytorch_trt.py`. The comparison asserts that the other 300 cases are the same files in both
scorings, and that every PyTorch mask has the sha256 that was scored.

| Power | Model | Mean AP50, PyTorch | Mean AP50, TensorRT 11.4 | Largest per-stack \|ΔAP50\| | Stacks with the same count |
|---|---|---|---|---|---|
| high | cpsam | 0.6566 | 0.6568 | 0.0063 | 21/25 |
| high | cpsam_v2 | 0.7179 | 0.7182 | 0.0073 | 20/25 |
| low | cpsam | 0.0081 | 0.0078 | 0.0073 | 25/25 |
| low | cpsam_v2 | 0.0906 | 0.0906 | 0.0007 | 21/25 |

(`fig2_ptcheck\pytorch_vs_trt_summary.csv`; per case `pytorch_vs_trt_cases.csv`.) In 87 of 100 cases the counts are
equal; in the other 13 they differ by one object. F2-L-S01 cpsam raw has 0 objects in both. The regenerated
raw-stack scores are what the network gives in fp32.

The figures repo's scorer (`score_figure2_reference_options.py`, at `958e372`) scored all 50 scenes, then segfaulted
in its export step. The traceback in `fig2_ptcheck\assembly\scoring_debug.log` ends in `export` → `read_csv` → pandas
2.3.3's default C float parser. When this was investigated, the crash reproduced on local disk, when F2-H-S19's
`stack_scores.csv` was read after any earlier read. Reading with `float_precision='round_trip'` avoids it, so
`compare_pytorch_trt.py` reads the per-scene `stack_scores.csv` files with that option instead of using the export.

### How sensitive are the raw-stack scores to the cellprob threshold? (2026-10-30)

The sweep covers 200 cases: fine-tuned cpsam and cpdino, raw and restored input, 50 stacks (`jobs\swsmoke.jobs`,
then `jobs\sweep.jobs`), on the v5 engines. `fig2\scripts\sweep_case.py` runs the network once per case. It writes
one mask per threshold: 0, −6 … −1, +1 and +2. It asserts that the network ran once, and that the threshold-0 mask
equals the Figure 2 mask voxel for voxel.

`sweep\sweep_score.py` scores every mask with the Figure 2 scorer, against the same references and the same retained
reference nuclei. At threshold 0 it reproduces Figure 2's per-stack AP50 for all 200 cases (`sweep_score.log`:
"200 cases compared, 0 differ"). Mean AP50 over 25 stacks, from `sweep\scores_summary.csv`:

| Power | Model | Input | −6 | −3 | 0 (Figure 2) | +2 |
|---|---|---|---|---|---|---|
| low | cpsam | raw | 0.169 | 0.063 | 0.008 | 0.000 |
| low | cpdino | raw | 0.476 | 0.313 | 0.162 | 0.076 |
| high | cpsam | raw | 0.819 | 0.758 | 0.657 | 0.560 |
| high | cpdino | raw | 0.879 | 0.867 | 0.823 | 0.772 |
| low | cpsam | restored | 0.934 | 0.958 | 0.948 | 0.902 |
| high | cpsam | restored | 0.956 | 0.969 | 0.957 | 0.940 |

**What the sweep shows.**

- **Raw input depends strongly on the threshold.** Restored cpsam stays between 0.90 and 0.97 at every threshold.
- **The published raw value matches the −6 threshold.** The published low-irradiance raw cpsam AP50, 0.171, is close
  to the new value at −6 (0.169). This is consistent with the overflow raising near-threshold cellprob by 5.8 logits
  (above).
- **The figures keep the published thresholds.** Figure 2 uses 0 for nuclei, and the figures were not redrawn at
  any other threshold. Restored cpdino is the reference, so it scores 1.0 at 0 by construction.

The scripts are archived in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/fig2_ptcheck/` and `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/sweep/`, with their job lists and the
two summary tables.

## The first republish (superseded)

The first republish ran 2026-10-27 21:49 to 2026-10-28 21:54 on `/home/derekt/bfs_wt/roi-optout` (main `f30b1d277`
plus #857, `b93568b15`), conda env `bfs2-trt11` (torch 2.14.1, TensorRT 11.1), with TensorRT 11.1 plans
(`TRT_ENGINE_VERSION` 4) copied from main builds. 848 job lines, no failures. Its Figure 2 raw-stack cpsam scores
fell far below the published ones (low-power AP50 0.171 to 0.008), which is how the published engines' fp16 error
was found. It also showed that main's own TensorRT export had the same class of error, which #864 fixes. Its
outputs stay in `D:\BFS_repro_main_20261027\republish\` for comparison. Its validation cases:

| Job list | Cases | Validation case | Result |
|---|---|---|---|
| `fig3.jobs` | 400 | F3-H-S00 cpsam restored | Published ROI box and network inputs; 311/311 cells; AP@0.9 0.737 → 0.873; repeat byte-identical |
| `fig2.jobs` | 400 | F2-L-S02 cpsam restored (a #825 case) | Published ROI box and input sha256; 110/110 objects; 0.65% of voxels differ; repeat byte-identical |
| `fig4.jobs` | 404 in 48 lines | `fig4_F3_cpsam_br_00` (10 cases) | 10/10 network inputs equal published; F3-H-S04 gets the pre-#825 box; cell Dice 0.985–0.990 |


## Beaker

The republish runs per-case scripts (`fig3/tools/run_case.sh`, `fig4/bin/run_line.sh`) that call
`orchestrator.run_segmentation` directly. They read the 234 GB of frozen preprocessed inputs and the shared
TensorRT plans from this workstation. They are not `bfs batch`, so on 2026-10-31 this run had no Beaker route.
Since then the regen queue runs the same harnesses on Beaker, with the inputs uploaded, as the routes
`fig2_rep_*`, `fig3_rep_*`, `fig3_rep_s5` and `fig4_rep_*` (`../regen/routes/fig2_4.yaml`, image v2.40.0). Their
results are above and in the guides. Two items were open on 2026-11-12: the Figure 3 assembly in the post step
exits 139, and two Figure 3 routes failed their delivery checks. The Figure 2–4
guides' own `bfs batch` routes have Beaker commands ([`../common/BEAKER.md`](../common/BEAKER.md)). One group of each
ran on the image of main `df2b8ce56` on 2026-10-31/11-01 and matches this run's masks
([`beaker/README.md`](beaker/README.md)): Figure 2 cpsam raw 478 of 479 nuclei matched, Figure 3 cpsam raw 11,288 of
11,289 cells, Figure 4 cpsam BR + z-attenuation 11,331 of 11,336 cells. The pins predate #857, so their `four_columns.py`
copies add `seg_roi_extend_dim_edges=False`, which gives the published ROI box, as every republish case sets it.
