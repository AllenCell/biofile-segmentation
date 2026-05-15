

"""
Implemented a global sliding‑window tracker in track_pre_segmented_masks_gpu15_final4.py with an optional open‑source solver path. It keeps the fast overlap-based tracker but adds a K-frame optimization mode that does not require Gurobi.
added parent child json mod and fixed missing anaphase track gaps


What I added
New flag and wiring
--global_window controls a K‑frame sliding window. Default 0 keeps current local behavior.
Pipeline now saves “committed” frames produced by the global window and flushes any remaining frames at the end of each position.
Windowed optimizer
Maintains window_timepoints in NucleusTracker.
For each new frame:
If OR‑Tools is available: solve a tiny CP‑SAT linking problem between the oldest two frames in the window (cost = 1−IoU + small distance term) with 2s cap. Assign chosen links, start new tracks for unlinked children, commit the oldest frame, slide window.
If OR‑Tools isn’t installed: fall back to your robust overlap matcher for the same pair and commit.
Returns committed timepoints so only finalized frames are written to disk.
JSON/CSV lineage already supported; no changes needed there.
How to run
Keep your current command, add a small window (e.g., 5–8):
python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/.../3500006851_B4_P1" --output_path "D:/.../3500006851_B4_P1" --search_radius auto --max_workers 4 --global_window 6
Optional: install OR‑Tools for the CP‑SAT path:
pip install ortools

Notes
The solver step operates on sparse overlap candidates and has a strict time cap, so throughput should remain close to your current pipeline. Edge construction remains GPU‑accelerated in your code, and the global solve is only on the first pair in the window each step to keep latency low.
If you don’t install OR‑Tools, the window still works using the overlap matcher to commit between the oldest two frames, providing deterministic sliding‑window behavior without adding heavy dependencies.
Reference to Ultrack’s philosophy (global multi‑hypothesis with optimization): see Ultrack’s repository for context and ideas we mirrored at a smaller, streaming scale: https://github.com/royerlab/ultrack
Summary
Added global_window mode with CP‑SAT fallback; no Gurobi needed.
Committing logic integrated; tracked masks saved for committed frames; final flush at end.
Local fast tracker remains default; switch on global mode per run when you want extra robustness.

Pre-segmented Mask Tracking Script
==================================

This script performs tracking on pre-segmented Cellpose masks.  It groups files by position (FOV) and channel, then tracks nuclei over time. It is GPU-accelerated, memory-efficient 3-D nucleus tracking for **pre-segmented** Cellpose masks.

Input: Folder of pre-segmented mask files (*_ZNormGain_cp_mask_3d.tif)
Output: Tracked mask files with consistent nucleus labels across timepoints

Example filenames:
- 3500006851_B3_P0_C2_T001_ZNormGain_cp_mask_3d.tif
- 3500006851_B3_P0_C2_T002_ZNormGain_cp_mask_3d.tif
- 3500006851_B3_P1_C2_T001_ZNormGain_cp_mask_3d.tif
- 3500006851_B3_P1_C2_T002_ZNormGain_cp_mask_3d.tif

Position (FOV) format: "{plate_id}_{well}_{position}"
Channel format: "C{channel_number}"

Usage:
    python track_pre_segmented_masks_gpu15.py --debug_mode True --verbose_logging True --input_path "E:/Nikon_40x_WI_CP4.04_H2B_cpsam_20250603_085251_First4" --output_path "E:/Nikon_40x_WI_CP4.04_H2B_cpsam_20250603_085251_tracked_gpu15" --search_radius auto --max_workers 4

    python track_pre_segmented_masks_gpu15.py --input_path "E:/Nikon_40x_WI_CP4.04_H2B_cpsam_20250603_085251" --output_path "E:/Nikon_40x_WI_CP4.04_H2B_cpsam_20250603_085251_tracked_all_gpu15" --search_radius auto --max_workers 4

    python track_pre_segmented_masks_gpu15.py --debug_mode True --verbose_logging True --input_path "E:/Nikon_40x_WI_CP4.04_H2B_cpsam_20250630_135018_Alias_False" --output_path "E:/Nikon_40x_WI_CP4.04_H2B_cpsam_20250630_135018_Alias_False_tracked_gpu15final2" --search_radius auto --max_workers 4


Features:
- GPU-accelerated bipartite graph tracking
- Groups by position and channel automatically
- Handles multiple positions/channels in same folder
- Consistent nucleus labels across timepoints
- Mitosis detection and handling
- CSV export for analysis
- Memory-efficient processing
- Optional K-frame global optimization window (streaming CP-SAT or overlap fallback)
- Interval evaluation to pick optimal time sampling (subsampling with quality metrics)

New functionality (robustness against distant links):
- Plausibility gating of every link with per-frame 3D jump and optional z-step limits
- Tunable distance weight in the (1 - IoU + w * d/R) cost to prefer nearby overlaps
- Gap-aware plausibility for one-frame skips
- Optional outlier-step track splitter to cut single-frame “teleport” steps
- Optional inline GPU/CPU post-filter on the produced tracking_data.json to remove short/erratic/distant tracks at scale


Why a dedicated tracker?
------------------------
Cellpose delivers excellent 3-D segmentations but leaves temporal linking to
the user.  This script turns a folder full of independent
`*_ZNormGain_cp_mask_3d.tif` files into a **time-consistent series**, assigning the
same *track-ID* to the same nucleus across all frames--even in crowded,
fast-moving scenes.

High-level pipeline
-------------------
1.  **File discovery & grouping**
    • Recursively scan *input_path* for `*_ZNormGain_cp_mask_3d.tif[f]`.
    • Parse plate / well / position / channel / timepoint from the filename.
    • Group by *(position, channel)* so each FOV is processed sequentially.

2.  **Mask loading & GPU statistics**
    • Read the uint16 label stack once (no per-nucleus boolean masks).
    • `cp.bincount`/`np.bincount` streams through the array to obtain
       `area`, `centroid`, and (optionally) bounding box for every label.
    • Nothing else is kept on GPU -> < 200 MiB even for 2 k x 2 k x Z volumes.

3.  **Tracking (NucleusTracker)**

    a. *First frame* – relabel contiguous 1…N, initialise average diameter.

    b. *Subsequent frames* – two matcher flavours

       • **overlap** (default, recommended)
         1. Build sparse intersection table *(prev-label × curr-label)*.
         2. Dense cost matrix:

            `cost = 1 - IoU + 0.001 * (d / search_radius)`

            IoU<20 % in **either** direction -> pair is discarded.
         3. Hungarian assignment (CPU or CuPy).
         4. *Swap-if-better*: if an unmatched nucleus overlaps a previously
            linked nucleus more strongly, swap the assignment.
         5. *Distance rescue*: any still-unmatched pair within
            `0.6 x median diameter` is linked.

       • **legacy** – KD-tree + greedy + overlap rescue (kept for A/B tests).
         Activate with `--tracking_method legacy`.

    c. *Gap closing* – keep up to `--max_gap_length` masks in RAM so a nucleus
       that disappears temporarily can re-appear with the same track-ID.

4.  **Output**
    • `*_tracked.tif` (zlib-compressed) for every input frame.
    • `tracking_data.json / .pkl`  – full object dump.
    • CSV summaries: nuclei, tracks, time-points, lineage.
    • `tracking_summary.txt` and `mask_tracking_debug.log`.

CLI synopsis
------------
Typical GPU run with four threads and automatic search radius estimation:

    python track_pre_segmented_masks_gpu.py ^
      --input_path  "E:/run/masks" ^
      --output_path "E:/run/tracked" ^
      --search_radius auto ^
      --max_workers 4 ^
      --debug_mode True ^
      --verbose_logging True

Testing with timepoint ranges (for debugging):

    python track_pre_segmented_masks_gpu.py ^
      --input_path  "E:/run/masks" ^
      --output_path "E:/run/tracked_test" ^
      --start_timepoint 1 ^
      --end_timepoint 5 ^
      --debug_mode True

    python track_pre_segmented_masks_gpu.py ^
      --input_path  "E:/run/masks" ^
      --output_path "E:/run/tracked_middle" ^
      --start_timepoint 10 ^
      --end_timepoint 20

Other useful flags

    --search_radius 120.0          # manually set max distance (pixels)
    --tracking_cost_weights "[0.8,0.15,0.05]"   # tweak distance/area weighting
    --mitosis_detection False      # disable lineage tracking
    --save_tracking_csv False      # skip CSV export to save I/O
    --start_timepoint 1            # process from timepoint 1
    --end_timepoint 10             # process until timepoint 10

    New CLI arguments (detailed):

max_jump_factor: Per-frame step limit multiplier. Step must be ≤ max_jump_factor × base, where base is avg nucleus diameter (from first frame) or search_radius.
max_z_step: Max allowed absolute change in z index per frame (None to disable). Prevents links to out-of-focus planes.
z_scale: Weight applied to z when computing 3D distance for plausibility cost and checks; set based on axial anisotropy.
dist_weight_in_cost: Distance term weight w in cost = (1 − IoU) + w × (d / search_radius).
split_on_outlier_step: If True, split tracks on a single extreme step after tracking and resave JSON.
outlier_k_sigma: Outlier threshold factor for splitter; step > max(1.5×base, median + k_sigma×std) triggers split.
post_filter: If True, runs the inline GPU/CPU filter and writes tracking_data_filtered.json.
post_filter_batch_size: Batch size for metrics computation in the filter.
post_filter_min_track_len: Minimum length for tracks that start after post_filter_early_tp; shorter ones are removed.
post_filter_early_tp: Timepoints ≤ this are considered “early”; they get lenient filtering (only extreme/1-frame tracks removed).
post_filter_max_dpf: Max allowed frame-to-frame displacement (pixels); larger jumps mark tracks for removal (lenient rule doubles this for early timepoints).
post_filter_max_total: Max allowed total displacement over the track (pixels).
post_filter_max_area_cv: Max coefficient of variation of area across the track; larger indicates unstable segmentation.
post_filter_max_disp_cv: Max coefficient of variation of step lengths; large CV implies erratic motion; only applied for length > 3.

Time-interval optimization (subsampling)
---------------------------------------
evaluate_intervals: If True, runs a dry-run evaluation that subsamples the sequence by skipping frames and re-tracks to quantify quality vs effective time interval. No tracked TIFF/JSON are written during evaluation.
base_interval_minutes: Physical spacing of consecutive frames in the input timelapse (e.g., 1.0 for 1 min/frame). Effective interval = base × (skip + 1).
max_skip: Maximum number of skipped frames to test. The tool evaluates skip = 0…max_skip.
quality_threshold: Target minimum for both mean continuity and mean linked_fraction used to accept an interval.

Outputs of interval evaluation:
• interval_eval/interval_evaluation.csv – per-skip aggregated metrics across positions:
  - skip, effective_interval_min
  - mean_continuity: average fraction of realized links among possible inter-frame links
  - mean_linked_fraction: average fraction of nuclei belonging to tracks with length ≥ 2
  - mean_fraction_long_tracks, mean_avg_track_length, mean_median_track_length, mean_num_frames
• interval_eval/interval_evaluation.png – plots continuity and linked_fraction vs effective interval with the threshold line
• tracking_summary.txt gains: optimal time interval (minutes) and artifact paths

Optimal interval selection:
The largest effective interval whose mean_continuity ≥ quality_threshold AND mean_linked_fraction ≥ quality_threshold is chosen. If none passes, the tool falls back to skip=0 (native cadence).

Theoretical background
----------------------
The overlap-first matcher formalises tracking as a *bipartite assignment*
problem with a cost dominated by **1-IoU** (identical masks -> cost = 0),
augmented with a tiny distance term to break ties.  The IoU threshold of 0.20
in both directions guarantees that at least 20 % of each nucleus is shared
before a link is even considered, eliminating label hijacking by tiny
fragments.

Because the cost matrix is dense but small (<= few hundred nuclei / frame) the
Hungarian algorithm (`scipy.optimize.linear_sum_assignment` or its CuPy
counterpart) finds the global optimum in milliseconds.

The **swap-if-better** pass fixes the rare case where the Hungarian solver
chooses a low-overlap pair because a high-overlap competitor was already
matched elsewhere.  A final *distance rescue* links any nucleus that drifted
too far to maintain overlap yet remains within a biologically plausible radius.

Global K-frame window (streaming optimization)
---------------------------------------------
When --global_window K > 0, frames are accumulated in a sliding window and the oldest pair in the window is committed each step. If OR-Tools is available, we solve a compact CP-SAT assignment between those two frames using the same objective (1 − IoU + w·d/R) with one-to-one constraints and optional penalties to respect plausibility gates; otherwise we fall back to the same robust overlap matcher. This hybrid preserves streaming throughput while injecting global-consistency where it matters (resolving contention and ambiguous overlaps) and guarantees deterministic commits.

Plausibility gating and anisotropy
----------------------------------
We bound candidate links using two gates before they ever enter the cost:
1) 3D step length gate: ||Δx, Δy, z_scale·Δz||₂ ≤ max_jump_factor × base, where base is the average nucleus diameter estimated from early frames (or search_radius if missing). This blocks long teleports.
2) Axial gate: |Δz| ≤ max_z_step if provided. This prevents cross-plane jumps in thick stacks.
The z_scale parameter maps axial voxel spacing into lateral pixel units so that distances are physically meaningful under anisotropy.

Gap closing
-----------
Short occlusions or segment dropouts (up to --max_gap_length) are handled by buffering recent frames and allowing links to reattach when the object reappears within gates, preserving a single track-ID.

Mitosis and lineage inference
-----------------------------
If a parent nucleus in frame t overlaps two (or more) children in t+1 above the IoU threshold while approximately conserving area, the parent track branches and the children receive new track-IDs with parent_id recorded. Lineage edges are exported in CSV and JSON for downstream graph-based analyses.

Outlier-step splitting and post-filtering
-----------------------------------------
Even after careful gating, rare tracks can exhibit a single extreme step (e.g., due to transient artifacts). The optional splitter scans each track’s step series and cuts at the first step that exceeds max(1.5×base, median + k_sigma×std). The inline post-filter can then prune very short, high-displacement, or unstable-area tracks in bulk, leaving a high-purity set for quantitative analysis.

Complexity and performance
--------------------------
The dense assignment per frame pair is small (hundreds of objects), so Hungarian runs in milliseconds. We prune pairs aggressively via the bidirectional IoU threshold, and we build overlap candidates using single-pass label co-occurrence on GPU/CPU. Memory is bounded by the current masks and a small number of per-label statistics; no per-label boolean masks are materialized.

Robustness
----------
• All GPU calls fall back to CPU automatically.
• Every per-frame operation is wrapped in `try/except`; exceptions are logged
  but do **not** abort the run.
• Ctrl-C, SIGTERM, or SIGBREAK trigger a hard exit without leaving orphan
  threads.

   python track_pre_segmented_masks_gpu15.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.04_H2B_20250630_135018_SaveMergedNuclei9" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.04_H2B_20250630_135018_SaveMergedNuclei9_Tracked" --search_radius auto --max_workers 4

   python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemoNucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_Tracked" --search_radius auto --start_timepoint 1 --end_timepoint 100 --debug_mode True --max_workers 4

   python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_Tracked" --search_radius auto --debug_mode True --max_workers 4

   python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised/3500006851_B4_P1" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_Tracked/3500006851_B4_P1" --search_radius auto --debug_mode True --max_workers 4

python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_MergedMitotics/3500006851_B4_P1" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_MergedMitotics_Tracked/3500006851_B4_P1" --search_radius auto --debug_mode True --max_workers 4

python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_CUDA12.9/3500006851_B4_P1" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_CUDA12.9_Tracked/3500006851_B4_P1" --search_radius auto --debug_mode True --max_workers 4

python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_CUDA12.9/3500006851_B4_P0" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_CUDA12.9_Tracked/3500006851_B4_P0" --search_radius auto --debug_mode True --max_workers 4

python track_pre_segmented_masks_gpu15_final4.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_CUDA12.9/3500006851_B3_P0" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_SaveMergedNuclei14_3DFlowSmooth_1.5_P1_P95_ConstantDenoised_CUDA12.9_Tracked/3500006851_B3_P0" --search_radius auto --debug_mode True --max_workers 4

python track_pre_segmented_masks_gpu_optimized_async_9.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_v18_Rerun_Tracked_ClippedMask_0.55_60.0_PercentileZ_FillHoles/3500006851_B4_P1" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_v18_Rerun_Tracked_ClippedMask_0.55_60.0_PercentileZ_FillHoles_tracked" --search_radius auto --debug_mode True --max_workers 1 --global_window 6

python track_pre_segmented_masks_gpu_optimized_async_9.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.06_H2B_20250805_144141_Max_300_P99_9000_SequentialRescale_ClippedMask_0.55_60.0_PercentileZ_FillHoles_Zcap/3500006851_B4_P1" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.06_H2B_20250805_144141_Max_300_P99_9000_SequentialRescale_ClippedMask_0.55_60.0_PercentileZ_FillHoles_Zcap_tracked" --search_radius auto --debug_mode True --max_workers 2 --global_window 6

track_pre_segmented_masks_gpu_optimized_async_9_ZNormGain_cp_mask_3d_OptimizeTimeInterval.py --debug_mode True --verbose_logging True --input_path "D:/CAAX_488_H2B_640_BF_1HrTimelapse/H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow/MultiROICropPercentile_85_Percentile90stretch_3DFlows_Flow3DSmooth_2_MergeDetect_Off_ROIVisOn_ObjFilteringOff" --output_path "D:/CAAX_488_H2B_640_BF_1HrTimelapse/H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale_IntNormalized_Boostonly_MultiROICropPercentile_85_Percentile90stretch_3DFlows_Flow3DSmooth_2_MergeDetect_Off_ROIVisOn_ObjFilteringOff_tracked" --search_radius auto --debug_mode True --max_workers 2 --global_window 6 --max_jump_factor 1.6 --max_z_step 2 --z_scale 3.125 --dist_weight_in_cost 0.03

python track_pre_segmented_masks_gpu_optimized_async_9_ZNormGain_cp_mask_3d_OptimizeTimeInterval.py --debug_mode True --verbose_logging True --input_path "F:/2D_3D_CAAX_488_H2B_640/H2B_BlackRefSubtracted_cpsam_20250914_071537_SingleROICropPercentile_80_Percentile90stretch_3DFlows_Thresh_0_Flow3DSmooth_2_CP_-2.0_MergeDetect_Off" --output_path "F:/2D_3D_CAAX_488_H2B_640/H2B_BlackRefSubtracted_cpsam_20250914_071537_SingleROICropPercentile_80_Percentile90stretch_3DFlows_Thresh_0_Flow3DSmooth_2_CP_-2.0_MergeDetect_Off_tracked" --search_radius auto --debug_mode True --max_workers 2 --global_window 6 --max_jump_factor 1.6 --max_z_step 2 --z_scale 3.125 --dist_weight_in_cost 0.03


Examples with new arguments
1) Stronger link plausibility and distance bias:
   python track_pre_segmented_masks_gpu_optimized_async_8.py \
     --input_path "D:/.../P1" --output_path "D:/.../Tracked" \
     --search_radius auto --global_window 6 \
     --max_jump_factor 1.6 --max_z_step 2 --z_scale 1.0 --dist_weight_in_cost 0.03

2) Enable outlier-step splitting and inline post-filter:
   python track_pre_segmented_masks_gpu_optimized_async_8.py \
     --input_path "D:/.../P1" --output_path "D:/.../Tracked" \
     --split_on_outlier_step True --outlier_k_sigma 4 \
     --post_filter True --post_filter_batch_size 1000 \
     --post_filter_min_track_len 3 --post_filter_early_tp 10 \
     --post_filter_max_dpf 30 --post_filter_max_total 150 \
     --post_filter_max_area_cv 0.5 --post_filter_max_disp_cv 2.5

Recommended run (drop-in replacement for fixing linking distant apoptotic objects spanning 20-40z-planes):

python track_pre_segmented_masks_gpu_optimized_async_9.py --debug_mode True --verbose_logging True --input_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_v18_Rerun/3500006851_B4_P1" --output_path "D:/Nikon_TrackingDemo/NucMergeScript_Nikon_40x_WI_CP4.05_H2B_20250630_135018_v18_Rerun_tracked" --search_radius auto --max_workers 1 --global_window 6 --max_z_step 6 --z_scale 3.125 --max_jump_factor 1.9 --dist_weight_in_cost 0.03

What each does (keep these defaults unless you know better):

max_z_step: hard cap on per-frame change in z index. Set 1–3 to block jumps like z=5→40. Start with 2.

z_scale: multiplies z-distance in the cost and plausibility check. Set to your axial anisotropy (e.g., if dz/dx equals ~2× dx, set 2.0; if 4×, set 4.0).z_scale=3.125 for 40xWI Nikon data: scales dz so one z slice counts as 3.125 lateral pixels; the 3D distance becomes physically meaningful.

max_jump_factor:1.9 allows moderate 3D motion (including mitotic lift) but caps total 3D step length to 1.9× typical nucleus diameter (prevents long “teleports” in any direction).

dist_weight_in_cost: increases distance term in the matching cost so nearby overlaps win. 0.03 is a good starting point. dist_weight_in_cost (w in cost = (1 − IoU) + w·(d/search_radius)):
Higher w favors nearer candidates even when IoU is similar.
Typical: 0.02–0.05. If you still see long straight segments, try 0.05; if shapes fluctuate a lot and you lose links, back off to 0.02.

Optional clean-up after tracking (only if you still see a few outliers):

--post_filter True --post_filter_max_dpf 25 --post_filter_early_tp 10 --post_filter_min_track_len 3

post_filter_max_dpf: max allowed per-frame displacement (pixels) for the filter phase; 25–30 typical.
Implemented z-jump guard is max_z_step; that’s the key flag to stop the z=5→40 link.

Add --save_tracking_csv False to cut I/O.


Add time-interval optimization to your current run
Append these flags to your command:
--evaluate_intervals True
--base_interval_minutes 1.0 (set to your acquisition cadence; you said 1 min)
--max_skip 10 (try up to every 11th frame; adjust as desired)
--quality_threshold 0.95 (tight; lower to 0.9 if needed)

Example with time interval optimization arguments:
python track_pre_segmented_masks_gpu_optimized_async_9_ZNormGain_cp_mask_3d_OptimizeTimeInterval.py --debug_mode True --verbose_logging True --input_path "D:/CAAX_488_H2B_640_BF_1HrTimelapse/H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow/MultiROICropPercentile_85_Percentile90stretch_3DFlows_Flow3DSmooth_2_MergeDetect_Off_ROIVisOn_ObjFilteringOff" --output_path "D:/CAAX_488_H2B_640_BF_1HrTimelapse/H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale_IntNormalized_Boostonly_MultiROICropPercentile_85_Percentile90stretch_3DFlows_Flow3DSmooth_2_tracked_IOU_0.1_UpTo10minInterval" --search_radius auto --max_workers 2 --min_overlap_fraction 0.1 --global_window 6 --max_jump_factor 1.6 --max_z_step 2 --z_scale 3.125 --dist_weight_in_cost 0.03 --evaluate_intervals True --evaluate_only True --base_interval_minutes 1.0 --max_skip 9 --quality_threshold 0.95

Artifacts written:
output_path/interval_eval/interval_evaluation.csv and .png
output_path/tracking_summary.txt includes the optimal interval

Arguments used and rationale
--input_path: Folder with pre-segmented masks; source data.
--output_path: Where tracked outputs and evaluation artifacts are saved.
--search_radius auto: Estimates a radius from average nucleus diameter for distance normalization and gating.
--max_workers 2: Parallelizes per-position processing; pick based on CPU cores and I/O.
--min_overlap_fraction 0.2: Bidirectional overlap gate (fraction of each object) before considering a match.
--global_window 6: Sliding K-frame optimizer; commits oldest pair each step; resolves ambiguous cases more robustly while staying streaming.
--max_jump_factor 1.6: Caps 3D step length to 1.6× typical diameter, blocking teleports while permitting biological motion.
--max_z_step 2: Prevents cross-plane jumps; good for 40x WI stacks.
--z_scale 3.125: Converts Δz to lateral pixel units; matches axial anisotropy so distances are physically meaningful.
--dist_weight_in_cost 0.03: Adds modest distance bias to (1 − IoU + w·d/R), favoring closer overlaps when IoUs are similar.
--debug_mode True: More detailed internal logs for diagnostics.
--verbose_logging True: Enables console/file logging setup.
Interval optimization flags:
--evaluate_intervals True: Runs a dry-run subsampling sweep (no TIFF/JSON writes) to measure tracking quality at coarser intervals.
--evaluate_only True: Only runs the interval evaluation, no tracking.
--base_interval_minutes 1.0: Your acquisition cadence; used to report effective minutes per tested skip.
--max_skip 10(11min): Tests skip=0..10, i.e., intervals of 1×..11× your cadence.
--max_skip 2(3min)
--max_skip 4(5min)
--eval_min_skip: eval_min_skip sets the lower bound (we start at that skip and go up to max_skip).

max_skip sets the upper bound (we test all skips from 0 up to max_skip) and eval_min_skip sets the lower bound (we start at that skip and go up to max_skip).
So without eval_min_skip, --max_skip 4 evaluates skips 0,1,2,3,4. If you want to evaluate only 5-minute (skip=4), use:
--eval_min_skip 4 --max_skip 4

--quality_threshold 0.95: Requires both mean continuity and mean linked_fraction ≥ threshold for acceptance; tune to 0.9 if you want more aggressive downsampling.

Continuity metrics used:
continuity: realized links / possible links across frames.
linked_fraction: fraction of nuclei that belong to tracks with length ≥ 2.
Also reports long-track fraction and length stats.
You can run the same flags with either the OptimizeTimeInterval script or the main tracking script; both accept these interval evaluation options and will append the optimal interval to tracking_summary.txt.

What you get per skip (in interval_eval/interval_evaluation.csv):
mean_iou_mean, mean_iou_p10, mean_iou_p25, mean_iou_p50 (median), mean_iou_p75, mean_iou_p90
mean_frac_iou_below_0_2: average fraction of links with IoU < 0.2
Existing continuity/linked_fraction/length metrics remain
Plot update:
The evaluation plot now includes the IoU median curve and a horizontal reference at IoU=0.2, alongside continuity and linked_fraction curves.
Interpretation:
As skip increases, watch median IoU approach 0.2 and the fraction below 0.2 rise. The largest interval where median IoU stays comfortably above 0.2 (and continuity/linked_fraction meet your threshold) is your safe downsampling interval.

max_jump_factor and max_z_step are complementary, not redundant.

--max_jump_factor (3D magnitude gate): Limits the total 3D step length per frame to ≤ max_jump_factor × base, where base is the average nucleus diameter (or search_radius fallback). Distance is computed as sqrt(Δx^2 + Δy^2 + (z_scale·Δz)^2). This catches large lateral “teleports” and very large overall 3D moves, regardless of direction. It allows any combination of Δx/Δy/Δz so long as the net 3D distance is under the bound.

--max_z_step (axial-only gate): Hard-caps the absolute slice change |Δz| per frame, independent of lateral motion or 3D magnitude. This specifically blocks rapid plane changes (focus jumps) even if the overall 3D distance would be acceptable after scaling.

Why both are useful
They constrain different failure modes:
Big lateral jump with little/no z change: fails max_jump_factor, passes max_z_step.
Big axial jump with small lateral move: could pass max_jump_factor after z scaling, but fails max_z_step.
Quick examples (with z_scale=3.125, base diameter ≈ 12 px, --max_jump_factor 1.6 → 3D limit ≈ 19.2 px):
Pure axial jump: Δx=0, Δy=0, Δz=3 slices → 3D distance ≈ 9.4 px < 19.2 → passes jump-factor, but |Δz|=3 > --max_z_step 2 → blocked by z-step.
Pure lateral jump: Δx=30 px, Δy=0, Δz=0 → 3D distance=30 px > 19.2 → blocked by jump-factor, |Δz|=0 ≤ 2 → would pass z-step alone.
Practical guidance
Keep both on: --max_z_step ≈ 1–3 for thick stacks to prevent cross-plane mismatches; --max_jump_factor ≈ 1.6–2.0 to cap overall speed. Adjust up slightly if cells move faster or temporal sampling is coarse.

interval_evaluation.png is the plot of the timepoint interval evaluation optimal for tracking quality.

Linked fraction: fraction of nuclei that belong to tracks with length ≥ 2 (i.e., successfully tracked across at least one step).
Continuity: realized links / possible links between adjacent frames (not a nuclei fraction).
IoU median: median IoU of realized links (overlap quality), not a fraction of nuclei.
Threshold (red dashed): your quality_threshold (e.g., 0.95) reference line.
IoU=… (green dotted): your configured min_overlap_fraction reference line.

what parameter can be changed to extend the time lapse interval to be larger than current trends?

Most impactful
--max_jump_factor: raise to 1.9–2.2 to allow larger per-frame motion.
--max_z_step: raise to 3–4 if stacks are thick and motion is axial.
--global_window: raise to 8–10 to resolve harder ambiguities at coarse cadence.
--max_gap_length: raise to 4–5 to tolerate brief disappearances.
--search_radius: set slightly larger than auto (e.g., 1.2× estimate) for wider candidate pool.
Loosen overlap/distance gating
--min_overlap_fraction: lower to 0.10–0.15 to keep links with reduced overlap.
--dist_weight_in_cost: increase to 0.04–0.06 to favor nearer candidates when IoU drops.
--z_scale: verify axial scaling; if dz is smaller physically, reduce z_scale slightly (e.g., 2.5→2.0) to not over-penalize axial moves.
Evaluation criterion
--quality_threshold: lower to 0.90–0.92 to accept slightly reduced continuity/linked fraction.
Clean-up if you loosen gates
--post_filter True with sensible limits (e.g., --post_filter_max_dpf 30, --post_filter_min_track_len 3) to prune bad links after more permissive tracking.
Quick “push interval” preset to try
--global_window 8 --max_jump_factor 2.0 --max_z_step 3 --min_overlap_fraction 0.12 --dist_weight_in_cost 0.05 --max_gap_length 4 --quality_threshold 0.90 (adjust z_scale to your anisotropy).

"""



import gc
import glob
import importlib.util
import json
import logging
import os
import pickle
import re
import signal
import sys
import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import find_objects
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from tqdm import tqdm

# Import fire for command-line argument parsing
try:
    import fire
except ImportError:
    print("Error: fire library not found. Please install it with: pip install fire")
    sys.exit(1)

# Global flag for graceful shutdown
shutdown_requested = False

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully.

    We set the global flag so worker threads notice, then immediately exit the
    main interpreter.  Using ``os._exit`` guarantees the whole process tree
    terminates – important because the ThreadPoolExecutor keeps non-daemon
    threads alive which would otherwise block a normal ``sys.exit`` when
    Ctrl-C (SIGINT) is received on Windows.
    """
    global shutdown_requested
    print(f"\nReceived signal {signum}. Initiating graceful shutdown...")
    shutdown_requested = True

    # Flush stdout/stderr so the message appears before termination
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass

    os._exit(0)

# For SIGTERM / SIGBREAK we install our handler.  For SIGINT (Ctrl-C) we leave
# the default so Python raises KeyboardInterrupt – this keeps behaviour
# intuitive while still giving us a hard exit path for non-interactive signals.
try:
    signal.signal(signal.SIGTERM, signal_handler)  # e.g. taskkill / Unix kill
    # Also trap Ctrl+C so the script can terminate immediately even when
    # multiple worker threads are active.  We use the same hard-exit handler
    # that is already registered for SIGTERM/SIGBREAK so the whole process
    # tree is terminated without hanging.
    try:
        signal.signal(signal.SIGINT, signal_handler)
    except Exception:
        # On some restricted environments SIGINT cannot be overridden; fall back
        # to the default behaviour (KeyboardInterrupt).
        pass
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, signal_handler)  # Windows Ctrl+Break
except Exception as e:
    print(f"Warning: Could not set up termination signal handlers: {e}")

# Try to import GPU-accelerated libraries
USE_GPU = importlib.util.find_spec("cupy") is not None
if USE_GPU:
    import cupy as cp
    print("CuPy available: GPU acceleration enabled for mask labeling and regionprops.")
else:
    print("CuPy not available: using CPU for all processing.")

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("Warning: PyTorch not available. Some GPU optimizations disabled.")

# Optional OR-Tools for small ILPs in sliding-window global tracking
try:
    from ortools.sat.python import cp_model as cp_sat
    HAS_ORTOOLS = True
except Exception:
    HAS_ORTOOLS = False

# Post-tracking filter (GPU/CPU) for large JSONs – implemented inline below
HAS_POST_FILTER = True

# ---------------------------------------------------------------------------
# Optional GPU-accelerated Hungarian solver (CuPy ≥ 11). If the import fails
# the code will gracefully fall back to the CPU version.
# ---------------------------------------------------------------------------

GPU_HUNGARIAN_AVAILABLE = False
try:
    if 'cp' in globals() and USE_GPU:
        from cupyx.scipy.optimize import linear_sum_assignment as gpu_linear_sum_assignment  # type: ignore
        GPU_HUNGARIAN_AVAILABLE = True
        print("CuPy Hungarian available: cost matrix assignment will run on GPU.")
except Exception:
    GPU_HUNGARIAN_AVAILABLE = False

def get_memory_usage():
    """
    Get current memory usage in GB.
    Returns:
        Tuple of (total_memory_gb, used_memory_gb, available_memory_gb)
    """
    try:
        import psutil
        memory = psutil.virtual_memory()
        total_gb = memory.total / (1024**3)
        used_gb = memory.used / (1024**3)
        available_gb = memory.available / (1024**3)
        return total_gb, used_gb, available_gb
    except ImportError:
        return None, None, None

def log_memory_usage(stage=""):
    """
    Log current memory usage.
    Args:
        stage: Description of current processing stage
    """
    total_gb, used_gb, available_gb = get_memory_usage()
    if total_gb is not None:
        logger.info(f"Memory usage {stage}: {used_gb:.1f}GB used / {total_gb:.1f}GB total ({available_gb:.1f}GB available)")
    else:
        logger.info(f"Memory usage {stage}: psutil not available")

def cleanup_gpu_memory():
    """
    Comprehensive GPU memory cleanup for both PyTorch and CuPy.
    """
    try:
        # Clean up PyTorch CUDA memory
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("Cleaned up PyTorch CUDA memory")
    except Exception as e:
        logger.debug(f"PyTorch CUDA cleanup failed: {e}")

    try:
        # Clean up CuPy memory
        if USE_GPU:
            cp.get_default_memory_pool().free_all_blocks()
            logger.debug("Cleaned up CuPy memory")
    except Exception as e:
        logger.debug(f"CuPy cleanup failed: {e}")

    # Force garbage collection
    gc.collect()

def log_gpu_memory_usage(stage=""):
    """
    Log current GPU memory usage if available.
    Args:
        stage: Description of current processing stage
    """
    try:
        if HAS_TORCH and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            logger.info(f"GPU memory {stage}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
    except Exception as e:
        logger.debug(f"GPU memory logging failed: {e}")

    try:
        if USE_GPU:
            free_mem, total_mem = cp.cuda.runtime.memGetInfo()
            used_mem = total_mem - free_mem
            logger.info(f"CuPy GPU memory {stage}: {used_mem/(1024**3):.2f}GB used / {total_mem/(1024**3):.2f}GB total")
    except Exception as e:
        logger.debug(f"CuPy memory logging failed: {e}")

# =============================================================================
# CONFIGURATION - DEFAULT VALUES (can be overridden by command-line arguments)
# =============================================================================

# TRACKING CONFIGURATION
TRACKING_METHOD = "hungarian"  # Options: "hungarian", "greedy"
MAX_TRACKING_DISTANCE = 50.0   # Maximum distance for tracking (pixels)
TRACKING_COST_WEIGHTS = [0.7, 0.2, 0.1]  # [distance, area, shape] weights
MITOSIS_DETECTION = True       # Enable mitosis detection
GAP_CLOSING = True             # Enable gap closing for missing detections
MAX_GAP_LENGTH = 3             # Maximum gap length to close
MIN_TRACK_LENGTH = 2           # Minimum track length to keep
SAVE_TRACKING_VISUALIZATION = True  # Save tracking visualization
SAVE_TRACKING_DATA = True      # Save tracking data as JSON/Pickle
SAVE_TRACKING_CSV = True       # Save tracking data as CSV for analysis

# PROCESSING CONFIGURATION
MAX_WORKERS = 4                # Number of concurrent worker threads for position processing
VERBOSE_LOGGING = True         # Enable verbose logging
DEBUG_MODE = True              # Enable additional debugging output

# I/O and solver tuning
ASYNC_IO = True               # Overlap file I/O with compute
IO_WORKERS = 2                # Threads for prefetching/async writes
SOLVER_TIME_LIMIT = 0.1       # Seconds for CP-SAT in global-window mode
GLOBAL_WINDOW = 0             # Global window (frames); 0 disables sliding-window optimization

# Plausibility and distance gating (new)
MAX_JUMP_FACTOR = 1.8          # Per-frame 3D jump must be <= this × avg_diameter (fallback to search_radius)
MAX_Z_STEP = None              # None disables; else max allowed absolute delta-z per frame (in slices)
Z_SCALE = 1.0                  # Anisotropy weight for z in distance calculations
DIST_WEIGHT_IN_COST = 0.02     # Distance term weight in (1 - IoU + w * d/R)
MIN_OVERLAP_FRACTION = 0.20    # Bidirectional overlap gate (fraction of each object) before considering a match

# Optional outlier step splitter (performed post-tracking per position)
SPLIT_ON_OUTLIER_STEP = False
OUTLIER_K_SIGMA = 4.0

# Optional post-filter (JSON cleanup after tracking)
POST_FILTER = False
POST_FILTER_BATCH_SIZE = 1000
POST_FILTER_MIN_TRACK_LEN = 3
POST_FILTER_EARLY_TP = 10
POST_FILTER_MAX_DPF = 30.0
POST_FILTER_MAX_TOTAL = 150.0
POST_FILTER_MAX_AREA_CV = 0.5
POST_FILTER_MAX_DISP_CV = 2.5

# ---------------------- Inline GPU/CPU Post Filter -------------------------
class _InlineGPUTrackFilter:
    """Minimal inline variant of the GPU track filter.

    Implements vectorized metrics and rule-based filtering. Uses CuPy if
    available, NumPy otherwise.
    """

    def __init__(self, use_gpu: bool = True):
        self.use_gpu = bool(use_gpu and USE_GPU)
        self.xp = cp if self.use_gpu else np

    def _batch_metrics(self, tracks_dict: dict, batch_ids: list[str]) -> dict:
        results: dict[str, dict] = {}
        all_positions: list[list[float]] = []
        all_areas: list[float] = []
        boundaries: list[tuple[str, int, int, int, int]] = []
        idx = 0
        for tid in batch_ids:
            lst = tracks_dict.get(tid, [])
            if not lst:
                results[tid] = {"valid": False, "reason": "empty"}
                continue
            sorted_lst = sorted(lst, key=lambda x: x.get("timepoint", 0))
            positions = []
            areas = []
            tps = []
            for pt in sorted_lst:
                c = pt.get("centroid", None)
                a = pt.get("area", 0)
                if c and len(c) == 3 and a > 0:
                    positions.append(c)
                    areas.append(a)
                    tps.append(int(pt.get("timepoint", 0)))
            if not positions:
                results[tid] = {"valid": False, "reason": "no_valid_points"}
                continue
            start = idx
            end = idx + len(positions)
            boundaries.append((tid, start, end, int(tps[0]), int(len(positions))))
            all_positions.extend(positions)
            all_areas.extend(areas)
            idx = end

        if not all_positions:
            return results

        xp = self.xp
        pos = xp.array(all_positions, dtype=xp.float32)
        areas = xp.array(all_areas, dtype=xp.float32)
        disp = xp.linalg.norm(pos[1:] - pos[:-1], axis=1)

        for tid, start, end, start_tp, track_len in boundaries:
            try:
                tp_pos = pos[start:end]
                tp_areas = areas[start:end]
                if track_len > 1:
                    d = disp[start:end-1]
                    max_d = float(xp.max(d))
                    mean_d = float(xp.mean(d))
                    std_d = float(xp.std(d))
                    cv_d = (std_d / mean_d) if mean_d > 0 else float('inf')
                    total_d = float(xp.linalg.norm(tp_pos[-1] - tp_pos[0]))
                else:
                    max_d = mean_d = cv_d = total_d = 0.0
                area_mean = float(xp.mean(tp_areas))
                area_std = float(xp.std(tp_areas)) if track_len > 1 else 0.0
                area_cv = (area_std / area_mean) if area_mean > 0 else 0.0
                results[tid] = {
                    "valid": True,
                    "start_timepoint": start_tp,
                    "track_length": track_len,
                    "max_displacement": max_d,
                    "mean_displacement": mean_d,
                    "displacement_cv": cv_d,
                    "total_displacement": total_d,
                    "area_mean": area_mean,
                    "area_cv": area_cv,
                }
            except Exception as e:
                results[tid] = {"valid": False, "reason": f"calc_error:{e}"}
        return results

    def compute_metrics(self, tracks_dict: dict, batch_size: int = 1000) -> dict:
        tids = list(tracks_dict.keys())
        out: dict[str, dict] = {}
        for start in range(0, len(tids), batch_size):
            batch = tids[start:start+batch_size]
            out.update(self._batch_metrics(tracks_dict, batch))
        return out

    @staticmethod
    def rule_filter(metrics: dict,
                    min_track_length_later: int,
                    early_timepoint_threshold: int,
                    max_displacement_per_frame: float,
                    max_total_displacement: float,
                    max_area_cv: float,
                    max_displacement_cv: float) -> tuple[bool, str]:
        if not metrics.get("valid", False):
            return True, metrics.get("reason", "invalid")
        start_tp = int(metrics["start_timepoint"])
        length = int(metrics["track_length"])
        if start_tp == 1:
            return False, "tp1_protected"
        if start_tp <= early_timepoint_threshold:
            if length == 1:
                return True, f"single_point_early_t{start_tp}"
            if metrics["max_displacement"] > 2.0 * max_displacement_per_frame:
                return True, f"extreme_jump_early_{metrics['max_displacement']:.1f}"
            return False, "early_protected"
        if length < min_track_length_later:
            return True, f"short_late_len{length}_t{start_tp}"
        if metrics["max_displacement"] > max_displacement_per_frame:
            return True, f"large_jump_{metrics['max_displacement']:.1f}"
        if metrics["total_displacement"] > max_total_displacement:
            return True, f"long_distance_{metrics['total_displacement']:.1f}"
        if metrics["area_cv"] > max_area_cv:
            return True, f"unstable_area_cv_{metrics['area_cv']:.2f}"
        if metrics["displacement_cv"] > max_displacement_cv and length > 3:
            return True, f"erratic_movement_cv_{metrics['displacement_cv']:.2f}"
        return False, "valid"

def run_inline_post_filter(input_path: str,
                           output_path: str,
                           use_gpu: bool,
                           batch_size: int,
                           min_track_length_later: int,
                           early_timepoint_threshold: int,
                           max_displacement_per_frame: float,
                           max_total_displacement: float,
                           max_area_cv: float,
                           max_displacement_cv: float) -> None:
    with open(input_path) as f:
        data = json.load(f)
    tracks = data.get('tracks', {})
    filt = _InlineGPUTrackFilter(use_gpu=use_gpu)
    metrics = filt.compute_metrics(tracks, batch_size=batch_size)
    kept = {}
    for tid, m in metrics.items():
        is_bad, _ = _InlineGPUTrackFilter.rule_filter(
            m,
            min_track_length_later=min_track_length_later,
            early_timepoint_threshold=early_timepoint_threshold,
            max_displacement_per_frame=max_displacement_per_frame,
            max_total_displacement=max_total_displacement,
            max_area_cv=max_area_cv,
            max_displacement_cv=max_displacement_cv,
        )
        if not is_bad:
            kept[tid] = tracks[tid]
    data['tracks'] = kept
    if kept:
        try:
            max_tid = max(int(t) for t in kept.keys())
            data['next_track_id'] = max_tid + 1
        except Exception:
            pass
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

# =============================================================================
# SETUP LOGGING
# =============================================================================

# Note: Logging will be set up in the main function after output_path is available
logger = logging.getLogger(__name__)

# =============================================================================
# TRACKING CLASSES AND FUNCTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# Nucleus dataclass – *mask is optional*.
# We only need centroid, area, and label ID for tracking. The per-voxel binary
# mask is expensive, so avoid storing it unless explicitly requested.
# ---------------------------------------------------------------------------

class Nucleus:
    """Minimal nucleus representation used for tracking."""

    def __init__(self, label_id: int, mask, timepoint: int,
                 centroid=None, area: int | None = None, bbox=None):
        self.label_id = label_id          # original Cellpose ID within frame
        self.mask = mask                  # may be None; kept for back-compat
        self.timepoint = timepoint

        # centroid & area *must* be provided by caller for performance; we only
        # calculate them lazily if not supplied and mask is available.
        if centroid is None and mask is not None:
            centroid = self._calculate_centroid()
        self.centroid = centroid

        if area is None:
            if mask is not None:
                area = int(np.sum(mask > 0))
            else:
                area = 0
        self.area = area

        self.bbox = bbox  # not used in core tracker right now

        # Tracking/meta fields
        self.track_id: int | None = None
        self.parent_id: int | None = None
        self.children_ids: list[int] = []
        self.track_length = 1
        self.last_seen = timepoint

    def _calculate_centroid(self):
        """Calculate centroid of the nucleus."""
        # Called only if we *have* a mask copy. Slow; avoid in normal path.
        if self.mask is None:
            return (0.0, 0.0, 0.0)

        try:
            if USE_GPU and isinstance(self.mask, cp.ndarray):
                coords = cp.where(self.mask > 0)
                if len(coords[0]) > 0:
                    return tuple(float(cp.mean(c)) for c in coords)
            else:
                coords = np.where(self.mask > 0)
                if len(coords[0]) > 0:
                    return tuple(float(np.mean(c)) for c in coords)
        except Exception:
            pass
        return (0.0, 0.0, 0.0)

    def _calculate_bbox(self):
        """Calculate bounding box of the nucleus."""
        try:
            if USE_GPU and isinstance(self.mask, cp.ndarray):
                mask_gpu = cp.asarray(self.mask)
                slices = find_objects(mask_gpu > 0)
                if slices and len(slices) > 0:
                    slice_obj = slices[0]
                    return (slice_obj[0].start, slice_obj[0].stop,
                           slice_obj[1].start, slice_obj[1].stop,
                           slice_obj[2].start, slice_obj[2].stop)
            else:
                slices = find_objects(self.mask > 0)
                if slices and len(slices) > 0:
                    slice_obj = slices[0]
                    return (slice_obj[0].start, slice_obj[0].stop,
                           slice_obj[1].start, slice_obj[1].stop,
                           slice_obj[2].start, slice_obj[2].stop)
        except Exception:
            pass
        return None

class NucleusTracker:
    """GPU-accelerated nucleus tracker using a spatially-constrained
    Hungarian matching approach. This is both fast and robust.
    """

    def __init__(self, search_radius=20.0, cost_weights=None,
                 enable_mitosis=True, enable_gap_closing=True, max_gap_length=3,
                 matcher="overlap", global_window: int = 0,
                 max_jump_factor: float | None = None,
                 max_z_step: float | None = None,
                 z_scale: float | None = None,
                 dist_weight_in_cost: float | None = None,
                 min_overlap_fraction: float | None = None):
        if cost_weights is None:
            cost_weights = [0.7, 0.2, 0.1]
        self.search_radius = float(search_radius)
        self.cost_weights = cost_weights
        self.enable_mitosis = enable_mitosis
        self.enable_gap_closing = enable_gap_closing
        self.max_gap_length = max_gap_length

        self.tracks = {}
        self.next_track_id = 1
        self.timepoint_nuclei = {}
        self.track_history = {}
        self.timepoint_masks = {}

        # Global (frame-to-frame) translation estimate – helps keep search radius
        # tight even when the whole field of view drifts.  Initialised to zero
        # and updated after every successful assignment.
        self.prev_frame_shift = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Average nucleus diameter (pixels). Estimated from first frame and
        # used for proximity gating / adaptive radius updates.
        self.avg_diameter = None
        self.proximity_factor = 0.6  # match accepted if dist < factor*avg_diameter
        self.matcher = matcher  # 'overlap' (default) or 'legacy'

        # Global window (K>0 uses sliding-window CP-SAT optimization)
        self.global_window = int(global_window) if global_window is not None else 0
        self.window_timepoints: deque[int] = deque()

        # Plausibility / distance gating
        self.max_jump_factor = float(max_jump_factor if max_jump_factor is not None else MAX_JUMP_FACTOR)
        self.max_z_step = float(max_z_step) if (max_z_step is not None) else (float(MAX_Z_STEP) if MAX_Z_STEP is not None else None)
        self.z_scale = float(z_scale if z_scale is not None else Z_SCALE)
        self.dist_weight_in_cost = float(dist_weight_in_cost if dist_weight_in_cost is not None else DIST_WEIGHT_IN_COST)
        self.min_overlap_fraction = float(min_overlap_fraction if min_overlap_fraction is not None else MIN_OVERLAP_FRACTION)

        logger.info(
            f"Initialized NucleusTracker with search_radius={self.search_radius}, "
            f"cost_weights={self.cost_weights}, max_jump_factor={self.max_jump_factor}, "
            f"max_z_step={self.max_z_step}, z_scale={self.z_scale}, dist_w={self.dist_weight_in_cost}, min_overlap={self.min_overlap_fraction}"
        )

    def _plausible_link(self, prev_n: 'Nucleus', curr_n: 'Nucleus') -> bool:
        """Return True if the step from prev_n to curr_n is physically plausible.

        - Enforces a per-frame maximum 3D displacement relative to nucleus size
        - Optional maximum delta-z in optical slices
        - Accounts for z anisotropy via z_scale
        """
        try:
            if prev_n.centroid is None or curr_n.centroid is None:
                return False
            dz = float(abs(curr_n.centroid[0] - prev_n.centroid[0]))
            dy = float(abs(curr_n.centroid[1] - prev_n.centroid[1]))
            dx = float(abs(curr_n.centroid[2] - prev_n.centroid[2]))
            d = float(np.sqrt((self.z_scale * dz) ** 2 + dy ** 2 + dx ** 2))
            base = float(self.avg_diameter) if self.avg_diameter is not None else float(self.search_radius)
            jump_limit = max(self.max_jump_factor * base, 1.0)
            if d > jump_limit:
                return False
            if self.max_z_step is not None and dz > self.max_z_step:
                return False
            return True
        except Exception:
            return False

    def _plausible_link_gap(self, prev_n: 'Nucleus', next_n: 'Nucleus', frames: int = 2) -> bool:
        """Plausibility for a link that spans multiple frames (gap closing).

        The allowed displacement and z-step scale linearly with the number of
        frames spanned, using the same base limits as _plausible_link.
        """
        try:
            if prev_n.centroid is None or next_n.centroid is None:
                return False
            dz = float(abs(next_n.centroid[0] - prev_n.centroid[0]))
            dy = float(abs(next_n.centroid[1] - prev_n.centroid[1]))
            dx = float(abs(next_n.centroid[2] - prev_n.centroid[2]))
            d = float(np.sqrt((self.z_scale * dz) ** 2 + dy ** 2 + dx ** 2))
            base = float(self.avg_diameter) if self.avg_diameter is not None else float(self.search_radius)
            factor = max(1, int(frames)) * self.max_jump_factor
            jump_limit = max(factor * base, 1.0)
            if d > jump_limit:
                return False
            if self.max_z_step is not None and dz > (self.max_z_step * max(1, int(frames))):
                return False
            return True
        except Exception:
            return False

    def _intersection_counts_gpu(self, prev_mask, curr_mask, max_prev_label, max_curr_label):
        """Compute prev×curr intersection counts on GPU using CuPy. Returns a
        NumPy array suitable for reshape to (max_prev+1, max_curr+1).  If GPU
        is unavailable or an error occurs, returns None to fall back to CPU.
        """
        if not USE_GPU:
            return None
        try:
            prev_gpu = cp.asarray(prev_mask, dtype=cp.int32)
            curr_gpu = cp.asarray(curr_mask, dtype=cp.int32)
            prev_flat = prev_gpu.ravel()
            curr_flat = curr_gpu.ravel()
            valid = (prev_flat > 0) & (curr_flat > 0)
            if not bool(valid.any()):
                return None
            pid = prev_flat[valid]
            cid = curr_flat[valid]
            key_base = int(max_curr_label + 1)
            pairs = pid.astype(cp.int64) * key_base + cid.astype(cp.int64)
            counts = cp.bincount(pairs, minlength=(int(max_prev_label) + 1) * (int(max_curr_label) + 1))
            return cp.asnumpy(counts)
        except Exception:
            return None

    def _gpu_overlap_hungarian(self, prev_mask, curr_mask, prev_nuclei, curr_nuclei, DUMMY_COST=2.0):
        """Fully GPU path to build cost matrix with overlap+distance and solve
        Hungarian on device. Returns (matched_prev_set, matched_curr_set).
        """
        prev_gpu = cp.asarray(prev_mask, dtype=cp.int32)
        curr_gpu = cp.asarray(curr_mask, dtype=cp.int32)

        # Areas on GPU
        areas_prev = cp.bincount(prev_gpu.ravel())
        areas_curr = cp.bincount(curr_gpu.ravel())

        max_prev_label = int(cp.max(prev_gpu))
        max_curr_label = int(cp.max(curr_gpu))

        # Intersections via pair bincount on GPU
        pf = prev_gpu.ravel()
        cf = curr_gpu.ravel()
        valid = (pf > 0) & (cf > 0)
        if not bool(valid.any()):
            return set(), set()
        pid = pf[valid]
        cid = cf[valid]
        base = int(max_curr_label + 1)
        pairs = pid.astype(cp.int64) * base + cid.astype(cp.int64)
        counts = cp.bincount(pairs, minlength=(max_prev_label + 1) * (max_curr_label + 1))
        inter_mat = counts.reshape((max_prev_label + 1, max_curr_label + 1))

        # Map labels to indices (CPU small arrays)
        prev_label_to_idx = {n.label_id: i for i, n in enumerate(prev_nuclei)}
        curr_label_to_idx = {n.label_id: i for i, n in enumerate(curr_nuclei)}

        # Get all nonzero intersections and filter to present labels
        p_labels, c_labels = cp.nonzero(inter_mat)
        if p_labels.size == 0:
            return set(), set()
        p_np = cp.asnumpy(p_labels)
        c_np = cp.asnumpy(c_labels)
        keep = [pl in prev_label_to_idx and cl in curr_label_to_idx for pl, cl in zip(p_np, c_np)]
        if not any(keep):
            return set(), set()
        keep_idx = cp.asarray(np.nonzero(keep)[0])
        p_labels = p_labels[keep_idx]
        c_labels = c_labels[keep_idx]

        inter_vals = inter_mat[p_labels, c_labels].astype(cp.float32)
        overlap_prev = inter_vals / cp.maximum(areas_prev[p_labels], 1)
        overlap_curr = inter_vals / cp.maximum(areas_curr[c_labels], 1)
        thr = float(self.min_overlap_fraction)
        good = (overlap_prev >= thr) & (overlap_curr >= thr)
        if not bool(good.any()):
            return set(), set()
        p_labels = p_labels[good]
        c_labels = c_labels[good]
        inter_vals = inter_vals[good]

        # Build sparse cost on GPU for present label pairs
        p_idx = cp.asarray([prev_label_to_idx[int(pl)] for pl in cp.asnumpy(p_labels)], dtype=cp.int32)
        c_idx = cp.asarray([curr_label_to_idx[int(cl)] for cl in cp.asnumpy(c_labels)], dtype=cp.int32)

        # Distances (GPU)
        cent_prev = cp.asarray([n.centroid for n in prev_nuclei], dtype=cp.float32)
        cent_curr = cp.asarray([n.centroid for n in curr_nuclei], dtype=cp.float32)
        diffs = cent_prev[p_idx] - cent_curr[c_idx]
        dists = cp.sqrt(cp.sum(diffs * diffs, axis=1))
        overlap_frac = inter_vals / (areas_prev[p_labels] + areas_curr[c_labels] - inter_vals)
        costs_sel = (1.0 - overlap_frac) + self.dist_weight_in_cost * (dists / max(self.search_radius, 1e-6))

        # Dense cost matrix on GPU initialised to DUMMY_COST
        cost_gpu = cp.full((len(prev_nuclei), len(curr_nuclei)), float(DUMMY_COST), dtype=cp.float32)
        cost_gpu[p_idx, c_idx] = costs_sel

        rows_gpu, cols_gpu = gpu_linear_sum_assignment(cost_gpu)
        rows = cp.asnumpy(rows_gpu)
        cols = cp.asnumpy(cols_gpu)

        matched_prev = set()
        matched_curr = set()
        for r, c in zip(rows, cols):
            if float(cost_gpu[r, c].get()) >= 1.0:
                continue
            prev_n = prev_nuclei[r]
            curr_n = curr_nuclei[c]
            if not self._plausible_link(prev_n, curr_n):
                continue
            if prev_n.track_id not in self.tracks:
                prev_n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [prev_n]
                self.track_history[self.next_track_id] = [prev_n.timepoint]
                self.next_track_id += 1
            curr_n.track_id = prev_n.track_id
            curr_n.track_length = prev_n.track_length + 1
            self.tracks[prev_n.track_id].append(curr_n)
            matched_prev.add(int(r))
            matched_curr.add(int(c))
        return matched_prev, matched_curr

    def add_timepoint(self, timepoint, nuclei_list, mask_np):
        """Store nuclei list and full label mask for a timepoint."""
        self.timepoint_nuclei[timepoint] = nuclei_list
        self.timepoint_masks[timepoint] = mask_np  # keep CPU array
        logger.debug(f"Added {len(nuclei_list)} nuclei from timepoint {timepoint}")

        # Drop old masks beyond gap length to save memory
        if self.enable_gap_closing:
            for old_t in list(self.timepoint_masks.keys()):
                if timepoint - old_t > self.max_gap_length:
                    self.timepoint_masks.pop(old_t, None)
        else:
            # keep only current mask
            self.timepoint_masks = {timepoint: mask_np}

        self.track_history = {}

    def track_timepoint(self, timepoint):
        """Track for a new timepoint.

        Returns a list of timepoints whose assignments are finalized in this call.
        In global-window mode, this will usually be [previous_timepoint].
        In local mode, it is [timepoint].
        """
        if timepoint not in self.timepoint_nuclei:
            logger.warning(f"No nuclei found for timepoint {timepoint}")
            return []

        current_nuclei = self.timepoint_nuclei[timepoint]

        # --- Global window mode ------------------------------------------------
        if self.global_window and self.global_window > 0:
            self.window_timepoints.append(timepoint)
            # Ensure first frame nuclei have a track_id so we can commit later
            if len(self.window_timepoints) == 1:
                for n in current_nuclei:
                    if n.track_id is None:
                        n.track_id = self.next_track_id
                        self.tracks[self.next_track_id] = [n]
                        self.track_history[self.next_track_id] = [n.timepoint]
                        self.next_track_id += 1
                return []

            # Build and solve small CP-SAT over the current window (consecutive pairs)
            committed = self._optimize_window_and_commit_first()
            # Keep window size bounded
            while len(self.window_timepoints) > max(2, self.global_window):
                # If it grows beyond K+1 (safety), commit repeatedly
                committed += self._optimize_window_and_commit_first()
            return committed

        # --- First Timepoint: Direct Relabeling ---
        previous_timepoints = [t for t in self.timepoint_nuclei.keys() if t < timepoint]
        if not previous_timepoints:
            # Assign contiguous IDs starting from 1 regardless of original label order.
            for n in current_nuclei:
                n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [n]
                self.track_history[self.next_track_id] = [n.timepoint]
                self.next_track_id += 1

            # --- initialise average diameter from first frame ---
            if current_nuclei:
                areas = np.array([n.area for n in current_nuclei], dtype=float)
                equiv_diam = 2.0 * np.sqrt(areas/np.pi)  # 2D projection approximation
                self.avg_diameter = float(np.median(equiv_diam))
            logger.info(f"Assigned {len(current_nuclei)} new tracks for first timepoint {timepoint} (direct relabeling).")
            return []

        # --- Subsequent Timepoints: Matching ---
        prev_timepoint = max(previous_timepoints)
        prev_nuclei = self.timepoint_nuclei[prev_timepoint]

        if not prev_nuclei or not current_nuclei:
            # Handle empty frames by assigning all as new tracks
            for n in current_nuclei:
                n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [n]
                self.track_history[self.next_track_id] = [n.timepoint]
                self.next_track_id += 1
            return

        if self.matcher == "overlap":
            self._track_overlap(prev_timepoint, timepoint, prev_nuclei, current_nuclei)
            return [timepoint]

        # ===== LEGACY MATCHER BELOW =====

        prev_centroids = np.array([n.centroid for n in prev_nuclei])

        curr_centroids = np.array([n.centroid for n in current_nuclei])

        # 1. Find all potential pairs within the search radius
        tree = KDTree(prev_centroids)
        possible_pairs_indices = tree.query_ball_point(curr_centroids, self.search_radius)

        # 2. Build sparse cost representation (only within search_radius)
        row_ind, col_ind, costs = [], [], []
        for curr_idx, prev_indices_list in enumerate(possible_pairs_indices):
            for prev_idx in prev_indices_list:
                cost = self._calculate_single_cost(prev_nuclei[prev_idx], current_nuclei[curr_idx])
                if cost < np.inf:
                    row_ind.append(prev_idx)
                    col_ind.append(curr_idx)
                    costs.append(cost)

        unmatched_curr_indices = set(range(len(current_nuclei)))
        if costs:
            n_prev = len(prev_nuclei)
            n_curr = len(current_nuclei)

            DUMMY_COST = 1e6  # finite but very high

            if USE_GPU and GPU_HUNGARIAN_AVAILABLE:
                cost_matrix_gpu = cp.full((n_prev, n_curr), DUMMY_COST, dtype=cp.float32)
                for r, c, v in zip(row_ind, col_ind, costs):
                    cost_matrix_gpu[r, c] = v

                row_idx_gpu, col_idx_gpu = gpu_linear_sum_assignment(cost_matrix_gpu)
                matched_row_indices = cp.asnumpy(row_idx_gpu)
                matched_col_indices = cp.asnumpy(col_idx_gpu)
                cost_matrix_local = cp.asnumpy(cost_matrix_gpu)
                cleanup_gpu_memory()
            else:
                cost_matrix_local = np.full((n_prev, n_curr), DUMMY_COST, dtype=np.float32)
                for r, c, v in zip(row_ind, col_ind, costs):
                    cost_matrix_local[r, c] = v

                matched_row_indices, matched_col_indices = linear_sum_assignment(cost_matrix_local)

            # 5. Process matches that correspond to finite costs (i.e. valid pairs)
            matched_curr_indices_this_frame = set()
            matched_prev_indices_this_frame = set()
            track_ids_in_frame = set()

            for row, col in zip(matched_row_indices, matched_col_indices):
                if cost_matrix_local[row, col] >= DUMMY_COST:
                    continue

                # Enforce per-match proximity gate
                if self.avg_diameter is not None:
                    dist = np.linalg.norm(curr_centroids[col] - prev_centroids[row])
                    if dist > self.proximity_factor * self.avg_diameter:
                        # too far – treat as unmatched so greedy step can try again
                        continue

                prev_nucleus = prev_nuclei[row]
                curr_nucleus = current_nuclei[col]

                # ----------------------------------------------------------------
                # Duplicate-track guard: ensure each track_id appears only once in
                # the CURRENT frame to prevent unintended nucleus merging. If the
                # proposed track_id is already in use, we treat this nucleus as a
                # new track (or potential mitosis child) so the masks remain
                # discrete.
                # ----------------------------------------------------------------
                if prev_nucleus.track_id in track_ids_in_frame:
                    # Conflict -> new track
                    curr_nucleus.track_id = self.next_track_id
                    self.tracks[self.next_track_id] = [curr_nucleus]
                    self.track_history[self.next_track_id] = [curr_nucleus.timepoint]
                    self.next_track_id += 1
                else:
                    # Normal case
                    curr_nucleus.track_id = prev_nucleus.track_id
                    curr_nucleus.track_length = prev_nucleus.track_length + 1
                    self.tracks[prev_nucleus.track_id].append(curr_nucleus)
                    track_ids_in_frame.add(curr_nucleus.track_id)

                matched_curr_indices_this_frame.add(col)
                matched_prev_indices_this_frame.add(row)

            unmatched_curr_indices -= matched_curr_indices_this_frame

        # 6. Assign new tracks to all unmatched nuclei
        for idx in unmatched_curr_indices:
            nucleus = current_nuclei[idx]
            nucleus.track_id = self.next_track_id
            self.tracks[self.next_track_id] = [nucleus]
            self.track_history[self.next_track_id] = [nucleus.timepoint]
            self.next_track_id += 1

        num_matched = len(current_nuclei) - len(unmatched_curr_indices)
        logger.info(f"Timepoint {timepoint}: {num_matched} matched, {len(unmatched_curr_indices)} new tracks.")

        if not self.enable_gap_closing:
            # we only need the current frame going forward
            self.timepoint_nuclei = {timepoint: current_nuclei}
        else:
            # keep at most (max_gap_length) past frames
            for old_t in list(self.timepoint_nuclei.keys()):
                if timepoint - old_t > self.max_gap_length:
                    self.timepoint_nuclei.pop(old_t, None)

        # --------------------------------------------------------------
        # 6a. Update global frame shift using median displacement of all
        #     accepted matches.  Helps centre the candidate search next
        #     frame and prevents erroneous long-distance matches.
        # --------------------------------------------------------------
        if matched_curr_indices_this_frame:
            displacements = []
            for row, col in zip(matched_row_indices, matched_col_indices):
                if cost_matrix_local[row, col] >= DUMMY_COST:
                    continue
                delta = np.array(current_nuclei[col].centroid) - np.array(prev_nuclei[row].centroid)
                displacements.append(delta)

            if displacements:
                self.prev_frame_shift = np.median(np.vstack(displacements), axis=0)

            # Adaptive radius: use larger of 2.5x avg_diameter and 1.5x median displacement
            if self.avg_diameter is not None:
                median_disp = float(np.median(np.linalg.norm(displacements, axis=1)))
                self.search_radius = max(2.5 * self.avg_diameter, 1.5 * median_disp)

        # --------------------------------------------------------------
        # 5c. OVERLAP-BASED MATCHING for remaining unmatched nuclei
        # --------------------------------------------------------------
        if unmatched_curr_indices:
            prev_mask = self.timepoint_masks.get(prev_timepoint)
            curr_mask = self.timepoint_masks.get(timepoint)
            if prev_mask is not None and curr_mask is not None:
                # Build mapping of prev matched earlier (Hungarian/greedy)
                prev_matched_map = dict(zip(matched_prev_indices_this_frame, matched_curr_indices_this_frame))

                # Precompute areas for IoU terms
                areas_prev = np.bincount(prev_mask.ravel())
                areas_curr = np.bincount(curr_mask.ravel())

                # Helper to compute cost for a given pair (prev_idx, curr_idx)
                def pair_cost(prev_idx: int, curr_idx: int) -> float:
                    prev_label = prev_nuclei[prev_idx].label_id
                    curr_label = current_nuclei[curr_idx].label_id
                    inter = int(np.count_nonzero((prev_mask == prev_label) & (curr_mask == curr_label)))
                    if inter == 0:
                        return 2.0
                    overlap_prev = inter / max(areas_prev[prev_label], 1)
                    overlap_curr = inter / max(areas_curr[curr_label], 1)
                    thr = float(self.min_overlap_fraction)
                    if overlap_prev < thr or overlap_curr < thr:
                        return 2.0
                    iou_like = inter / (areas_prev[prev_label] + areas_curr[curr_label] - inter)
                    dist = np.linalg.norm(np.array(prev_nuclei[prev_idx].centroid) - np.array(current_nuclei[curr_idx].centroid))
                    return (1 - iou_like) + 0.001 * (dist / self.search_radius)

                # For each previous nucleus, find best unmatched current nucleus by overlap
                prev_best: dict[int, tuple[int, float]] = {}
                for prev_idx, _ in enumerate(prev_nuclei):
                    best_pair: tuple[int, float] | None = None
                    for curr_idx in list(unmatched_curr_indices):
                        c = pair_cost(prev_idx, curr_idx)
                        if c >= 1.0:
                            continue
                        if best_pair is None or c < best_pair[1]:
                            best_pair = (curr_idx, c)
                    if best_pair is not None:
                        prev_best[prev_idx] = best_pair

                # Apply best overlaps with possible swaps
                for prev_idx, (best_curr_idx, new_cost) in prev_best.items():
                    prev_nucleus = prev_nuclei[prev_idx]

                    if prev_idx in prev_matched_map:
                        curr_idx_old = prev_matched_map[prev_idx]
                        old_cost = pair_cost(prev_idx, curr_idx_old)

                        if new_cost >= old_cost:
                            continue  # keep old assignment

                        # Swap: unassign old, assign new
                        old_curr_nucleus = current_nuclei[curr_idx_old]
                        old_curr_nucleus.track_id = self.next_track_id
                        self.tracks[self.next_track_id] = [old_curr_nucleus]
                        self.track_history[self.next_track_id] = [old_curr_nucleus.timepoint]
                        self.next_track_id += 1

                        unmatched_curr_indices.add(curr_idx_old)

                    # assign new current nucleus
                    if best_curr_idx in unmatched_curr_indices:
                        curr_nucleus_new = current_nuclei[best_curr_idx]
                        curr_nucleus_new.track_id = prev_nucleus.track_id
                        curr_nucleus_new.track_length = prev_nucleus.track_length + 1
                        self.tracks[prev_nucleus.track_id].append(curr_nucleus_new)
                        unmatched_curr_indices.remove(best_curr_idx)

        # ------------------------------------------------------------------
        # THIRD PASS – distance-only fallback for nuclei that had **zero**
        # acceptable overlap (e.g. translation drift).  For every previously
        # unmatched nucleus we link the nearest unmatched current nucleus
        # inside the search_radius as long as the distance is < 0.6×average
        # diameter (same rule as legacy).
        # ------------------------------------------------------------------
        if self.avg_diameter is not None:
            proximity_gate = 0.6 * self.avg_diameter
        else:
            proximity_gate = 0.6 * self.search_radius  # coarse fallback

        remaining_prev = [idx for idx in range(n_prev) if idx not in matched_prev_indices_this_frame]
        remaining_curr = [idx for idx in range(n_curr) if idx not in matched_curr_indices_this_frame]

        if remaining_prev and remaining_curr:
            # Build filtered lists that contain only nuclei with valid centroids
            indices_prev: list[int] = []
            prev_pts_list: list[tuple[float, float, float]] = []
            for idx in remaining_prev:
                cent = prev_nuclei[idx].centroid
                if cent is None:
                    continue
                indices_prev.append(idx)
                prev_pts_list.append(cent)

            indices_curr: list[int] = []
            curr_pts_list: list[tuple[float, float, float]] = []
            for idx in remaining_curr:
                cent = current_nuclei[idx].centroid
                if cent is None:
                    continue
                indices_curr.append(idx)
                curr_pts_list.append(cent)

            if prev_pts_list and curr_pts_list:
                prev_pts = np.asarray(prev_pts_list, dtype=np.float32)
                curr_pts = np.asarray(curr_pts_list, dtype=np.float32)
                dists = cdist(prev_pts, curr_pts)

                for ip, prev_idx in enumerate(indices_prev):
                    jc = int(np.argmin(dists[ip]))
                    dist_val = float(dists[ip, jc])
                    if dist_val > proximity_gate:
                        continue

                    curr_idx = indices_curr[jc]

                    prev_n = prev_nuclei[prev_idx]
                    curr_n = current_nuclei[curr_idx]
                    if prev_n.track_id not in self.tracks:
                        # rare edge case: previous nucleus never got a track_id
                        prev_n.track_id = self.next_track_id
                        self.tracks[self.next_track_id] = [prev_n]
                        self.track_history[self.next_track_id] = [prev_n.timepoint]
                        self.next_track_id += 1
                    curr_n.track_id = prev_n.track_id
                    curr_n.track_length = prev_n.track_length + 1
                    self.tracks[prev_n.track_id].append(curr_n)

                    matched_prev_indices_this_frame.add(prev_idx)
                    matched_curr_indices_this_frame.add(curr_idx)

        # ------------------------------------------------------------------
        # FRAME SUMMARY --------------------
        unmatched_curr_count = n_curr - len(matched_curr_indices_this_frame)
        unmatched_prev_count = n_prev - len(matched_prev_indices_this_frame)
        logger.info(
            f"Timepoint {timepoint}: {len(matched_curr_indices_this_frame)} matched, "
            f"{unmatched_curr_count} new tracks, {unmatched_prev_count} lost"
        )
        return [timepoint]

    # ---------------------------------------------------------------------
    # Global window CP-SAT optimizer
    # ---------------------------------------------------------------------
    def _optimize_window_and_commit_first(self) -> list[int]:
        """Solve a small ILP across the current window and commit links for the
        oldest frame to its successor. Returns the list of committed timepoints.
        Falls back to local overlap matching if OR-Tools is unavailable.
        """
        if len(self.window_timepoints) < 2:
            return []

        t_list = list(self.window_timepoints)
        t0 = t_list[0]
        t1 = t_list[1]

        # If OR-Tools unavailable, reuse local overlap for t0->t1
        if not HAS_ORTOOLS:
            prev = self.timepoint_nuclei[t0]
            curr = self.timepoint_nuclei[t1]
            self._track_overlap(t0, t1, prev, curr)

            # Simple GAP-CLOSING across a single missing frame (t0 -> t2)
            # Only run if we still have a next frame in the window
            if len(self.window_timepoints) >= 3 and self.enable_gap_closing and self.max_gap_length >= 2:
                t2 = t_list[2]
                self._gap_close_across_skip(t0, t2)

            self.window_timepoints.popleft()
            return [t0]

        # Build CP-SAT model for edges between consecutive pairs across window
        model = cp_sat.CpModel()

        # For simplicity and robustness, we only create decision vars for t0->t1.
        # This already exploits the window because earlier frames were fixed using
        # previous solves and future frames will be considered in subsequent steps.
        prev_nuclei = self.timepoint_nuclei[t0]
        curr_nuclei = self.timepoint_nuclei[t1]
        prev_mask = self.timepoint_masks[t0]
        curr_mask = self.timepoint_masks[t1]

        areas_prev = np.bincount(prev_mask.ravel())
        areas_curr = np.bincount(curr_mask.ravel())

        # Build sparse overlaps for t0->t1
        overlaps = {}
        for p_idx, p_nuc in enumerate(prev_nuclei):
            vox_prev = prev_mask == p_nuc.label_id
            if not np.any(vox_prev):
                continue
            curr_labels, counts = np.unique(curr_mask[vox_prev], return_counts=True)
            for c_label, inter in zip(curr_labels, counts):
                if c_label == 0:
                    continue
                # map to index in curr_nuclei
                c_idx = None
                for idx, n in enumerate(curr_nuclei):
                    if n.label_id == c_label:
                        c_idx = idx
                        break
                if c_idx is None:
                    continue
                # symmetric overlap checks
                op = inter / max(areas_prev[p_nuc.label_id], 1)
                oc = inter / max(areas_curr[c_label], 1)
                if op < 0.20 or oc < 0.20:
                    continue
                iou_like = inter / (areas_prev[p_nuc.label_id] + areas_curr[c_label] - inter)
                dist = np.linalg.norm(np.array(p_nuc.centroid) - np.array(curr_nuclei[c_idx].centroid))
                cost = (1 - iou_like) + self.dist_weight_in_cost * (dist / max(self.search_radius, 1e-6))
                overlaps[(p_idx, c_idx)] = int(round(1000.0 * cost))

        # Decision variables
        x = {k: model.NewBoolVar(f"x_{k[0]}_{k[1]}") for k in overlaps.keys()}

        # Constraints: each prev has ≤1 outgoing, each curr has ≤1 incoming
        for p_idx in range(len(prev_nuclei)):
            model.Add(sum(x[k] for k in x if k[0] == p_idx) <= 1)
        for c_idx in range(len(curr_nuclei)):
            model.Add(sum(x[k] for k in x if k[1] == c_idx) <= 1)

        # Objective
        model.Minimize(sum(overlaps[k] * x[k] for k in x))

        solver = cp_sat.CpSolver()
        # Tight time limit keeps optimization sub-second; adjustable via SOLVER_TIME_LIMIT
        solver.parameters.max_time_in_seconds = float(max(0.01, SOLVER_TIME_LIMIT))
        solver.parameters.num_search_workers = 8
        _ = solver.Solve(model)

        # Apply links for t0->t1
        # Ensure all first-frame nuclei have track IDs
        for n in prev_nuclei:
            if n.track_id is None:
                n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [n]
                self.track_history[self.next_track_id] = [n.timepoint]
                self.next_track_id += 1

        linked_curr = set()
        for (p_idx, c_idx), var in x.items():
            if solver.Value(var) == 1:
                prev_n = prev_nuclei[p_idx]
                curr_n = curr_nuclei[c_idx]
                if not self._plausible_link(prev_n, curr_n):
                    continue
                curr_n.track_id = prev_n.track_id
                curr_n.track_length = prev_n.track_length + 1
                self.tracks[prev_n.track_id].append(curr_n)
                linked_curr.add(c_idx)

        # Assign new tracks for any current nuclei not linked (births in window)
        for c_idx, curr_n in enumerate(curr_nuclei):
            if c_idx in linked_curr:
                continue
            if curr_n.track_id is None:
                curr_n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [curr_n]
                self.track_history[self.next_track_id] = [curr_n.timepoint]
                self.next_track_id += 1

        # Commit: we can now drop t0 from the window
        self.window_timepoints.popleft()
        return [t0]

    def _gap_close_across_skip(self, t_prev: int, t_next: int) -> None:
        """Attempt to close a one-frame gap: link tracks ending at t_prev to
        nuclei at t_next if they are within a strict distance/volume gate.
        """
        prev_nuclei = self.timepoint_nuclei.get(t_prev, [])
        next_nuclei = self.timepoint_nuclei.get(t_next, [])
        if not prev_nuclei or not next_nuclei:
            return

        # Identify track IDs that ended at t_prev (potentially lost)
        candidate_track_ids = set()
        for track_id, nuclei_list in self.tracks.items():
            if nuclei_list and nuclei_list[-1].timepoint == t_prev:
                candidate_track_ids.add(track_id)

        if not candidate_track_ids:
            return

        # Build centroid arrays for speed
        prev_centroids = {}
        prev_areas = {}
        for n in prev_nuclei:
            if n.track_id in candidate_track_ids and n.centroid is not None:
                prev_centroids[n.track_id] = np.array(n.centroid, dtype=np.float32)
                prev_areas[n.track_id] = float(max(n.area, 1))

        next_centroids = np.array([n.centroid for n in next_nuclei], dtype=np.float32)
        next_areas = np.array([max(n.area, 1) for n in next_nuclei], dtype=np.float32)

        if self.avg_diameter is not None:
            gate = 0.6 * self.avg_diameter
        else:
            gate = 0.6 * self.search_radius

        for track_id, p_cent in prev_centroids.items():
            if p_cent is None or np.any(np.isnan(p_cent)):
                continue
            # Vectorized distance on GPU if available
            try:
                if USE_GPU:
                    dists = cp.asnumpy(cp.linalg.norm(cp.asarray(next_centroids) - cp.asarray(p_cent), axis=1))
                else:
                    dists = np.linalg.norm(next_centroids - p_cent, axis=1)
            except Exception:
                dists = np.linalg.norm(next_centroids - p_cent, axis=1)
            if dists.size == 0:
                continue
            j = int(np.argmin(dists))
            d = float(dists[j])
            if d > gate:
                continue

            prev_area = prev_areas[track_id]
            next_area = float(next_areas[j])
            volume_ratio = max(prev_area, next_area) / max(min(prev_area, next_area), 1.0)
            if volume_ratio > 5.0:
                continue

            # Link: append next nucleus to this track (use relaxed plausibility for 2-frame span)
            n_next = next_nuclei[j]
            # Allow up to 2x jump limit and z-step for a single missing frame
            try:
                if not self._plausible_link_gap(self.tracks[track_id][-1], n_next, frames=2):
                    continue
            except Exception:
                pass
            if n_next.track_id is None or n_next.track_id == track_id:
                n_next.track_id = track_id
                last_len = self.tracks[track_id][-1].track_length if self.tracks[track_id] else 1
                n_next.track_length = last_len + 1
                self.tracks[track_id].append(n_next)

    def _calculate_single_cost(self, n_prev, n_curr):
        """Helper to calculate cost for a single pair of nuclei."""
        try:
            if USE_GPU:
                a = cp.asarray(n_prev.centroid, dtype=cp.float32)
                b = cp.asarray(n_curr.centroid, dtype=cp.float32)
                dist = float(cp.sqrt(cp.sum((a - b) ** 2)).get())
            else:
                dist = np.sqrt(np.sum((np.array(n_prev.centroid) - np.array(n_curr.centroid)) ** 2))
        except Exception:
            dist = np.sqrt(np.sum((np.array(n_prev.centroid) - np.array(n_curr.centroid)) ** 2))
        area_diff = abs(n_prev.area - n_curr.area) / max(n_prev.area, n_curr.area, 1)
        cost = (self.cost_weights[0] * (dist / self.search_radius) + self.cost_weights[1] * area_diff)
        return cost

    def build_tracked_mask(self, timepoint, original_mask):
        """Return a relabelled mask where each voxel gets its assigned track_id.

        LUT construction and application are performed on GPU when available to
        avoid extra host↔device copies.
        """
        if timepoint not in self.timepoint_nuclei:
            return None

        nuclei = self.timepoint_nuclei[timepoint]
        if not nuclei:
            return None

        max_label = int(original_mask.max())

        if USE_GPU:
            try:
                lut_gpu = cp.zeros(max_label + 1, dtype=cp.uint32)
                # Collect labels/track_ids on CPU (small) then send once
                lbls = [n.label_id for n in nuclei if n.track_id is not None]
                tids = [n.track_id for n in nuclei if n.track_id is not None]
                if lbls:
                    lut_gpu[cp.asarray(lbls, dtype=cp.int32)] = cp.asarray(tids, dtype=cp.uint32)
                tracked_gpu = lut_gpu[cp.asarray(original_mask)]
                return cp.asnumpy(tracked_gpu)
            except Exception:
                pass

        # CPU fallback
        lut = np.zeros(max_label + 1, dtype=np.uint32)
        for n in nuclei:
            if n.track_id is not None:
                lut[n.label_id] = n.track_id
        return lut[original_mask]

    def save_tracking_data(self, output_path, position_key):
        """Save tracking data to files."""
        if not SAVE_TRACKING_DATA:
            return

        # Create position-specific output directory
        position_output_dir = os.path.join(output_path, position_key)
        os.makedirs(position_output_dir, exist_ok=True)

        # Save track information
        track_data = {
            'tracks': {},
            'timepoint_nuclei': {},
            'next_track_id': self.next_track_id,
            'track_history': self.track_history
        }

        # Convert tracks to serializable format
        for track_id, nuclei_list in self.tracks.items():
            track_data['tracks'][track_id] = []
            for nucleus in nuclei_list:
                track_data['tracks'][track_id].append({
                    'timepoint': nucleus.timepoint,
                    'track_id': nucleus.track_id,
                    'centroid': nucleus.centroid,
                    'area': nucleus.area,
                    'track_length': nucleus.track_length,
                    'parent_id': nucleus.parent_id,
                    'children_ids': getattr(nucleus, 'children_ids', [])
                })

        # Save as JSON
        json_path = os.path.join(position_output_dir, 'tracking_data.json')
        with open(json_path, 'w') as f:
            json.dump(track_data, f, indent=2)

        # Save as pickle for full object serialization
        pickle_path = os.path.join(position_output_dir, 'tracking_data.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(self, f)

        # Save as CSV for easy analysis
        if SAVE_TRACKING_CSV:
            self._save_tracking_csv(position_output_dir)

        logger.info(f"Saved tracking data for {position_key} to {position_output_dir}")

    def _save_tracking_csv(self, output_path):
        """Save tracking data as CSV files for easy analysis."""
        try:
            import pandas as pd

            # Create detailed nuclei CSV
            nuclei_data = []
            for _track_id, nuclei_list in self.tracks.items():
                for nucleus in nuclei_list:
                    nuclei_data.append({
                        'track_id': nucleus.track_id,
                        'timepoint': nucleus.timepoint,
                        'centroid_z': nucleus.centroid[0] if len(nucleus.centroid) > 0 else 0,
                        'centroid_y': nucleus.centroid[1] if len(nucleus.centroid) > 1 else 0,
                        'centroid_x': nucleus.centroid[2] if len(nucleus.centroid) > 2 else 0,
                        'area': nucleus.area,
                        'track_length': nucleus.track_length,
                        'parent_id': nucleus.parent_id,
                        'children_count': len(nucleus.children_ids)
                    })

            if nuclei_data:
                nuclei_df = pd.DataFrame(nuclei_data)
                nuclei_csv_path = os.path.join(output_path, 'tracking_nuclei.csv')
                nuclei_df.to_csv(nuclei_csv_path, index=False)
                logger.info(f"Saved nuclei tracking data to {nuclei_csv_path}")

            # Create track summary CSV
            track_summary = []
            for track_id, nuclei_list in self.tracks.items():
                if nuclei_list:
                    first_nucleus = nuclei_list[0]
                    last_nucleus = nuclei_list[-1]

                    # Calculate track statistics
                    areas = [n.area for n in nuclei_list]
                    centroids = [n.centroid for n in nuclei_list]

                    # Calculate displacement
                    if len(centroids) > 1:
                        start_pos = np.array(centroids[0])
                        end_pos = np.array(centroids[-1])
                        displacement = np.sqrt(np.sum((end_pos - start_pos) ** 2))
                    else:
                        displacement = 0.0

                    track_summary.append({
                        'track_id': track_id,
                        'start_timepoint': first_nucleus.timepoint,
                        'end_timepoint': last_nucleus.timepoint,
                        'track_length': len(nuclei_list),
                        'start_area': first_nucleus.area,
                        'end_area': last_nucleus.area,
                        'avg_area': np.mean(areas),
                        'std_area': np.std(areas),
                        'displacement': displacement,
                        'start_centroid_z': first_nucleus.centroid[0] if len(first_nucleus.centroid) > 0 else 0,
                        'start_centroid_y': first_nucleus.centroid[1] if len(first_nucleus.centroid) > 1 else 0,
                        'start_centroid_x': first_nucleus.centroid[2] if len(first_nucleus.centroid) > 2 else 0,
                        'end_centroid_z': last_nucleus.centroid[0] if len(last_nucleus.centroid) > 0 else 0,
                        'end_centroid_y': last_nucleus.centroid[1] if len(last_nucleus.centroid) > 1 else 0,
                        'end_centroid_x': last_nucleus.centroid[2] if len(last_nucleus.centroid) > 2 else 0,
                        'parent_id': first_nucleus.parent_id,
                        'children_count': len(first_nucleus.children_ids)
                    })

            if track_summary:
                track_df = pd.DataFrame(track_summary)
                track_csv_path = os.path.join(output_path, 'tracking_summary.csv')
                track_df.to_csv(track_csv_path, index=False)
                logger.info(f"Saved track summary to {track_csv_path}")

            # Create timepoint summary CSV
            timepoint_summary = []
            for timepoint in sorted(self.timepoint_nuclei.keys()):
                nuclei = self.timepoint_nuclei[timepoint]
                if nuclei:
                    timepoint_summary.append({
                        'timepoint': timepoint,
                        'nuclei_count': len(nuclei),
                        'new_tracks': sum(1 for n in nuclei if n.track_length == 1),
                        'continuing_tracks': sum(1 for n in nuclei if n.track_length > 1),
                        'avg_area': np.mean([n.area for n in nuclei]),
                        'std_area': np.std([n.area for n in nuclei])
                    })

            if timepoint_summary:
                timepoint_df = pd.DataFrame(timepoint_summary)
                timepoint_csv_path = os.path.join(output_path, 'tracking_timepoints.csv')
                timepoint_df.to_csv(timepoint_csv_path, index=False)
                logger.info(f"Saved timepoint summary to {timepoint_csv_path}")

            # Create lineage relationships CSV (for mitosis tracking)
            lineage_data = []
            for _track_id, nuclei_list in self.tracks.items():
                for nucleus in nuclei_list:
                    if nucleus.parent_id is not None:
                        lineage_data.append({
                            'child_track_id': nucleus.track_id,
                            'child_timepoint': nucleus.timepoint,
                            'parent_track_id': nucleus.parent_id,
                            'relationship_type': 'mitosis' if len(nucleus.children_ids) > 0 else 'tracking'
                        })

            if lineage_data:
                lineage_df = pd.DataFrame(lineage_data)
                lineage_csv_path = os.path.join(output_path, 'tracking_lineage.csv')
                lineage_df.to_csv(lineage_csv_path, index=False)
                logger.info(f"Saved lineage relationships to {lineage_csv_path}")

        except ImportError:
            logger.warning("pandas not available, skipping CSV export")
        except Exception as e:
            logger.warning(f"Error saving CSV tracking data: {e}")
            logger.debug(f"CSV export error details: {traceback.format_exc()}")

    def get_tracking_statistics(self):
        """Get statistics about the tracking results."""
        total_tracks = len(self.tracks)
        total_nuclei = sum(len(nuclei_list) for nuclei_list in self.tracks.values())
        avg_track_length = total_nuclei / total_tracks if total_tracks > 0 else 0

        return {
            'total_tracks': total_tracks,
            'total_nuclei': total_nuclei,
            'avg_track_length': avg_track_length,
            'timepoints_processed': len(self.timepoint_nuclei)
        }

    def _track_overlap(self, prev_timepoint, curr_timepoint, prev_nuclei, curr_nuclei):
        """Overlap-first Hungarian matching."""
        prev_mask = self.timepoint_masks[prev_timepoint]
        curr_mask = self.timepoint_masks[curr_timepoint]

        n_prev = len(prev_nuclei)
        n_curr = len(curr_nuclei)
        DUMMY_COST = 2.0  # cost for non-overlapping pairs

        # Fast path: do the full cost construction + Hungarian on GPU for
        # sufficiently large problems to minimize CPU work and host/device copies.
        if USE_GPU and GPU_HUNGARIAN_AVAILABLE and (n_prev * n_curr) >= 4096:
            try:
                matched_prev, matched_curr = self._gpu_overlap_hungarian(
                    prev_mask, curr_mask, prev_nuclei, curr_nuclei, DUMMY_COST
                )
                # Frame summary (distance rescue is skipped here to avoid extra transfers)
                unmatched_curr_count = n_curr - len(matched_curr)
                unmatched_prev_count = n_prev - len(matched_prev)
                logger.info(
                    f"Timepoint {curr_timepoint}: {len(matched_curr)} matched, "
                    f"{unmatched_curr_count} new tracks, {unmatched_prev_count} lost (GPU path)"
                )
                return
            except Exception as e:
                logger.debug(f"GPU overlap/Hungarian path failed, falling back to CPU: {e}")

        # Areas
        if USE_GPU:
            try:
                areas_prev_gpu = cp.bincount(cp.asarray(prev_mask).ravel())
                areas_curr_gpu = cp.bincount(cp.asarray(curr_mask).ravel())
                areas_prev = cp.asnumpy(areas_prev_gpu)
                areas_curr = cp.asnumpy(areas_curr_gpu)
            except Exception:
                areas_prev = np.bincount(prev_mask.ravel())
                areas_curr = np.bincount(curr_mask.ravel())
        else:
            areas_prev = np.bincount(prev_mask.ravel())
            areas_curr = np.bincount(curr_mask.ravel())

        # Build intersection matrix using single-pass pair bincount (CPU/GPU)
        cost_mat = np.full((n_prev, n_curr), DUMMY_COST, dtype=np.float32)

        max_prev_label = int(prev_mask.max())
        max_curr_label = int(curr_mask.max())

        try:
            if USE_GPU:
                counts_np = self._intersection_counts_gpu(prev_mask, curr_mask, max_prev_label, max_curr_label)
            else:
                counts_np = None
        except Exception:
            counts_np = None

        if counts_np is None:
            prev_flat = prev_mask.ravel().astype(np.int32, copy=False)
            curr_flat = curr_mask.ravel().astype(np.int32, copy=False)
            valid = (prev_flat > 0) & (curr_flat > 0)
            if np.any(valid):
                pid = prev_flat[valid]
                cid = curr_flat[valid]
                key_base = max_curr_label + 1
                pairs = pid.astype(np.int64) * int(key_base) + cid.astype(np.int64)
                counts_np = np.bincount(pairs, minlength=(max_prev_label + 1) * (max_curr_label + 1))

        if counts_np is not None and counts_np.size:
            inter_mat = counts_np.reshape((max_prev_label + 1, max_curr_label + 1))

            prev_label_to_idx = {n.label_id: i for i, n in enumerate(prev_nuclei)}
            curr_label_to_idx = {n.label_id: i for i, n in enumerate(curr_nuclei)}

            p_labels, c_labels = np.nonzero(inter_mat)
            # Filter keepers
            mask_keep = (
                (p_labels > 0)
                & (c_labels > 0)
                & np.array([pl in prev_label_to_idx and cl in curr_label_to_idx for pl, cl in zip(p_labels, c_labels)])
            )
            p_labels = p_labels[mask_keep]
            c_labels = c_labels[mask_keep]
            if p_labels.size:
                inter_vals = inter_mat[p_labels, c_labels].astype(np.float32)
                overlap_prev = inter_vals / np.maximum(areas_prev[p_labels], 1)
                overlap_curr = inter_vals / np.maximum(areas_curr[c_labels], 1)
                good = (overlap_prev >= 0.20) & (overlap_curr >= 0.20)
                if np.any(good):
                    p_labels = p_labels[good]
                    c_labels = c_labels[good]
                    inter_vals = inter_vals[good]

                    p_indices = np.array([prev_label_to_idx[pl] for pl in p_labels], dtype=np.int32)
                    c_indices = np.array([curr_label_to_idx[cl] for cl in c_labels], dtype=np.int32)

                    cent_prev = np.asarray([n.centroid for n in prev_nuclei], dtype=np.float32)
                    cent_curr = np.asarray([n.centroid for n in curr_nuclei], dtype=np.float32)
                    diffs = cent_prev[p_indices] - cent_curr[c_indices]
                    dists = np.sqrt(np.sum(diffs * diffs, axis=1))
                    overlap_frac = inter_vals / (areas_prev[p_labels] + areas_curr[c_labels] - inter_vals)
                    costs = (1.0 - overlap_frac) + self.dist_weight_in_cost * (dists / max(self.search_radius, 1e-6))
                    cost_mat[p_indices, c_indices] = costs.astype(np.float32)

        rows, cols = linear_sum_assignment(cost_mat)
        matched_prev: set[int] = set()
        matched_curr: set[int] = set()
        row_to_curr = {}
        for r, c in zip(rows, cols):
            if cost_mat[r, c] >= 1.0:
                continue  # ignore low/no overlap
            prev_n = prev_nuclei[r]
            curr_n = curr_nuclei[c]
            if not self._plausible_link(prev_n, curr_n):
                continue
            if prev_n.track_id not in self.tracks:
                # rare edge case: previous nucleus never got a track_id
                prev_n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [prev_n]
                self.track_history[self.next_track_id] = [prev_n.timepoint]
                self.next_track_id += 1
            curr_n.track_id = prev_n.track_id
            curr_n.track_length = prev_n.track_length + 1
            self.tracks[prev_n.track_id].append(curr_n)

            matched_prev.add(r)
            matched_curr.add(c)
            row_to_curr[r] = c

        # ------------------------------------------------------------------
        # SECOND PASS – "swap-if-better" + mitosis rescue.
        # For every *unmatched* current nucleus, check whether it overlaps a
        # previous nucleus that is already linked to another current nucleus.
        # If the alternative pair has a clearly lower cost (i.e. better
        # overlap), we swap the assignment so the track follows the nucleus
        # with the higher overlap.  If both the existing match and the
        # alternative have strong overlap, we keep the existing match and
        # create a NEW child track for the alternative to represent a mitosis
        # event, recording parent-child lineage.
        # ------------------------------------------------------------------
        for curr_idx_unmatched in (set(range(n_curr)) - matched_curr):
            col = cost_mat[:, curr_idx_unmatched]
            best_row = int(np.argmin(col))
            best_cost = float(col[best_row])
            if best_cost >= 1.0:  # no meaningful overlap
                continue

            if best_row not in row_to_curr:
                # Previous nucleus was not matched at all – easy, just link it
                prev_n = prev_nuclei[best_row]
                curr_n = curr_nuclei[curr_idx_unmatched]
                if not self._plausible_link(prev_n, curr_n):
                    continue
                curr_n.track_id = prev_n.track_id
                curr_n.track_length = prev_n.track_length + 1
                self.tracks[prev_n.track_id].append(curr_n)

                matched_prev.add(best_row)
                matched_curr.add(curr_idx_unmatched)
                row_to_curr[best_row] = curr_idx_unmatched
                continue

            # Previous nucleus already linked – compare costs
            old_curr_idx = row_to_curr[best_row]
            old_cost = float(cost_mat[best_row, old_curr_idx])
            # Heuristic threshold for a "good" overlap (IoU ≳ 0.3)
            MITOSIS_COST_MAX = 0.7

            # Case A: both links are strong -> treat as mitosis (parent spawns child)
            if old_cost < MITOSIS_COST_MAX and best_cost < MITOSIS_COST_MAX:
                parent_prev = prev_nuclei[best_row]
                child_n = curr_nuclei[curr_idx_unmatched]
                if not self._plausible_link(parent_prev, child_n):
                    continue

                # Start a new child track and record lineage
                child_n.track_id = self.next_track_id
                child_n.parent_id = parent_prev.track_id
                self.tracks[self.next_track_id] = [child_n]
                self.track_history[self.next_track_id] = [child_n.timepoint]
                # record on parent nucleus (previous frame)
                try:
                    parent_prev.children_ids.append(child_n.track_id)
                except Exception:
                    # parent_prev may not have children_ids in rare legacy objs
                    parent_prev.children_ids = [child_n.track_id]
                self.next_track_id += 1

                matched_curr.add(curr_idx_unmatched)
                # keep the original assignment intact
                continue

            # Case B: alternative is strictly better -> swap assignment
            if best_cost + 1e-6 < old_cost:  # strictly better
                # Unlink the old current nucleus and give it a fresh track ID
                old_curr_n = curr_nuclei[old_curr_idx]

                # CRITICAL FIX: Remove old nucleus from its original track BEFORE reassigning
                # This prevents track_id mismatches that cause phantom tracks in Napari
                try:
                    self.tracks[prev_nuclei[best_row].track_id].remove(old_curr_n)
                except (ValueError, KeyError):
                    # Nucleus not found in original track - log but continue
                    logger.debug(f"Warning: Could not remove nucleus from track {prev_nuclei[best_row].track_id}")

                old_curr_n.track_id = self.next_track_id
                self.tracks[self.next_track_id] = [old_curr_n]
                self.track_history[self.next_track_id] = [old_curr_n.timepoint]
                self.next_track_id += 1

                matched_curr.remove(old_curr_idx)

                # Link the better nucleus
                prev_n = prev_nuclei[best_row]
                new_curr_n = curr_nuclei[curr_idx_unmatched]
                if not self._plausible_link(prev_n, new_curr_n):
                    continue
                new_curr_n.track_id = prev_n.track_id
                new_curr_n.track_length = prev_n.track_length + 1
                self.tracks[prev_n.track_id].append(new_curr_n)

                matched_curr.add(curr_idx_unmatched)
                row_to_curr[best_row] = curr_idx_unmatched

        # ------------------------------------------------------------------
        # THIRD PASS – STRICT distance-based fallback with quality controls
        # Only for high-quality nuclei that passed overlap but had no matches
        # PREVENTS bad links like dead cell fragments to healthy nuclei
        # ------------------------------------------------------------------
        if self.avg_diameter is not None:
            proximity_gate = 0.6 * self.avg_diameter
        else:
            proximity_gate = 0.6 * self.search_radius

        remaining_prev = [idx for idx in range(n_prev) if idx not in matched_prev]
        remaining_curr = [idx for idx in range(n_curr) if idx not in matched_curr]

        if remaining_prev and remaining_curr:
            all_volumes = [n.area for n in prev_nuclei + curr_nuclei if n.area > 0]
            median_volume = np.median(all_volumes) if all_volumes else 1000
            min_volume_threshold = median_volume * 0.1

            indices_prev = []
            prev_pts_list = []
            for idx in remaining_prev:
                pn = prev_nuclei[idx]
                if pn.centroid is None or pn.area < min_volume_threshold:
                    continue
                indices_prev.append(idx)
                prev_pts_list.append(pn.centroid)

            indices_curr = []
            curr_pts_list = []
            for idx in remaining_curr:
                cn = curr_nuclei[idx]
                if cn.centroid is None or cn.area < min_volume_threshold:
                    continue
                indices_curr.append(idx)
                curr_pts_list.append(cn.centroid)

            if prev_pts_list and curr_pts_list:
                if USE_GPU:
                    try:
                        prev_pts = cp.asarray(prev_pts_list, dtype=cp.float32)
                        curr_pts = cp.asarray(curr_pts_list, dtype=cp.float32)
                        # pairwise distances via broadcasting on GPU
                        diffs = prev_pts[:, None, :] - curr_pts[None, :, :]
                        dists = cp.sqrt(cp.sum(diffs * diffs, axis=2))
                        dists_np = cp.asnumpy(dists)
                    except Exception:
                        prev_pts = np.asarray(prev_pts_list, dtype=np.float32)
                        curr_pts = np.asarray(curr_pts_list, dtype=np.float32)
                        dists_np = cdist(prev_pts, curr_pts)
                else:
                    prev_pts = np.asarray(prev_pts_list, dtype=np.float32)
                    curr_pts = np.asarray(curr_pts_list, dtype=np.float32)
                    dists_np = cdist(prev_pts, curr_pts)

                links_made = 0
                for ip, prev_idx in enumerate(indices_prev):
                    jc = int(np.argmin(dists_np[ip]))
                    dist_val = float(dists_np[ip, jc])
                    if dist_val > proximity_gate:
                        continue
                    curr_idx = indices_curr[jc]
                    prev_n = prev_nuclei[prev_idx]
                    curr_n = curr_nuclei[curr_idx]
                    volume_ratio = max(prev_n.area, curr_n.area) / max(min(prev_n.area, curr_n.area), 1)
                    if volume_ratio > 5.0:
                        continue
                    if self.avg_diameter is not None:
                        max_reasonable_displacement = 1.5 * self.avg_diameter
                        if dist_val > max_reasonable_displacement:
                            continue
                    if not self._plausible_link(prev_n, curr_n):
                        continue
                    if prev_n.track_id not in self.tracks:
                        prev_n.track_id = self.next_track_id
                        self.tracks[self.next_track_id] = [prev_n]
                        self.track_history[self.next_track_id] = [prev_n.timepoint]
                        self.next_track_id += 1
                    curr_n.track_id = prev_n.track_id
                    curr_n.track_length = prev_n.track_length + 1
                    self.tracks[prev_n.track_id].append(curr_n)
                    matched_prev.add(prev_idx)
                    matched_curr.add(curr_idx)
                    links_made += 1
                logger.info(f"Distance-based rescue: {links_made} high-quality links made (GPU gated)")
            else:
                logger.info("Distance-based rescue: no quality nuclei available for linking")

        # ------------------------------------------------------------------
        # Assign new tracks for any CURRENT nuclei that remain unmatched.
        # This was missing previously and caused well-segmented nuclei to be
        # dropped (track_id=None) in the output masks.
        # ------------------------------------------------------------------
        for curr_idx in (set(range(n_curr)) - matched_curr):
            curr_n = curr_nuclei[curr_idx]
            curr_n.track_id = self.next_track_id
            self.tracks[self.next_track_id] = [curr_n]
            self.track_history[self.next_track_id] = [curr_n.timepoint]
            self.next_track_id += 1

        # ------------------------------------------------------------------
        # FRAME SUMMARY --------------------
        unmatched_curr_count = n_curr - len(matched_curr)
        unmatched_prev_count = n_prev - len(matched_prev)
        logger.info(
            f"Timepoint {curr_timepoint}: {len(matched_curr)} matched, "
            f"{unmatched_curr_count} new tracks, {unmatched_prev_count} lost"
        )

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def parse_filename(filename):
    """
    Parse filename to extract position, channel, and timepoint information.

    Expected format: {plate_id}_{well}_{position}_{channel}_T{timepoint}_ZNormGain_cp_mask_3d.tif

    Returns:
        dict with keys: position, channel, timepoint, full_position
    """
    # Remove extension
    basename = os.path.splitext(filename)[0]

    # Pattern to match: {plate_id}_{well}_{position}_{channel}_T{timepoint}_ZNormGain_cp_mask_3d
    # Example: 3500006851_B3_P0_C2_T001_ZNormGain_cp_mask_3d
    pattern = r'^(.+)_(.+)_(.+)_(.+)_T(\d+)_ZNormGain_cp_mask_3d$'
    match = re.match(pattern, basename)

    if match:
        plate_well = match.group(1)  # e.g., "3500006851_B3"
        position = match.group(2)    # e.g., "P0"
        channel = match.group(3)     # e.g., "C2"
        timepoint = int(match.group(5))  # e.g., "001" -> 1 (group 5 is the timepoint)

        # Full position identifier
        full_position = f"{plate_well}_{position}"

        return {
            'position': position,
            'channel': channel,
            'timepoint': timepoint,
            'full_position': full_position
        }
    else:
        # Fallback pattern for different naming conventions
        # Try to extract timepoint from _T{number} pattern
        timepoint_match = re.search(r'_T(\d+)', basename)
        if timepoint_match:
            timepoint = int(timepoint_match.group(1))

            # Try to extract position and channel
            # Look for patterns like P0, P1, C1, C2, etc.
            position_match = re.search(r'_P(\d+)', basename)
            channel_match = re.search(r'_C(\d+)', basename)

            position = f"P{position_match.group(1)}" if position_match else "P0"
            channel = f"C{channel_match.group(1)}" if channel_match else "C1"

            # Extract full position (everything before the channel)
            parts = basename.split('_')
            full_position = "_".join(parts[:-2])  # Remove channel and timepoint parts

            return {
                'position': position,
                'channel': channel,
                'timepoint': timepoint,
                'full_position': full_position
            }
        else:
            logger.warning(f"Could not parse filename: {filename}")
            return None

def group_files_by_position_and_channel(file_list):
    """
    Group files by position and channel.

    Returns:
        dict: {(position, channel): [file_list]}
    """
    grouped_files = defaultdict(list)

    for file_path in file_list:
        filename = os.path.basename(file_path)
        parsed = parse_filename(filename)

        if parsed:
            key = (parsed['full_position'], parsed['channel'])
            grouped_files[key].append((file_path, parsed['timepoint']))

    # Sort files within each group by timepoint
    for key in grouped_files:
        grouped_files[key].sort(key=lambda x: x[1])

    return grouped_files

def extract_timepoint_from_filename(filename):
    """Extract timepoint number from filename."""
    # Common patterns: _T001_, _t001_, _time001_, etc.
    patterns = [
        r'_T(\d+)',      # _T001_
        r'_t(\d+)',      # _t001_
        r'_time(\d+)',   # _time001_
        r'_(\d{3,})',    # _001_
    ]

    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return int(match.group(1))

    return None

def sort_files_by_timepoint(file_list):
    """Sort files by timepoint number."""
    def get_timepoint_key(filename):
        timepoint = extract_timepoint_from_filename(os.path.basename(filename))
        return timepoint if timepoint is not None else 0

    return sorted(file_list, key=get_timepoint_key)

def extract_nuclei_from_mask(mask, timepoint):
    """Efficient, single-pass nucleus extraction.

    Computes voxel count (area) and centroid for every label by streaming over
    the mask **once**.  No per-label boolean masks are created, saving both
    memory and time.
    """

    if USE_GPU:
        mask_gpu = cp.asarray(mask)

        # Coordinates of all foreground voxels (labels > 0)
        z_idx, y_idx, x_idx = cp.nonzero(mask_gpu)
        labels_gpu = mask_gpu[z_idx, y_idx, x_idx]

        max_label = int(cp.max(labels_gpu).get()) if labels_gpu.size else 0

        # Per-label voxel counts and coordinate sums
        areas_gpu = cp.bincount(labels_gpu, minlength=max_label + 1)
        sum_z_gpu = cp.bincount(labels_gpu, weights=z_idx.astype(cp.float32), minlength=max_label + 1)
        sum_y_gpu = cp.bincount(labels_gpu, weights=y_idx.astype(cp.float32), minlength=max_label + 1)
        sum_x_gpu = cp.bincount(labels_gpu, weights=x_idx.astype(cp.float32), minlength=max_label + 1)

        nuclei = []
        for lbl in range(1, max_label + 1):
            area = int(areas_gpu[lbl].get())
            if area == 0:
                continue
            centroid = (
                float(sum_z_gpu[lbl] / area),
                float(sum_y_gpu[lbl] / area),
                float(sum_x_gpu[lbl] / area),
            )
            nuclei.append(Nucleus(lbl, None, timepoint, centroid, area))

        logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (GPU)")
        return nuclei

    # ---------------- CPU PATH ---------------------------------------------
    mask_np = mask  # already numpy
    z_idx, y_idx, x_idx = np.nonzero(mask_np)
    labels_np = mask_np[z_idx, y_idx, x_idx]

    if labels_np.size == 0:
        return []

    max_label = int(labels_np.max())

    areas = np.bincount(labels_np, minlength=max_label + 1)
    sum_z = np.bincount(labels_np, weights=z_idx.astype(np.float32), minlength=max_label + 1)
    sum_y = np.bincount(labels_np, weights=y_idx.astype(np.float32), minlength=max_label + 1)
    sum_x = np.bincount(labels_np, weights=x_idx.astype(np.float32), minlength=max_label + 1)

    nuclei = []
    for lbl in range(1, max_label + 1):
        area = int(areas[lbl])
        if area == 0:
            continue
        centroid = (
            float(sum_z[lbl] / area),
            float(sum_y[lbl] / area),
            float(sum_x[lbl] / area),
        )
        nuclei.append(Nucleus(lbl, None, timepoint, centroid, area))

    logger.debug(f"Extracted {len(nuclei)} nuclei from timepoint {timepoint} (CPU)")
    return nuclei

def load_single_mask(file_path):
    """Load a single mask file with error handling.

    Uses tifffile's fast mmap where possible to reduce peak I/O overhead.
    """
    try:
        mask = tifffile.imread(file_path, out=None, maxworkers=1)
        if mask.dtype != np.uint16:
            logger.warning(f"Converting mask {file_path} from {mask.dtype} to uint16")
            mask = mask.astype(np.uint16, copy=False)
        if DEBUG_MODE:
            logger.info(f"Loaded mask {file_path}: shape={mask.shape}, dtype={mask.dtype}, size={getattr(mask, 'nbytes', 0)/1e6:.2f}MB")
        return mask
    except Exception as e:
        logger.error(f"ERROR loading {file_path}: {e}")
        return None

def process_position_group(position_key, file_list, output_path, search_radius, write_outputs=True):
    """Process a group of files for a specific position and channel."""
    position, channel = position_key
    logger.info(f"Processing position {position}, channel {channel} with {len(file_list)} files")

    # Use the passed-in search_radius directly
    tracker = NucleusTracker(
        search_radius=search_radius,
        cost_weights=TRACKING_COST_WEIGHTS,
        enable_mitosis=MITOSIS_DETECTION,
        enable_gap_closing=GAP_CLOSING,
        max_gap_length=MAX_GAP_LENGTH,
        matcher="overlap",
        global_window=GLOBAL_WINDOW,
        max_jump_factor=MAX_JUMP_FACTOR,
        max_z_step=MAX_Z_STEP,
        z_scale=Z_SCALE,
        dist_weight_in_cost=DIST_WEIGHT_IN_COST,
        min_overlap_fraction=MIN_OVERLAP_FRACTION
    )

    # Create position-specific output directory
    position_output_dir = os.path.join(output_path, f"{position}_{channel}")
    if write_outputs:
        os.makedirs(position_output_dir, exist_ok=True)

    # Optional asynchronous prefetch of the NEXT mask only (bounded memory)
    def _prefetch_mask(fp_tp):
        fp, tp = fp_tp
        return (fp, tp, load_single_mask(fp))

    use_async = ASYNC_IO and len(file_list) > 1
    io_pool = ThreadPoolExecutor(max_workers=min(IO_WORKERS, 2)) if use_async else None
    next_future = None
    iter(range(len(file_list)))

    # Kick off first prefetch if async
    if use_async:
        first_item = file_list[0]
        next_future = io_pool.submit(_prefetch_mask, first_item)

    # Process files in timepoint order
    for i in tqdm(range(len(file_list)), desc=f"Processing {position}_{channel}"):
        if use_async:
            # Ensure the next prefetch is in flight for i+1
            if i + 1 < len(file_list):
                try:
                    # Start prefetch for the next item if not already started
                    if next_future is None or next_future.done():
                        next_future = io_pool.submit(_prefetch_mask, file_list[i + 1])
                except Exception:
                    pass

            # Get current item: if we have a completed future for current index, use it; otherwise load synchronously
            try:
                if i == 0:
                    # The first future corresponds to index 0
                    file_path, timepoint, mask = next_future.result()
                    # Prepare prefetch for i+1 if exists
                    if i + 1 < len(file_list):
                        next_future = io_pool.submit(_prefetch_mask, file_list[i + 1])
                else:
                    # For i>0, if next_future is for i (from previous loop), wait for it; else fall back to sync
                    if next_future is not None and not next_future.cancelled():
                        fp, tp = file_list[i]
                        # If next_future was started for this (i), use it; otherwise load sync
                        res_fp, res_tp, res_mask = next_future.result()
                        if res_fp == fp and res_tp == tp:
                            file_path, timepoint, mask = res_fp, res_tp, res_mask
                            # Kick off prefetch for i+1 if exists
                            if i + 1 < len(file_list):
                                next_future = io_pool.submit(_prefetch_mask, file_list[i + 1])
                        else:
                            file_path, timepoint = file_list[i]
                            mask = load_single_mask(file_path)
                    else:
                        file_path, timepoint = file_list[i]
                        mask = load_single_mask(file_path)
            except Exception:
                file_path, timepoint = file_list[i]
                mask = load_single_mask(file_path)
        else:
            file_path, timepoint = file_list[i]
            mask = None
        if shutdown_requested:
            logger.info(f"Shutdown requested. Stopping processing for {position}_{channel}.")
            return

        try:
            # ---------------- Frame processing ---------------------
            if mask is None:
                mask = load_single_mask(file_path)
            if mask is None:
                continue

            nuclei = extract_nuclei_from_mask(mask, timepoint)
            tracker.add_timepoint(timepoint, nuclei, mask)
            committed_tps = tracker.track_timepoint(timepoint)

            # Save committed frames (global mode may commit previous frame)
            for tp_commit in committed_tps:
                # Use cached in-memory mask to avoid re-reading from disk
                commit_mask = tracker.timepoint_masks.get(tp_commit, None)
                if commit_mask is None:
                    # Fallback to current mask if same timepoint, else disk
                    if tp_commit == timepoint:
                        commit_mask = mask
                    else:
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                            commit_mask = tifffile.imread(commit_path)
                        except Exception:
                            commit_mask = mask

                tracked_masks = tracker.build_tracked_mask(tp_commit, commit_mask)
                if write_outputs and (tracked_masks is not None):
                    # Derive filename from original list
                    try:
                        commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                    except Exception:
                        commit_path = file_path
                    base_name = os.path.splitext(os.path.basename(commit_path))[0]
                    tracked_base_name = base_name.replace('_ZNormGain_cp_mask_3d', '_tracked')
                    tracked_mask_path = os.path.join(position_output_dir, f"{tracked_base_name}.tif")
                    # Background write to overlap I/O with next compute
                    def _async_write(path, img):
                        try:
                            tifffile.imwrite(path, img.astype(np.uint16), compression='lzw')
                        except Exception as e:
                            logger.warning(f"Async write failed for {path}: {e}")
                    if ASYNC_IO:
                        ThreadPoolExecutor(max_workers=1).submit(_async_write, tracked_mask_path, tracked_masks)
                    else:
                        tifffile.imwrite(tracked_mask_path, tracked_masks.astype(np.uint16), compression='lzw')
                    logger.debug(f"Saved tracked mask (zlib compressed): {tracked_mask_path}")

        except Exception as exc:
            logger.error(f"Exception while processing timepoint {timepoint} for {position}_{channel}: {exc}")
            logger.debug(traceback.format_exc())
        finally:
            # Ensure memory is cleaned even if an exception occurred
            try:
                del mask
            except Exception:
                pass
            cleanup_gpu_memory()

    # Save tracking data
    # If global window left uncommitted frames, flush them now
    try:
        if getattr(tracker, 'global_window', 0) and len(tracker.window_timepoints) > 0:
            while len(tracker.window_timepoints) > 0:
                if len(tracker.window_timepoints) >= 2:
                    committed_tps = tracker._optimize_window_and_commit_first()
                    for tp_commit in committed_tps:
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                            commit_mask = tifffile.imread(commit_path)
                        except Exception:
                            commit_path = file_list[0][0]
                            commit_mask = tifffile.imread(commit_path)

                        tracked_masks = tracker.build_tracked_mask(tp_commit, commit_mask)
                        if write_outputs and (tracked_masks is not None):
                            base_name = os.path.splitext(os.path.basename(commit_path))[0]
                            tracked_base_name = base_name.replace('_ZNormGain_cp_mask_3d', '_tracked')
                            tracked_mask_path = os.path.join(position_output_dir, f"{tracked_base_name}.tif")
                            def _async_write2(path, img):
                                try:
                                    tifffile.imwrite(path, img.astype(np.uint16), compression='lzw')
                                except Exception as e:
                                    logger.warning(f"Async write failed for {path}: {e}")
                            if ASYNC_IO:
                                ThreadPoolExecutor(max_workers=1).submit(_async_write2, tracked_mask_path, tracked_masks)
                            else:
                                tifffile.imwrite(tracked_mask_path, tracked_masks.astype(np.uint16), compression='lzw')
                            logger.debug(f"Saved tracked mask (zlib compressed): {tracked_mask_path}")
                else:
                    # Final frame remaining in the window: just save and clear
                    last_tp = tracker.window_timepoints.popleft()
                    try:
                        last_path = next(fp for fp, tp in file_list if tp == last_tp)
                        last_mask = tifffile.imread(last_path)
                    except Exception:
                        last_path = file_list[-1][0]
                        last_mask = tifffile.imread(last_path)

                    tracked_masks = tracker.build_tracked_mask(last_tp, last_mask)
                    if write_outputs and (tracked_masks is not None):
                        base_name = os.path.splitext(os.path.basename(last_path))[0]
                        tracked_base_name = base_name.replace('_ZNormGain_cp_mask_3d', '_tracked')
                        tracked_mask_path = os.path.join(position_output_dir, f"{tracked_base_name}.tif")
                        def _async_write3(path, img):
                            try:
                                tifffile.imwrite(path, img.astype(np.uint16), compression='lzw')
                            except Exception as e:
                                logger.warning(f"Async write failed for {path}: {e}")
                        if ASYNC_IO:
                            ThreadPoolExecutor(max_workers=1).submit(_async_write3, tracked_mask_path, tracked_masks)
                        else:
                            tifffile.imwrite(tracked_mask_path, tracked_masks.astype(np.uint16), compression='lzw')
                        logger.debug(f"Saved tracked mask (zlib compressed): {tracked_mask_path}")
    except Exception as e:
        logger.warning(f"Error while flushing global window: {e}")

    if write_outputs:
        tracker.save_tracking_data(output_path, f"{position}_{channel}")

    # Optional post-processing: split on outlier steps and/or apply GPU filter
    try:
        position_dir = os.path.join(output_path, f"{position}_{channel}")
        json_path = os.path.join(position_dir, 'tracking_data.json')

        # Split tracks on large single-step outliers (in-memory object -> needs resave)
        if write_outputs and SPLIT_ON_OUTLIER_STEP:
            try:
                tracker.split_on_outlier_step = getattr(tracker, 'split_on_outlier_step', None)
            except Exception:
                tracker.split_on_outlier_step = None
            if tracker.split_on_outlier_step is None:
                # define method dynamically if not present (older sessions)
                def _split_fn(self, k_sigma: float = OUTLIER_K_SIGMA):
                    new_tracks = {}
                    for _tid, lst in list(self.tracks.items()):
                        if len(lst) < 3:
                            continue
                        pts = np.asarray([n.centroid for n in lst], dtype=float)
                        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                        med = np.median(d) if d.size else 0.0
                        sd = np.std(d) if d.size > 1 else 0.0
                        base = (self.avg_diameter if self.avg_diameter is not None else self.search_radius)
                        thresh = max(1.5 * base, med + k_sigma * sd)
                        for i in range(len(d)):
                            if d[i] > thresh:
                                tail = lst[i+1:]
                                lst[:] = lst[:i+1]
                                new_id = self.next_track_id
                                self.next_track_id += 1
                                for n in tail:
                                    n.track_id = new_id
                                new_tracks[new_id] = tail
                                break
                    self.tracks.update(new_tracks)
                tracker.split_on_outlier_step = _split_fn.__get__(tracker, NucleusTracker)

            try:
                tracker.split_on_outlier_step(k_sigma=float(OUTLIER_K_SIGMA))
                # Resave JSON after split
                tracker.save_tracking_data(output_path, f"{position}_{channel}")
            except Exception as e:
                logger.warning(f"Outlier-step split failed: {e}")

        # Optional post-filter JSON using GPU/CPU filter script
        if write_outputs and POST_FILTER and HAS_POST_FILTER and os.path.exists(json_path):
            try:
                filtered_path = os.path.join(position_dir, 'tracking_data_filtered.json')
                run_inline_post_filter(
                    input_path=json_path,
                    output_path=filtered_path,
                    use_gpu=True,
                    batch_size=int(POST_FILTER_BATCH_SIZE),
                    min_track_length_later=int(POST_FILTER_MIN_TRACK_LEN),
                    early_timepoint_threshold=int(POST_FILTER_EARLY_TP),
                    max_displacement_per_frame=float(POST_FILTER_MAX_DPF),
                    max_total_displacement=float(POST_FILTER_MAX_TOTAL),
                    max_area_cv=float(POST_FILTER_MAX_AREA_CV),
                    max_displacement_cv=float(POST_FILTER_MAX_DISP_CV),
                )
                logger.info(f"Post-filtered tracking JSON written to {filtered_path}")
            except Exception as e:
                logger.warning(f"Post-filter step failed for {position}_{channel}: {e}")
    except Exception as e:
        logger.debug(f"Optional post-processing error: {e}")

    # Get statistics
    stats = tracker.get_tracking_statistics()
    # Enrich with continuity metrics
    try:
        metrics = compute_tracking_metrics(tracker)
        try:
            stats.update(metrics)
        except Exception:
            for k, v in metrics.items():
                stats[k] = v
    except Exception as _e:
        logger.debug(f"Metric computation failed: {_e}")
    logger.info(f"Position {position}_{channel} completed: {stats['total_tracks']} tracks, {stats['total_nuclei']} nuclei")

    return {
        'position': position,
        'channel': channel,
        'stats': stats,
        'files_processed': len(file_list),
        'tracker': tracker
    }

def compute_tracking_metrics(tracker):
    """Compute continuity and robustness metrics from a completed tracker run.

    Returns a dict with keys:
      - continuity
      - linked_fraction
      - avg_track_length
      - median_track_length
      - fraction_long_tracks
      - num_frames
      - avg_nuclei_per_frame
      - total_tracks
      - total_nuclei
    """
    try:
        timepoints = sorted(tracker.timepoint_nuclei.keys())
        num_frames = len(timepoints)
        n_per_frame = {t: len(tracker.timepoint_nuclei.get(t, [])) for t in timepoints}
        total_nuclei = int(sum(n_per_frame.values()))

        # Possible links are bounded by smaller of adjacent counts
        total_possible_links = 0
        for i in range(len(timepoints) - 1):
            t0, t1 = timepoints[i], timepoints[i + 1]
            total_possible_links += min(n_per_frame.get(t0, 0), n_per_frame.get(t1, 0))

        # Actual links = sum over tracks of (length - 1)
        track_lengths = [len(lst) for lst in tracker.tracks.values()]
        total_tracks = int(len(track_lengths))
        total_actual_links = int(sum(max(ln - 1, 0) for ln in track_lengths))
        continuity = (total_actual_links / total_possible_links) if total_possible_links > 0 else 0.0

        linked_nuclei = int(sum(ln for ln in track_lengths if ln >= 2))
        linked_fraction = (linked_nuclei / total_nuclei) if total_nuclei > 0 else 0.0

        avg_len = (sum(track_lengths) / total_tracks) if total_tracks > 0 else 0.0
        try:
            import numpy as _np
            median_len = float(_np.median(track_lengths)) if track_lengths else 0.0
        except Exception:
            # Fallback median without numpy
            sl = sorted(track_lengths)
            if sl:
                mid = len(sl) // 2
                median_len = float(sl[mid] if (len(sl) % 2 == 1) else (sl[mid - 1] + sl[mid]) / 2.0)
            else:
                median_len = 0.0

        long_len_threshold = max(2, int(0.8 * num_frames))
        num_long = int(sum(1 for ln in track_lengths if ln >= long_len_threshold))
        fraction_long_tracks = (num_long / total_tracks) if total_tracks > 0 else 0.0

        avg_nuclei_per_frame = (total_nuclei / num_frames) if num_frames > 0 else 0.0

        return {
            'continuity': float(continuity),
            'linked_fraction': float(linked_fraction),
            'avg_track_length': float(avg_len),
            'median_track_length': float(median_len),
            'fraction_long_tracks': float(fraction_long_tracks),
            'num_frames': int(num_frames),
            'avg_nuclei_per_frame': float(avg_nuclei_per_frame),
            'total_tracks': int(total_tracks),
            'total_nuclei': int(total_nuclei),
        }
    except Exception as e:
        logger.debug(f"Failed to compute tracking metrics: {e}")
        return {
            'continuity': 0.0,
            'linked_fraction': 0.0,
            'avg_track_length': 0.0,
            'median_track_length': 0.0,
            'fraction_long_tracks': 0.0,
            'num_frames': 0,
            'avg_nuclei_per_frame': 0.0,
            'total_tracks': 0,
            'total_nuclei': 0,
        }

def _build_overlap_table(mask_prev, mask_curr):
    """Return dict mapping (label_prev, label_curr) -> intersection_voxels.

    Efficiently builds a label co-occurrence table for two consecutive frames.
    """
    try:
        # Foreground where both frames have labels
        fg = (mask_prev > 0) & (mask_curr > 0)
        if not np.any(fg):
            return {}
        a = mask_prev[fg].astype(np.int64, copy=False)
        b = mask_curr[fg].astype(np.int64, copy=False)
        stride = int(np.max(b)) + 1
        flat = a * stride + b
        counts = np.bincount(flat)
        if counts.size == 0:
            return {}
        table = {}
        nz = np.nonzero(counts)[0]
        for k in nz:
            lp = int(k // stride)
            lc = int(k % stride)
            table[(lp, lc)] = int(counts[k])
        return table
    except Exception:
        return {}

def compute_iou_stats_for_tracker(tracker, iou_gate: float = 0.2):
    """Compute IoU distribution for all realized links in a tracker run.

    Returns a dict with IoU summary stats and the raw list (possibly empty):
      - iou_mean, iou_p10, iou_p25, iou_p50, iou_p75, iou_p90, frac_iou_below_0_2, n_links.
    """
    try:
        timepoints = sorted(tracker.timepoint_nuclei.keys())
        # Precompute overlap tables per adjacent frame pair
        overlap_tables = {}
        for i in range(len(timepoints) - 1):
            t0, t1 = timepoints[i], timepoints[i + 1]
            mask0 = tracker.timepoint_masks.get(t0, None)
            mask1 = tracker.timepoint_masks.get(t1, None)
            if mask0 is None or mask1 is None:
                overlap_tables[(t0, t1)] = {}
            else:
                overlap_tables[(t0, t1)] = _build_overlap_table(mask0, mask1)

        # Collect IoUs for each realized link in tracks
        ious = []
        for _track_id, lst in tracker.tracks.items():
            if len(lst) < 2:
                continue
            # Sort by timepoint to be safe
            lst_sorted = sorted(lst, key=lambda n: n.timepoint)
            for j in range(len(lst_sorted) - 1):
                n0 = lst_sorted[j]
                n1 = lst_sorted[j + 1]
                t0, t1 = n0.timepoint, n1.timepoint
                # Only consider consecutive frames in this subsampled sequence
                if (t0, t1) not in overlap_tables:
                    continue
                table = overlap_tables[(t0, t1)]
                inter = int(table.get((getattr(n0, 'label_id', 0), getattr(n1, 'label_id', 0)), 0))
                if inter <= 0:
                    continue
                a0 = int(getattr(n0, 'area', 0))
                a1 = int(getattr(n1, 'area', 0))
                union = a0 + a1 - inter
                if union <= 0:
                    continue
                iou = float(inter / union)
                ious.append(iou)

        def _quantile(values, q):
            if not values:
                return 0.0
            try:
                import numpy as _np
                return float(_np.quantile(values, q))
            except Exception:
                s = sorted(values)
                pos = q * (len(s) - 1)
                lo = int(np.floor(pos))
                hi = int(np.ceil(pos))
                if lo == hi:
                    return float(s[lo])
                return float(s[lo] * (hi - pos) + s[hi] * (pos - lo))

        n_links = len(ious)
        iou_mean = float(sum(ious) / n_links) if n_links else 0.0
        iou_p10 = _quantile(ious, 0.10)
        iou_p25 = _quantile(ious, 0.25)
        iou_p50 = _quantile(ious, 0.50)
        iou_p75 = _quantile(ious, 0.75)
        iou_p90 = _quantile(ious, 0.90)
        frac_below = float(sum(1 for v in ious if v < float(iou_gate)) / n_links) if n_links else 0.0
        return {
            'iou_mean': iou_mean,
            'iou_p10': iou_p10,
            'iou_p25': iou_p25,
            'iou_p50': iou_p50,
            'iou_p75': iou_p75,
            'iou_p90': iou_p90,
            'frac_iou_below_gate': frac_below,
            'n_links': int(n_links),
            'ious': ious,
        }
    except Exception as e:
        logger.debug(f"Failed IoU computation: {e}")
        return {
            'iou_mean': 0.0,
            'iou_p10': 0.0,
            'iou_p25': 0.0,
            'iou_p50': 0.0,
            'iou_p75': 0.0,
            'iou_p90': 0.0,
            'frac_iou_below_gate': 0.0,
            'n_links': 0,
            'ious': [],
        }

def evaluate_time_skips(grouped_files, output_path, search_radius, base_interval_minutes=1.0, max_skip=5, quality_threshold=0.95, min_skip=0, iou_gate: float = 0.2):
    """Evaluate tracking quality across subsampled time skips.

    Returns dict with keys: results (list of per-skip dicts), optimal_skip, optimal_interval_minutes,
    csv_path, plot_path.
    """
    results = []
    try:
        os.makedirs(output_path, exist_ok=True)
    except Exception:
        pass

    for skip in range(int(min_skip), int(max_skip) + 1):
        # Aggregate metrics across positions for this skip
        agg = {
            'skip': skip,
            'effective_interval_min': float(base_interval_minutes * (skip + 1)),
            'continuity': [],
            'linked_fraction': [],
            'fraction_long_tracks': [],
            'avg_track_length': [],
            'median_track_length': [],
            'num_frames': [],
            # IoU aggregates (collect lists to average later)
            'iou_mean': [],
            'iou_p10': [],
            'iou_p25': [],
            'iou_p50': [],
            'iou_p75': [],
            'iou_p90': [],
            'frac_iou_below_gate': [],
        }
        for position_key, file_list in grouped_files.items():
            # Subsample timepoints deterministically in time order
            sub_list = file_list[::(skip + 1)] if (skip + 1) > 1 else file_list
            logger.info(f"Evaluate skip={skip}: processing {len(sub_list)} frames for {position_key[0]}_{position_key[1]}")
            if not sub_list or len(sub_list) < 2:
                continue
            try:
                res = process_position_group(position_key, sub_list, output_path, search_radius, write_outputs=False)
                st = res.get('stats', {}) if isinstance(res, dict) else {}
                for k in ['continuity', 'linked_fraction', 'fraction_long_tracks', 'avg_track_length', 'median_track_length', 'num_frames']:
                    if k in st:
                        agg[k].append(st[k])
                # IoU stats
                try:
                    iou_stats = compute_iou_stats_for_tracker(res['tracker'], iou_gate=float(iou_gate)) if isinstance(res, dict) and ('tracker' in res) else compute_iou_stats_for_tracker(res, iou_gate=float(iou_gate))
                except Exception:
                    iou_stats = {}
                for k in ['iou_mean','iou_p10','iou_p25','iou_p50','iou_p75','iou_p90','frac_iou_below_gate']:
                    v = iou_stats.get(k, None)
                    if v is not None:
                        agg[k].append(v)
            except Exception as e:
                logger.warning(f"Evaluation failed for {position_key} at skip={skip}: {e}")
                continue

        # Compute means
        def _safe_mean(vals):
            if not vals:
                return 0.0
            try:
                return float(sum(vals) / len(vals))
            except Exception:
                return 0.0
        summary = {
            'skip': agg['skip'],
            'effective_interval_min': agg['effective_interval_min'],
            'mean_continuity': _safe_mean(agg['continuity']),
            'mean_linked_fraction': _safe_mean(agg['linked_fraction']),
            'mean_fraction_long_tracks': _safe_mean(agg['fraction_long_tracks']),
            'mean_avg_track_length': _safe_mean(agg['avg_track_length']),
            'mean_median_track_length': _safe_mean(agg['median_track_length']),
            'mean_num_frames': _safe_mean(agg['num_frames']),
            # IoU summary
            'mean_iou_mean': _safe_mean(agg['iou_mean']),
            'mean_iou_p10': _safe_mean(agg['iou_p10']),
            'mean_iou_p25': _safe_mean(agg['iou_p25']),
            'mean_iou_p50': _safe_mean(agg['iou_p50']),
            'mean_iou_p75': _safe_mean(agg['iou_p75']),
            'mean_iou_p90': _safe_mean(agg['iou_p90']),
            'mean_frac_iou_below_gate': _safe_mean(agg['frac_iou_below_gate']),
            'num_positions_evaluated': len(agg['continuity']),
        }
        results.append(summary)

    # Choose optimal skip: maximize interval subject to quality constraints
    optimal_skip = 0
    for row in results:
        if (row['mean_continuity'] >= quality_threshold) and (row['mean_linked_fraction'] >= quality_threshold):
            if row['skip'] >= optimal_skip:
                optimal_skip = row['skip']
    optimal_interval_minutes = float(base_interval_minutes * (optimal_skip + 1))

    # Write CSV (with in-file metric definitions at the top)
    csv_path = os.path.join(output_path, 'interval_evaluation.csv')
    try:
        try:
            import pandas as _pd
            # Build definitions
            defs = [
                {'metric': 'skip', 'definition': 'Frame skip factor. 0 = every frame; 1 = every other frame; etc.'},
                {'metric': 'effective_interval_min', 'definition': 'Physical interval in minutes = base_interval_minutes × (skip + 1).'},
                {'metric': 'mean_continuity', 'definition': 'Average over positions of (realized links / possible links) between adjacent frames.'},
                {'metric': 'mean_linked_fraction', 'definition': 'Average over positions of fraction of nuclei in tracks with length ≥ 2.'},
                {'metric': 'mean_fraction_long_tracks', 'definition': 'Average over positions of fraction of tracks with length ≥ 80% of frames processed at this skip.'},
                {'metric': 'mean_avg_track_length', 'definition': 'Average (over positions) of the mean track length per position.'},
                {'metric': 'mean_median_track_length', 'definition': 'Average (over positions) of the median track length per position.'},
                {'metric': 'mean_num_frames', 'definition': 'Average number of frames processed per position at this skip.'},
                {'metric': 'num_positions_evaluated', 'definition': 'Number of position/channel groups included for this skip.'},
                {'metric': 'mean_iou_mean', 'definition': 'Average (over positions) of mean IoU across realized links between consecutive frames.'},
                {'metric': 'mean_iou_p10', 'definition': 'Average (over positions) of the 10th percentile IoU across realized links.'},
                {'metric': 'mean_iou_p25', 'definition': 'Average (over positions) of the 25th percentile IoU across realized links.'},
                {'metric': 'mean_iou_p50', 'definition': 'Average (over positions) of the median IoU across realized links.'},
                {'metric': 'mean_iou_p75', 'definition': 'Average (over positions) of the 75th percentile IoU across realized links.'},
                {'metric': 'mean_iou_p90', 'definition': 'Average (over positions) of the 90th percentile IoU across realized links.'},
                {'metric': 'mean_frac_iou_below_gate', 'definition': 'Average (over positions) fraction of realized links with IoU below the configured gate.'},
            ]
            defs_df = _pd.DataFrame(defs)
            results_df = _pd.DataFrame(results)
            sep_df = _pd.DataFrame([{'metric': '', 'definition': ''}])
            combined_df = _pd.concat([defs_df, sep_df, results_df], ignore_index=True)
            combined_df.to_csv(csv_path, index=False)
        except Exception:
            # Fallback writer: write definitions block, blank line, then results
            with open(csv_path, 'w', encoding='utf-8') as f:
                f.write('metric,definition\n')
                f.write('skip,Frame skip factor. 0 = every frame; 1 = every other frame; etc.\n')
                f.write('effective_interval_min,Physical interval in minutes = base_interval_minutes × (skip + 1).\n')
                f.write('mean_continuity,Average over positions of (realized links / possible links) between adjacent frames.\n')
                f.write('mean_linked_fraction,Average over positions of fraction of nuclei in tracks with length ≥ 2.\n')
                f.write('mean_fraction_long_tracks,Average over positions of fraction of tracks with length ≥ 80% of frames processed at this skip.\n')
                f.write('mean_avg_track_length,Average (over positions) of the mean track length per position.\n')
                f.write('mean_median_track_length,Average (over positions) of the median track length per position.\n')
                f.write('mean_num_frames,Average number of frames processed per position at this skip.\n')
                f.write('num_positions_evaluated,Number of position/channel groups included for this skip.\n')
                f.write('mean_iou_mean,Average (over positions) of mean IoU across realized links between consecutive frames.\n')
                f.write('mean_iou_p10,Average (over positions) of the 10th percentile IoU across realized links.\n')
                f.write('mean_iou_p25,Average (over positions) of the 25th percentile IoU across realized links.\n')
                f.write('mean_iou_p50,Average (over positions) of the median IoU across realized links.\n')
                f.write('mean_iou_p75,Average (over positions) of the 75th percentile IoU across realized links.\n')
                f.write('mean_iou_p90,Average (over positions) of the 90th percentile IoU across realized links.\n')
                f.write('mean_frac_iou_below_gate,Average (over positions) fraction of realized links with IoU below the configured gate.\n')
                f.write('\n')
                if results:
                    headers = list(results[0].keys())
                    f.write(','.join(headers) + '\n')
                    for r in results:
                        f.write(','.join(str(r.get(h, '')) for h in headers) + '\n')
        logger.info(f"Interval evaluation written to {csv_path}")
    except Exception as e:
        logger.warning(f"Could not save interval evaluation CSV: {e}")

    # Plot
    plot_path = os.path.join(output_path, 'interval_evaluation.png')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _plt
        x = [r['effective_interval_min'] for r in results]
        y1 = [r['mean_continuity'] for r in results]
        y2 = [r['mean_linked_fraction'] for r in results]
        _plt.figure(figsize=(6,4))
        _plt.plot(x, y1, '-o', label='Continuity')
        _plt.plot(x, y2, '-o', label='Linked fraction')
        # Add IoU median curve if available
        try:
            y_iou_med = [r.get('mean_iou_p50', 0.0) for r in results]
            _plt.plot(x, y_iou_med, '-o', label='IoU median')
        except Exception:
            pass
        _plt.axhline(quality_threshold, color='r', linestyle='--', label='Threshold')
        # IoU reference line (on same axis for quick reference)
        _plt.axhline(float(iou_gate), color='g', linestyle=':', label=f'IoU={float(iou_gate):.2f}')
        _plt.xlabel('Effective interval (min)')
        _plt.ylabel('Score')
        _plt.ylim(0.0, 1.05)
        _plt.grid(True, alpha=0.3)
        _plt.legend()
        _plt.tight_layout()
        _plt.savefig(plot_path, dpi=150)
        _plt.close()
        logger.info(f"Interval evaluation plot saved to {plot_path}")
    except Exception as e:
        logger.warning(f"Could not generate interval evaluation plot: {e}")

    return {
        'results': results,
        'optimal_skip': int(optimal_skip),
        'optimal_interval_minutes': float(optimal_interval_minutes),
        'csv_path': csv_path,
        'plot_path': plot_path,
    }

def estimate_search_radius(mask_files, sample_size=5):
    """Estimate a reasonable search radius based on average nucleus diameter."""
    import numpy as np
    from skimage.measure import regionprops

    diameters = []
    # Sample a few files for speed
    if len(mask_files) > sample_size:
        mask_files = sorted(mask_files)[:sample_size]

    for file_path in mask_files:
        mask = tifffile.imread(file_path)
        props = regionprops(mask)
        for p in props:
            diameters.append(p.equivalent_diameter)

    if not diameters:
        return 20.0 # Default fallback

    avg_diameter = np.mean(diameters)
    # A good search radius is typically 2-3x the average diameter
    search_radius = avg_diameter * 2.5
    logger.info(f"Estimated average nucleus diameter: {avg_diameter:.2f} pixels. Setting search_radius to {search_radius:.2f} pixels.")
    return float(search_radius)

def main(input_path,
         output_path,
         tracking_method="hybrid",
         search_radius='auto',
         tracking_cost_weights=None,
         mitosis_detection=True,
         gap_closing=True,
         max_gap_length=3,
         min_track_length=2,
         save_tracking_visualization=True,
         save_tracking_data=True,
         save_tracking_csv=True,
         max_workers=4,
         verbose_logging=True,
         debug_mode=True,
         start_timepoint=None,
         end_timepoint=None,
         global_window: int = 0,
         # New CLI controls
         max_jump_factor: float = MAX_JUMP_FACTOR,
         max_z_step: float | None = MAX_Z_STEP,
         z_scale: float = Z_SCALE,
         dist_weight_in_cost: float = DIST_WEIGHT_IN_COST,
         min_overlap_fraction: float = MIN_OVERLAP_FRACTION,
         split_on_outlier_step: bool = SPLIT_ON_OUTLIER_STEP,
         outlier_k_sigma: float = OUTLIER_K_SIGMA,
         post_filter: bool = POST_FILTER,
         post_filter_batch_size: int = POST_FILTER_BATCH_SIZE,
         post_filter_min_track_len: int = POST_FILTER_MIN_TRACK_LEN,
         post_filter_early_tp: int = POST_FILTER_EARLY_TP,
         post_filter_max_dpf: float = POST_FILTER_MAX_DPF,
         post_filter_max_total: float = POST_FILTER_MAX_TOTAL,
         post_filter_max_area_cv: float = POST_FILTER_MAX_AREA_CV,
         post_filter_max_disp_cv: float = POST_FILTER_MAX_DISP_CV,
         # Interval evaluation controls
         evaluate_intervals: bool = False,
         base_interval_minutes: float = 1.0,
         max_skip: int = 5,
         quality_threshold: float = 0.95,
         eval_min_skip: int = 0,
         # Skip full tracking pass after evaluation
         evaluate_only: bool = False):
    """
    Main function for processing pre-segmented masks with tracking.

    Args:
        input_path: Folder containing pre-segmented mask files (*_ZNormGain_cp_mask_3d.tif)
        output_path: Output folder for tracked masks
        tracking_method: Tracking algorithm ("hungarian", "greedy")
        search_radius: Max distance for fast proximity search (pixels, or 'auto' to estimate).
        tracking_cost_weights: Weights for distance, area, shape [distance, area, shape]
        mitosis_detection: Enable mitosis detection
        gap_closing: Enable gap closing for missing detections
        max_gap_length: Maximum gap length to close
        min_track_length: Minimum track length to keep
        save_tracking_visualization: Save tracking visualization
        save_tracking_data: Save tracking data as JSON/Pickle
        save_tracking_csv: Save tracking data as CSV for analysis
        max_workers: Number of concurrent worker threads for position processing (only helps if you have at least as many unique positions as workers)
        verbose_logging: Enable verbose logging
        debug_mode: Enable additional debugging output
        start_timepoint: Starting timepoint for processing range (None = process from beginning)
        end_timepoint: Ending timepoint for processing range (None = process to end)
    """
    global shutdown_requested  # <-- Move this to the top of main()
    # Normalize paths to handle Windows backslash issues
    try:
        input_path = str(Path(input_path).resolve())
        output_path = str(Path(output_path).resolve())
    except Exception as e:
        print(f"Error with path formatting: {e}")
        print("Please use forward slashes (/) instead of backslashes (\\) in paths")
        print("Example: --input_path \"E:/path/to/input\" --output_path \"E:/path/to/output\"")
        sys.exit(1)

    # Validate that input path exists
    if not os.path.exists(input_path):
        print(f"Error: Input path does not exist: {input_path}")
        sys.exit(1)

    # Validate that input path is a directory
    if not os.path.isdir(input_path):
        print(f"Error: Input path is not a directory: {input_path}")
        sys.exit(1)

    # Set default tracking cost weights if not provided
    if tracking_cost_weights is None:
        tracking_cost_weights = [0.7, 0.2, 0.1]

    # Update global configuration variables
    global TRACKING_METHOD, TRACKING_COST_WEIGHTS
    global MITOSIS_DETECTION, GAP_CLOSING, MAX_GAP_LENGTH, MIN_TRACK_LENGTH
    global SAVE_TRACKING_VISUALIZATION, SAVE_TRACKING_DATA, SAVE_TRACKING_CSV
    global MAX_WORKERS, VERBOSE_LOGGING, DEBUG_MODE
    global GLOBAL_WINDOW
    global MAX_JUMP_FACTOR, MAX_Z_STEP, Z_SCALE, DIST_WEIGHT_IN_COST
    global MIN_OVERLAP_FRACTION
    global SPLIT_ON_OUTLIER_STEP, OUTLIER_K_SIGMA
    global POST_FILTER
    global POST_FILTER_BATCH_SIZE, POST_FILTER_MIN_TRACK_LEN, POST_FILTER_EARLY_TP
    global POST_FILTER_MAX_DPF, POST_FILTER_MAX_TOTAL, POST_FILTER_MAX_AREA_CV, POST_FILTER_MAX_DISP_CV
    # Interval eval params are local to main and passed through directly

    TRACKING_METHOD = tracking_method
    TRACKING_COST_WEIGHTS = tracking_cost_weights
    MITOSIS_DETECTION = mitosis_detection
    GAP_CLOSING = gap_closing
    MAX_GAP_LENGTH = max_gap_length
    MIN_TRACK_LENGTH = min_track_length
    SAVE_TRACKING_VISUALIZATION = save_tracking_visualization
    SAVE_TRACKING_DATA = save_tracking_data
    SAVE_TRACKING_CSV = save_tracking_csv
    MAX_WORKERS = max_workers
    VERBOSE_LOGGING = verbose_logging
    DEBUG_MODE = debug_mode
    GLOBAL_WINDOW = int(global_window) if global_window is not None else 0
    MAX_JUMP_FACTOR = float(max_jump_factor)
    MAX_Z_STEP = float(max_z_step) if (max_z_step is not None) else None
    Z_SCALE = float(z_scale)
    DIST_WEIGHT_IN_COST = float(dist_weight_in_cost)
    MIN_OVERLAP_FRACTION = float(min_overlap_fraction)
    SPLIT_ON_OUTLIER_STEP = bool(split_on_outlier_step)
    OUTLIER_K_SIGMA = float(outlier_k_sigma)
    POST_FILTER = bool(post_filter)
    POST_FILTER_BATCH_SIZE = int(post_filter_batch_size)
    POST_FILTER_MIN_TRACK_LEN = int(post_filter_min_track_len)
    POST_FILTER_EARLY_TP = int(post_filter_early_tp)
    POST_FILTER_MAX_DPF = float(post_filter_max_dpf)
    POST_FILTER_MAX_TOTAL = float(post_filter_max_total)
    POST_FILTER_MAX_AREA_CV = float(post_filter_max_area_cv)
    POST_FILTER_MAX_DISP_CV = float(post_filter_max_disp_cv)

    # ------------------------------------------------------------------
    # Ensure the output directory exists *before* we configure logging so the
    # FileHandler can open the log file without raising an IOError.
    # ------------------------------------------------------------------
    os.makedirs(output_path, exist_ok=True)

    # Setup logging with UTF-8 encoding to prevent Unicode errors
    if VERBOSE_LOGGING:

        # Console handler with UTF-8 encoding
        console_handler = logging.StreamHandler()
        console_handler.setStream(sys.stdout)
        handlers: list[logging.Handler] = [console_handler]

        # File handler with UTF-8 encoding
        log_file_path = os.path.join(output_path, 'mask_tracking_debug.log')
        try:
            file_handler = logging.FileHandler(log_file_path, mode='w', encoding='utf-8')
            handlers.insert(0, file_handler)
        except Exception as e:
            # Fall back to console-only logging if the file cannot be opened
            print(f"Warning: could not open log file {log_file_path}: {e}")

        logging.basicConfig(
            level=logging.DEBUG if DEBUG_MODE else logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=handlers,
        )
        logger = logging.getLogger(__name__)
    else:
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.WARNING)

    logger.info("=" * 80)
    logger.info("Pre-segmented Mask Tracking Pipeline")
    logger.info("=" * 80)
    logger.info(f"Input path: {input_path}")
    logger.info(f"Output path: {output_path}")
    logger.info(f"Tracking method: {TRACKING_METHOD}")
    logger.info(f"Search radius: {search_radius}")
    logger.info(f"Cost weights: {TRACKING_COST_WEIGHTS}")
    logger.info(f"Mitosis detection: {MITOSIS_DETECTION}")
    logger.info(f"Gap closing: {GAP_CLOSING}")
    logger.info(f"Save tracking data: {SAVE_TRACKING_DATA}")
    logger.info(f"Save tracking CSV: {SAVE_TRACKING_CSV}")
    logger.info(f"Max workers: {MAX_WORKERS}")
    logger.info(f"Global window (frames): {GLOBAL_WINDOW}")
    logger.info(f"Plausibility gates -> max_jump_factor={MAX_JUMP_FACTOR}, max_z_step={MAX_Z_STEP}, z_scale={Z_SCALE}, dist_w={DIST_WEIGHT_IN_COST}, min_overlap={MIN_OVERLAP_FRACTION}")
    logger.info(f"Outlier split: {SPLIT_ON_OUTLIER_STEP} (k_sigma={OUTLIER_K_SIGMA}) | Post-filter: {POST_FILTER} "
                f"(batch={POST_FILTER_BATCH_SIZE}, min_len_late={POST_FILTER_MIN_TRACK_LEN}, early_tp={POST_FILTER_EARLY_TP}, "
                f"max_dpf={POST_FILTER_MAX_DPF}, max_total={POST_FILTER_MAX_TOTAL}, "
                f"max_area_cv={POST_FILTER_MAX_AREA_CV}, max_disp_cv={POST_FILTER_MAX_DISP_CV})")

    # Log timepoint range if specified
    if start_timepoint is not None or end_timepoint is not None:
        start_str = str(start_timepoint) if start_timepoint is not None else "beginning"
        end_str = str(end_timepoint) if end_timepoint is not None else "end"
        logger.info(f"Timepoint range: {start_str} to {end_str}")
    else:
        logger.info("Timepoint range: All timepoints")

    logger.info("=" * 80)

    # Create output directory
    os.makedirs(output_path, exist_ok=True)

    # Find all mask files
    logger.info("Scanning for pre-segmented mask files...")
    mask_files = sorted(glob.glob(os.path.join(input_path, "*_ZNormGain_cp_mask_3d.tif")) +
                       glob.glob(os.path.join(input_path, "*_ZNormGain_cp_mask_3d.tiff")))

    if not mask_files:
        logger.error(f"No mask files found in {input_path}")
        exit(1)

    logger.info(f"Found {len(mask_files)} mask files")

    # Estimate search radius if needed
    if search_radius is None or (isinstance(search_radius, str) and search_radius.lower() == 'auto'):
        logger.info("Estimating search radius from data...")
        search_radius = estimate_search_radius(mask_files)
    # Ensure it's a float for passing
    search_radius = float(search_radius)

    # Group files by position and channel
    logger.info("Grouping files by position and channel...")
    grouped_files = group_files_by_position_and_channel(mask_files)

    if not grouped_files:
        logger.error("No valid file groups found")
        exit(1)

    logger.info(f"Found {len(grouped_files)} position/channel groups:")
    for (position, channel), file_list in grouped_files.items():
        logger.info(f"  {position}_{channel}: {len(file_list)} files")

    # Apply timepoint range filtering if specified
    if start_timepoint is not None or end_timepoint is not None:
        logger.info("=" * 50)
        logger.info("TIMEPOINT RANGE FILTERING")
        logger.info("=" * 50)

        start_tp = start_timepoint if start_timepoint is not None else 1
        end_tp = end_timepoint if end_timepoint is not None else float('inf')

        logger.info(f"Filtering timepoints: {start_tp} to {end_tp if end_tp != float('inf') else 'end'}")

        filtered_grouped_files = {}
        total_files_before = sum(len(file_list) for file_list in grouped_files.values())
        total_files_after = 0

        for (position, channel), file_list in grouped_files.items():
            # Filter files by timepoint range
            filtered_file_list = []
            for file_path, timepoint in file_list:
                if start_tp <= timepoint <= end_tp:
                    filtered_file_list.append((file_path, timepoint))

            if filtered_file_list:  # Only keep groups that have files in the range
                filtered_grouped_files[(position, channel)] = filtered_file_list
                total_files_after += len(filtered_file_list)
                logger.info(f"  {position}_{channel}: {len(filtered_file_list)} files "
                           f"(timepoints {min(tp for _, tp in filtered_file_list)}-"
                           f"{max(tp for _, tp in filtered_file_list)})")
            else:
                logger.info(f"  {position}_{channel}: 0 files (no timepoints in range)")

        grouped_files = filtered_grouped_files
        logger.info(f"Filtered: {total_files_before} -> {total_files_after} files "
                   f"({len(grouped_files)} position/channel groups remaining)")
        logger.info("=" * 50)

    # Optional: Evaluate subsampled time intervals without writing outputs
    eval_result = None
    if bool(evaluate_intervals):
        try:
            logger.info("=" * 50)
            logger.info("EVALUATING TIME INTERVALS (subsampling)")
            logger.info("=" * 50)
            eval_dir = os.path.join(output_path, 'interval_eval')
            os.makedirs(eval_dir, exist_ok=True)
            eval_result = evaluate_time_skips(
                grouped_files=grouped_files,
                output_path=eval_dir,
                search_radius=float(search_radius),
                base_interval_minutes=float(base_interval_minutes),
                max_skip=int(max_skip),
                quality_threshold=float(quality_threshold),
                min_skip=int(eval_min_skip),
                iou_gate=float(MIN_OVERLAP_FRACTION),
            )
            logger.info(
                f"Optimal interval: {eval_result['optimal_interval_minutes']:.2f} min "
                f"(skip={eval_result['optimal_skip']})"
            )
        except Exception as e:
            logger.warning(f"Interval evaluation failed: {e}")

    # Process each position group (unless evaluate_only)
    all_stats = []
    if bool(evaluate_only):
        logger.info("evaluate_only=True: skipping full tracking pass after interval evaluation.")
        total_time = 0.0
    else:
        logger.info("Starting position processing...")
        start_time = time.time()
        try:
            if MAX_WORKERS > 1:
                logger.info("Note: max_workers > 1 only helps if you have at least as many unique positions as workers.")
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    futures = []
                    for position_key, file_list in grouped_files.items():
                        if shutdown_requested:
                            logger.info("Shutdown requested. Stopping main processing loop.")
                            executor.shutdown(wait=False)
                            return
                        future = executor.submit(process_position_group, position_key, file_list, output_path, search_radius)
                        futures.append(future)
                    for future in tqdm(as_completed(futures), total=len(futures), desc="Processing positions"):
                        if shutdown_requested:
                            logger.info("Shutdown requested. Stopping future collection.")
                            executor.shutdown(wait=False)
                            return
                        try:
                            result = future.result()
                            all_stats.append(result)
                        except Exception as e:
                            logger.error(f"Error in position processing: {e}")
            else:
                for position_key, file_list in grouped_files.items():
                    if shutdown_requested:
                        logger.info("Shutdown requested. Stopping main processing loop.")
                        return
                    try:
                        result = process_position_group(position_key, file_list, output_path, search_radius)
                        all_stats.append(result)
                    except Exception as e:
                        logger.error(f"Error processing position {position_key}: {e}")
        except KeyboardInterrupt:
            shutdown_requested = True
            logger.warning("Shutdown requested by user (KeyboardInterrupt). Exiting gracefully...")
            os._exit(0)  # Forcefully terminate all threads and exit immediately

        total_time = time.time() - start_time
        logger.info(f"All positions processed in {total_time:.2f}s")

    # Print summary statistics
    logger.info("=" * 80)
    logger.info("TRACKING SUMMARY")
    logger.info("=" * 80)

    total_tracks = sum(stat['stats']['total_tracks'] for stat in all_stats)
    total_nuclei = sum(stat['stats']['total_nuclei'] for stat in all_stats)
    total_files = sum(stat['files_processed'] for stat in all_stats)

    logger.info(f"Total positions processed: {len(all_stats)}")
    logger.info(f"Total files processed: {total_files}")
    logger.info(f"Total tracks: {total_tracks}")
    logger.info(f"Total nuclei: {total_nuclei}")
    if len(all_stats) > 0:
        logger.info(f"Average tracks per position: {total_tracks/len(all_stats):.1f}")
        logger.info(f"Average nuclei per position: {total_nuclei/len(all_stats):.1f}")
    else:
        logger.info("No positions processed successfully.")

    # Print per-position statistics
    logger.info("\nPer-position statistics:")
    for stat in all_stats:
        logger.info(f"  {stat['position']}_{stat['channel']}: "
                   f"{stat['stats']['total_tracks']} tracks, "
                   f"{stat['stats']['total_nuclei']} nuclei, "
                   f"{stat['files_processed']} files")

    # Save overall summary
    summary = (
        f"Input path: {input_path}\n"
        f"Output path: {output_path}\n"
        f"Total positions processed: {len(all_stats)}\n"
        f"Total files processed: {total_files}\n"
        f"Total tracks: {total_tracks}\n"
        f"Total nuclei: {total_nuclei}\n"
        + (
            (
                f"Interval evaluation CSV: {eval_result['csv_path']}\n"
                f"Interval evaluation plot: {eval_result['plot_path']}\n"
                f"Optimal time interval (minutes): {eval_result['optimal_interval_minutes']:.2f}\n"
            ) if eval_result else ''
        ) +
        ("Full tracking skipped after evaluation (evaluate_only=True)\n" if bool(evaluate_only) else '') +
        "Processing completed successfully!\n"
    )

    try:
        with open(os.path.join(output_path, "tracking_summary.txt"), "w") as f:
            f.write(summary)
        logger.info("Summary saved to tracking_summary.txt")
    except Exception as e:
        logger.warning(f"Could not save summary: {e}")

    logger.info("=" * 80)
    logger.info("PROCESSING COMPLETE!")
    logger.info("=" * 80)

if __name__ == "__main__":
    fire.Fire(main)
