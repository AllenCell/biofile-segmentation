# Running this analysis on a new dataset

Everything here was produced by the scripts in this folder. This is the order to
run them in, what each one needs, and the mistakes that cost the most time the
first time round.

Run all of these with the **Windows** Python that has the BFS environment, e.g.

```
set PY=C:\dev\BFS2_2.30.1_3.13\BFS\.venv\Scripts\python.exe
set BFS=C:\dev\BFS2_main_source\BFS
```

Paths below use `PROJECT` for the project root (the folder containing
`preprocessed\`, `segmented\` and `configs\`).

---

## 0. What the project must already contain

| Needed | Where |
|---|---|
| the four preprocessing variants | `PROJECT\preprocessed\{Raw_Crop, BROffsetCorrected_Crop, BROffsetCorrected_AttenuationCorrected_Crop, BROffsetCorrected_AttenuationCorrected_Denoised_Crop}` |
| reference masks | `PROJECT\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\<stack>\<stack>_C0_T0001_cp_masks.tif` |
| fine-tuned models | wherever training wrote them |
| voxel size | `PROJECT\configs\processing_parameters.csv` (`voxel_z_um`) |

**Channel suffix depends on the compartment.** Cell/membrane (CAAX) uses `_C0_`,
nuclei (H2B) uses `_C1_`. Every script takes `--mask-suffix` / `--image-suffix`;
getting these wrong is the single most common way to get an empty run.

---

## 1. Evaluate the models (produces everything else's input)

```
%PY% %BFS%\scripts\eval_models.py ^
  --models "cpsam=PATH\to\model,cpsam_v2=PATH,cpdino-vitb=PATH" ^
  --conditions "raw=PROJECT\preprocessed\Raw_Crop,preprocessed=PROJECT\preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop" ^
  --masks-dir "REFERENCE_MASKS" ^
  --output-dir "PROJECT\Training\eval_out" ^
  --channel 0 --mask-suffix _C0_T0001_cp_masks.tif --compartment cell ^
  --nuclei-suffix _C1_T0001.tif --cell-suffix _C0_T0001.tif ^
  --anisotropy 1 --eval-batch-size 64 --eval-gpu-devices 0,1 --eval-max-volumes 0 ^
  --min-pred-size 2000 --eval-min-bin-n 30 --cnr-bin-width 0.5 --intrinsic-cnr-from raw
```

- `--min-pred-size` must match the project's own `seg_cell_min_size` /
  `seg_nuclei_min_size` (2000 for cells, 100 for nuclei here). The reference
  masks were filtered with it, so scoring unfiltered predictions counts every
  sub-threshold speck as a false positive and understates AP by ~0.15.
- `--intrinsic-cnr-from raw` measures each object's contrast on the **raw**
  image for every condition, so the CNR axis means the same thing in all of
  them. Without it the comparison is circular.
- **Reruns are cheap.** Saved masks are reused when the recorded fingerprint
  matches, so changing a scoring option re-scores without re-inferring. Changing
  the ground truth also only re-scores. `--force` recomputes everything.
- Nuclei: `--channel 1 --compartment nuclei --mask-suffix _cp_masks.tif
  --min-pred-size 100`.

### Choosing the reference masks

Use the **best available** segmentation, not the oldest. Scoring against a
superseded model measures agreement with that model: on this dataset, replacing
a year-old reference tripled the measured preprocessing benefit (+0.035 → +0.103
AP). If you generate a reference from one of the fine-tuned models, **exclude
that model** from `--models` — it would be scored against itself.

---

## 2. Comparison figures

```
%PY% %BFS%\scripts\plot_eval_comparison.py ^
  --arms "high=EVAL_DIR_HIGH,low=EVAL_DIR_LOW" ^
  --out-dir "FIGURES" --depth-bands 0,30,60,90,130 --cnr-bin-width 0.5 --min-bin-n 30 ^
  --cnr-column local_cnr
```

One arm is fine: `--arms "high=EVAL_DIR"`.

- `--cnr-column` picks `intrinsic_cnr` (whole-volume background) or `local_cnr`
  (background from the planes each object occupies). Run both; they answer
  slightly different questions and the difference is worth seeing.
- **The unstratified CNR panels are valid within one laser power only.** Across
  powers they are confounded: eight times more light means a cell must be about
  twice as deep to reach the same CNR, so at every x position you are comparing
  a deep population against a shallow one. Use the `*_depth_matched.png` panels
  or the `zcentroid_*` ones for any cross-power statement.

---

## 3. Depth diagnostics

```
%PY% %BFS%\scripts\plot_depth_diagnostics.py ^
  --arm "high=EVAL_DIR|PROJECT" --arm "low=EVAL_DIR_LOW|PROJECT_LOW" ^
  --models cpsam,cpsam_v2,cpdino-vitb --jobs 12 ^
  --out-dir "FIGURES" --min-bin-n 30 --z-ref-um 15
```

- The arm separator is `|`, **not** `:` — a Windows drive letter contains a
  colon, and splitting on it silently produces an empty run.
- The camera pedestal is measured per stack and per condition by default. Only
  pass `--camera-offset` to pin a known value; a wrong constant props the raw
  curve up at exactly the depths the figure is about.

---

## 4. Radial photometry and intensity distributions

```
%PY% %BFS%\scripts\plot_radial_attenuation.py ^
  --arm "high=EVAL_DIR|PROJECT" --out-dir "FIGURES" --jobs 12 --depth-bands 20,50,80,110

%PY% %BFS%\scripts\plot_intensity_histograms.py ^
  --arm "high=PROJECT" --out-dir "FIGURES" --jobs 12 --depth-bands 0,40,80,120,160 ^
  --signal-percentile 99
```

- `--signal-percentile 99` summarises each object by a high percentile of its own
  voxels. For a **membrane** marker most in-mask voxels are signal-free interior,
  so a mean describes cytoplasm rather than membrane. It is equally valid for a
  filled marker, where the percentile simply lands inside a bright nucleus.
- Slab width 40 µm is one attenuation half-depth at 488 nm here. Change it with
  `--depth-bands` if the half-depth differs.
- `--class-csv predictions.csv` trellises by predicted class, so a depth effect
  is not compared against a cell-cycle effect. Matters most for a DNA marker.

---

## 5. Feature extraction for the ablation

```
%PY% %BFS%\scripts\extract_features_all_conditions.py ^
  "PROJECT" "OUT\features_ablation" "" "PARAMS_PROJECT"
```

Writes one feature table per preprocessing variant, all from the same reference
masks. The fourth argument takes the parameter file from a **different** project,
which is what you want when one classifier is applied across datasets: the
features must match the project the model was trained on.

- Both compartments and both channels are measured in every project, so the
  column sets match across datasets.
- **Check the GPU is otherwise idle.** `MeasureObjectSizeShape`'s 3D GPU path
  runs out of memory on large volumes (issue #654) and falls back to CPU at
  ~10-19 min per scene. Under memory pressure it has also dropped scenes while
  still reporting success, so **verify `Combined N scene(s)` equals the number of
  stacks** before using the output.
- Granularity and radial-distribution are disabled: at 96 s and 30 s per scene
  against ~1 s for everything else, they were 70% of the runtime. Re-enable them
  in the script if feature importance says they matter.
- Expect ~20-30 min per variant for 25 stacks with the current family set.

## 6. Classifier ablation (needs one classifier per variant)

```
%PY% %BFS%\scripts\classifier_ablation.py ^
  --project-root "PROJECT" --labels labels.csv ^
  --models "raw=raw.pkl,BR_only=br.pkl,BR_atten=atten.pkl,BR_atten_denoise=denoised.pkl" ^
  --out-dir "FIGURES" --compartment nuclei ^
  --class-groups "mitotic=prophase,prometaphase,metaphase,anaphase,telophase"
```

- **One classifier per variant, all trained on the same labels.** A single model
  applied to every variant measures domain shift instead — a real result, but not
  evidence that one input is more classifiable.
- All four must be fitted on the **same feature set**; the script refuses to run
  otherwise, because a model with different features scores differently for that
  reason as much as for its input.
- Splits are by stack, never by object. `--test-slab` restricts the test set to
  one depth band to test depth transfer directly.
- Individual mitotic phases are each well under 1% of objects, so pool them for
  the depth-stratified figure and report per-phase numbers pooled over depth.
  The run prints a per-class census before fitting — read it first.

---

## Things that cost time the first time

1. **Empty output, exit code 0.** Usually a wrong suffix or a `:` arm
   separator. Every script now fails loudly instead, but check the object counts
   it prints before trusting a figure.
2. **A CNR axis compared across laser powers.** Confounded by depth; see §2.
3. **A narrow intensity distribution read as stability.** At depth it is signal
   collapse — cells converging on a common low value as they disappear into the
   noise floor.
4. **Denoised volumes used for photometry.** The uint16 recast clips the
   brightest objects (25% of surface cells here), and denoising is nonlinear.
   Measure intensity on `BROffsetCorrected_Crop`; segment on the denoised volume.
5. **Two runs writing to one output tree.** They will overwrite each other's
   masks. One run per output directory.
6. **Parallel feature extraction exhausting GPU memory.** Three jobs over two
   48 GB cards silently dropped 12 of 25 scenes and still exited 0, and the CPU
   fallback emits a different column set (976 vs 712). Run large-volume projects
   one at a time and check the combined scene count.
