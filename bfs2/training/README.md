# Cellpose fine-tuning & evaluation (`bfs train` + `scripts/eval_models.py`)

Fine-tune a Cellpose model from BFS 3D masks, then evaluate it on whole 3D stacks
(`do_3D`) with per-nucleus IoU/CNR. Every run records a `training_command.txt` /
`eval_command.txt` recipe so it can be rerun to verify correctness.

## Folder structure

BFS stores images and ground-truth masks in **separate trees**:

```
<project>/preprocessed/<variant>/<scene>/<scene>_C<n>_T0001.tif          # images
<project>/segmented/<variant>_3d_flows/<scene>/<scene>_C<n>_T0001_cp_masks.tif   # GT masks
```

Pass the image tree to `--dataset-dirs` and the mask tree to `--masks-dir`; images and
masks are paired by the matching scene subpath + stem. (If images and masks are
co-located in one folder, omit `--masks-dir`.)

## Fine-tune

Single model:

```bash
bfs train \
  --dataset-dirs "<project>/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop" \
  --masks-dir    "<project>/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows" \
  --mask-suffix "_cp_masks.tif" --channel 1 --compartment nuclei \
  --base-model cpsam --model-name H2B_3D_cpsam --anisotropy 1 \
  --n-epochs 200 --eval-mode both \
  --eval-gpu-devices "0,1" --output-dir <out> --gpu
```

Compare several base models on one shared training set (writes `model_sweep_results.csv`
+ `loss_curve_comparison.png`; each `model_<name>/` gets its own `training_command.txt`):

```bash
bfs train ... --base-models "cpsam,cpsam_v2,cpdino,cpdino-vitb" --eval-gpu-devices "0,1"
```

Key flags: `--eval-mode {slice,volume,both}`, `--eval-max-slices`/`--eval-max-volumes`
(cap eval cost), `--eval-batch-size`, `--batch-size` (training, GPU-utilization lever),
`--voxel-z-um` (0 = auto-detect from `processing_parameters.csv` for the µm depth axis),
`--save-eval-masks`/`--save-iou-masks`/`--save-cnr-masks` (per-object napari masks).

## Evaluate trained models on whole stacks (head-to-head)

`scripts/eval_models.py` runs each model on each image variant (condition) against shared
GT masks, writing per-object IoU/CNR + instance / IoU-encoded / CNR-encoded masks and a
`head_to_head_summary.csv`. This is the BFS-paper raw-vs-preprocessed comparison — same
GT masks, only `--conditions` changes the images:

```bash
python scripts/eval_models.py \
  --models "cpdino=<out>/H2B_3D_compare_models/model_cpdino/models/models/H2B_3D_compare_cpdino" \
  --conditions "raw=<project>/preprocessed/Raw_Crop,preprocessed=<project>/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop" \
  --masks-dir  "<project>/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows" \
  --output-dir <project>/.../eval_cpdino_raw_vs_preprocessed \
  --channel 1 --mask-suffix _cp_masks.tif --anisotropy 1 \
  --eval-batch-size 64 --eval-gpu-devices 0,1
```

Outputs per `(<condition>/model_<name>)`: `eval_masks/` (predicted instance masks,
`_cp_masks.tif`, BFS-named for napari), `iou_masks/` + `cnr_masks/` (per-object IoU/CNR,
NaN background), `volumetric_object_eval.csv` (per-nucleus), `eval_metrics.{png,csv}`,
`accuracy_vs_{zcentroid,cnr}.{png,csv}`. The exact invocation is saved to
`<output-dir>/eval_command.txt`.

Load each model's `iou_masks` (and `cnr_masks`) over the source images in napari to
compare per-object accuracy/contrast side by side.

## Windows + Blackwell note

Training/eval initialize PyTorch's cuBLAS before CuPy is imported (and run eval in
CuPy-free subprocesses) to avoid the Windows + Blackwell `CUBLAS_STATUS_NOT_INITIALIZED`
conflict. To stop a run, kill the **Windows** `python.exe` processes (WSL `pkill` does not
reach them), e.g. PowerShell `Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
Where-Object { $_.CommandLine -match 'eval_worker|eval_models|bfs2.cli' } | Stop-Process -Force`.
