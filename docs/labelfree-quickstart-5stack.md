# Quickstart (Windows): 5-stack label-free training from issue #69 (`3500008771`)

A minimal, copy‑paste walkthrough for a **native Windows workstation** (PowerShell) that takes **one
GitHub issue** all the way to **fine‑tuned nuclei + cell label‑free models**, deliberately scoped
small for a fast validation pass:

- **5 stacks** (the first 5 imaging positions of barcode `3500008771`),
- **5 epochs** each,
- **both compartments** (`nuclei` + `cell`),
- run **across both GPUs** — with a **single‑GPU** recipe alongside.

> **Run this in PowerShell on the Windows workstation** on the Allen network (`\\allen` mapped, GPU,
> FMS reachable) — **not** in WSL/Linux (no FMS DNS, no `\\allen`) and **not** in the cloud. Every
> command below is Windows PowerShell. (A WSL/Linux equivalent is in the
> [full runbook](labelfree-from-issues-runbook.md).)

For the full, all‑plates version and the deeper "why", see the
[Issues → Plates → Label‑free Model runbook](labelfree-from-issues-runbook.md).

---

## Prefer clickable? Numbered `.bat` files

If you'd rather not touch PowerShell, double‑clickable batch files wrap this whole flow. They ship
as package data, so a plain `pip install bfs2` has them too — run **`bfs tools-path`** to print the
directory. Windows and Linux/macOS wrappers live in separate platform directories
(`bfs tools-path --platform linux` for the `.sh` equivalents — same steps, `/allen` paths, `chmod +x`
then run); the installer copies the ones for *your* platform to `<install>\BFS\scripts\` for
double‑clicking. Each also writes a per‑barcode
`<barcode>.channel_map.csv` (`index,name,role`) so you can double‑check the channel name resolution
against the raw files. Edit the paths at the top of each if your layout differs:

| File | What it does |
|---|---|
| **`0_configure.bat`** | Run once per workstation (and again after installing a new BFS version): prompts for the BFS install folder and saves it as `BFS_INSTALL_PATH`, which every numbered script reads. |
| **`1_install_aicsfiles.bat`** | One‑time: installs the internal `aicsfiles` FMS client into the 2.26.1 installer venv (Step 0). |
| **`2_build_filelists_from_issues.bat`** | **Prompts** for: which issues (`69-76` range, `69,71,74` list, `69-76,!70` exclusions, a barcode, or blank = all `dataset` issues); the **tuned** base `processing_parameters.csv`; and **stacks per plate** (blank = all, or e.g. `5`). Queries FMS per barcode and writes each dataset as a **BFS‑GUI‑style project** under `<output-root>\<barcode>\` — `configs\processing_parameters.csv` + `paths_csv\file_list.csv` (plus `windows\`/`linux\`/`beaker\` path variants) — so it opens directly in the BFS app for tuning. Works with **any** output folder you choose (nothing is path‑specific; bats 3/4/5 default to wherever you last built). The base CSV supplies the non‑channel defaults; **channel names + indices are always looked up per barcode from FMS** (the plates' layouts differ), so a blank‑channel template works too. `channels_to_process` is set to `fl+bf` (all fluorescent + brightfield); the **black‑reference / z‑attenuation / denoise** steps are auto‑set to the **FL channels only** (their GUI checkboxes). Prompts for a GitHub SSO token if `GITHUB_TOKEN` isn't set, and offers to **save it to your Windows user environment** (`setx`) so you only enter it once. |
| **`3_batch_process.bat`** | After you've tuned/checked each plate's params in the GUI: **prompts** for which plates (barcodes, or all) and stacks per plate, then runs headless `bfs batch` over each with its own tuned params + filelist. |
| **`4_train_labelfree.bat`** | Headless label‑free training (nuclei + cell) over every **processed** project under `project\`. Defaults to 30 epochs / both GPUs (edit N_EPOCHS for a quick 5-epoch smoke test); edit `N_EPOCHS`, `GPU_DEVICES`, `SCOPE` at the top. |
| **`5_process_and_train.bat`** | **All‑in‑one**: prompts for barcodes, stacks, and eval split, runs `bfs batch`, then **auto‑kicks off** fine‑tuning once processing finishes. Always writes the training **recipe** (`recipe.md`/`run.sh`) and the **training report** (`model_selection.csv` + per‑candidate metrics + the seg‑eval comparison to the FL segmentation ground truth). |
| **`6_cnr_report.bat`** | **Cross‑batch QC** (run after processing): compares **FL‑channel CNR** and **brightfield intensity percentile ranges** across the preprocessing steps (raw → black‑ref → attenuation → denoise) and across plates. Writes `cnr_report.csv` + `cnr_report_summary.csv` and **flags whether batch normalization is needed** — so you can apply a uniform denoise normalization and keep the intensity range into training consistent (avoids degrading the models). |
| **`8_compare_gui_headless.bat`** | **Parity check** — point it at a GUI‑processed project root and this headless (bat 3/5) root; per step/scene/channel it reports image diffs (max/mean abs, MSE, Pearson) **and** compares the ProcessingLogs (normalized), confirming both modes produce identical outputs. (GUI and `bfs batch` share `bfs2.api`, so logs match except timestamps/ids/paths.) |
| **`7_batch_norm.bat`** | **Per‑plate denoise batch normalization.** From each plate's denoise output it computes, per FL channel, `out_min = P1 above the mode`, `out_max = P99 × (1 + headroom)` (prompted; **20%** default — leaves range above P99 for mitotic DNA so its predicted probability stays above interphase), and `raw_max = P99.9` of the pre‑denoise step. Saves **both configs per plate for comparison** — `processing_parameters_no_batch_norm.csv` (the untouched baseline) and `processing_parameters_batch_norm.csv` (with the `const_ch{ch}_*` values + `denoise_method=Constant Rescaling`) — and points the canonical `processing_parameters.csv` at the batch‑norm version so a denoise **re‑run** lands every plate in a consistent range; brightfield is report‑only. Emits an auditable `batch_norm_report.csv` and a `batch_norm_zscore.csv` (cross‑plate CV — run before/after to confirm the variance dropped). Flow: process → 7 → re‑run denoise. |
| **`9_align_channels.bat`** | **Camera/channel alignment** for label‑free training. Per barcode it registers every channel onto the reference camera from the bead calibration image (affine), saves `configs\channel_alignment.json`/`.csv` plus bead QC, and applies the transform to the denoised TIFFs. Run after processing (3/5) and before 4. |
| **`clear_github_token.bat`** | Removes the `GITHUB_TOKEN` that bat 2 offered to save to your Windows user environment. |

Order: run **0** and **1** once, **2** to build the per‑dataset files, **tune + check each plate in the GUI**,
then either **3** (process) → **4** (train), or **5** to do both in one shot. The manual PowerShell
steps below are the same thing spelled out, and are the better reference for a **single barcode**
(issue #69).

---

## Step 0 — one Windows env that does everything

You will use the **installer deployment's** Python venv (BFS **2.26.1**) for *everything* — the FMS
query, `bfs batch`, and training. It already has the `bfs` engine, the model zoo, and a base params
CSV; the only thing it's missing is the internal **`aicsfiles`** client for the FMS query, which you
install once from the copy already on your C: drive.

Open **PowerShell** and set the paths:

```powershell
$BFS = "C:\dev\BFS2_2.26.1_3.14\BFS"             # the 2.26.1 installer: engine + zoo + params + project
$PY  = "$BFS\.venv\Scripts\python.exe"           # the 2.26.1 Python
$env:Path = "$BFS\.venv\Scripts;" + $env:Path    # so `bfs` on this session = the 2.26.1 one
```

**One‑time only** — install `aicsfiles` into that venv so the FMS query works, and verify:

```powershell
& $PY -m pip install -e C:\dev\aicsfiles-python\aicsfiles-python
& $PY -c "import aicsfiles; print('aicsfiles OK')"
bfs version
```

(If `pip install` complains about a dependency, re‑run it with `--no-build-isolation`, or ask —
`aicsfiles`'s runtime deps are public.)

**Prerequisites (once):** log in to LabKey in a browser (`http://aics/labkey`) so `fms.find()` is
authorized, and make sure `\\allen` is mapped. Confirm `$BFS\configs\processing_parameters.csv` is
genuinely tuned (crop on, `anisotropy_ratio` ≈ 3.09), not the stock template.

> **PowerShell copy‑paste tips:** each multi‑line command below uses a backtick `` ` `` at the end of
> a line to continue it — make sure there's **no space after the backtick**. Any argument that
> contains a comma is **quoted** (e.g. `"nd2,czi"`), because an unquoted comma makes a PowerShell
> array. If you prefer, paste each command as a single long line (delete the backticks and newlines).

---

## Step 1 — preview the positions (writes nothing)

Confirm FMS returns a sane position count before spending a real query:

```powershell
& $PY -m bfs2.tools.fms_barcode_filelist `
    --barcode 3500008771 `
    --br-path '\\allen\programs\allencell\data\proj0\74a\cf7\11a\7d0\32d\a98\741\eeb\b60\2c5\29\br_20260428.nd2' `
    --br-fms-id 292c5b60eeb741a9832d7d011acf774a `
    --file-type "nd2,czi" --dry-run-count
```

Expect a non‑zero count and sample `\\allen\…` ND2 paths. (0 or a wildly wrong number = a barcode
typo or an FMS/login problem — stop and fix before continuing.)

---

## Step 2 — build the filelist + per-barcode params (first 5 stacks only)

`--select-first 5` marks only the first 5 positions `selected=True`, so `bfs batch` processes exactly
those 5. `--base-params` remaps the tuned CSV's channel indices to **this** plate's layout
(`Dummy,TL,488,640` → nuclei=3, cyto=2, bf=1/TL, `Dummy` dropped) and writes a per‑barcode params CSV.

```powershell
& $PY -m bfs2.tools.fms_barcode_filelist `
    --barcode 3500008771 `
    --br-path '\\allen\programs\allencell\data\proj0\74a\cf7\11a\7d0\32d\a98\741\eeb\b60\2c5\29\br_20260428.nd2' `
    --br-fms-id 292c5b60eeb741a9832d7d011acf774a `
    --file-type "nd2,czi" `
    --variants "windows,linux,beaker" `
    --select-first 5 `
    --base-params "$BFS\configs\processing_parameters.csv" `
    --output-dir "$BFS\project\3500008771"
```

Writes:
- `$BFS\project\3500008771\{windows,linux,beaker}\3500008771.csv` — the filelist (first 5 rows `selected=True`).
- `$BFS\project\3500008771\3500008771.processing_parameters.csv` — **feed this to `bfs`, not the base CSV.**

> On Windows use the **`windows\`** filelist (`\\allen\…`) in the next steps.

---

## Step 3 — validate against the real file metadata (always)

```powershell
bfs tune analyze "$BFS\project\3500008771\3500008771.processing_parameters.csv" `
    --dataset-csv "$BFS\project\3500008771\windows\3500008771.csv" `
    --stages "preprocess,segment,features,track,postprocess"
```

Fix every ❌ ERROR (channel index out of range, missing headless param) and re‑run until clean.
An `anisotropy_ratio ≈ 3.09` **WARN** is expected for these plates — not an error.

---

## Step 4 — process the 5 stacks (`bfs batch`, GPU)

```powershell
bfs batch "$BFS\project\3500008771\3500008771.processing_parameters.csv" `
    "$BFS\project\3500008771\windows\3500008771.csv" `
    --stages "preprocess,segment,features,track,postprocess" `
    --output-dir "$BFS\project\3500008771" --gpu
```

Auto‑computes each position's 3D crop and writes the provenance training needs
(`configs\detected_crops.csv`, `3500008771.processed.csv`). Then place the per‑barcode params where
training reads it:

```powershell
Copy-Item "$BFS\project\3500008771\3500008771.processing_parameters.csv" `
          "$BFS\project\3500008771\configs\processing_parameters.csv"
```

---

## Step 5 — fine-tune nuclei + cell (5 epochs)

Both recipes train **both compartments** from the known‑best `Nikon_40x_WI_case1` base checkpoints,
for **5 epochs**, on the **5 processed stacks** (held‑out split of 0.2 → 4 train / 1 validate, so the
ranking metrics aren't `None`).

### 5a — Across both GPUs (dual-GPU workstation)

`--gpu-devices "0,1"` round‑robins the candidates across the two GPUs, so **nuclei trains on GPU 0
and cell trains on GPU 1 in parallel**:

```powershell
$ZOO = "$BFS\models\labelfree"
& $PY -m bfs2.tools.labelfree_train `
    --projects "3500008771=$BFS\project\3500008771" `
    --init-nuclei "$ZOO\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" `
    --init-cell   "$ZOO\Nikon_40x_WI_case1\cell\epoch_707.ckpt" `
    --compartments "nuclei,cell" --scope per-barcode `
    --n-epochs 5 --test-split 0.2 `
    --output-dir "$BFS\training" --gpu-devices "0,1" `
    --params-csv "$BFS\project\3500008771\3500008771.processing_parameters.csv"
```

### 5b — Single-GPU workstation

Identical, but pin to one GPU — the two compartments train **sequentially** on GPU 0:

```powershell
$ZOO = "$BFS\models\labelfree"
& $PY -m bfs2.tools.labelfree_train `
    --projects "3500008771=$BFS\project\3500008771" `
    --init-nuclei "$ZOO\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" `
    --init-cell   "$ZOO\Nikon_40x_WI_case1\cell\epoch_707.ckpt" `
    --compartments "nuclei,cell" --scope per-barcode `
    --n-epochs 5 --test-split 0.2 `
    --output-dir "$BFS\training" --gpu-devices 0 `
    --params-csv "$BFS\project\3500008771\3500008771.processing_parameters.csv"
```

> Add `--dry-run` to either to print the exact `bfs train_labelfree` commands without running them.
> Add `--no-seg-eval` to skip the segmentation‑eval bundle for a faster ranking‑only pass.

---

## Step 6 — read the results

Each run writes, per compartment, under `$BFS\training\training\<model_name>_selection\`:

- `model_selection.csv` — the ranking (psnr / pearson / ssim / mse / nrmse / mae; tie‑break SSIM→MSE).
- Per candidate: `recipe.md` + `run.sh` (the exact `bfs train_labelfree` command that reproduces it),
  `training_report.*`, `loss_curve.png`, `z_profile.*`, and the seg‑eval 3Ds.
- The winning candidate drops in as `model.ckpt` + `config.yaml` for the label‑free inference path.

At 5 epochs on 5 stacks the numbers won't be production‑quality — this run's job is to prove the
**pipeline** (FMS → filelist → params remap → batch → both‑compartment training → ranked output)
works end‑to‑end. When it does, scale up per the
[full runbook](labelfree-from-issues-runbook.md#8-fan-out-then-pool): drop `--select-first`, raise
`--n-epochs` to 50, add the case2/case3 base checkpoints to let the ranking pick the winner, process
the rest of the plates, and finish with a `--scope pooled` model across all of them.

---

## What "5 stacks" and "both GPUs" mean here

- **5 stacks** is enforced at *filelist build* (`--select-first 5`), not in the trainer — the trainer
  always uses whatever the project has. So the 5 selected positions are the only ones `bfs batch`
  processes, and therefore the only volumes training sees.
- **`--test-split 0.2`** holds out 1 of the 5 as the ranking/validation volume (4 train, 1 test). With
  very few stacks you must keep the split high enough to yield ≥ 1 held‑out volume, or the metrics
  come back `None`.
- **Both GPUs** = `--gpu-devices "0,1"`: the trainer round‑robins *candidates* across the listed GPUs.
  Two candidates here (one nuclei + one cell) → one per GPU, in parallel. Listing more base
  checkpoints would fan more candidates across the same two GPUs.

---

## One-shot script (dual-GPU) — save as `run_5stack.ps1` and run it

```powershell
# run_5stack.ps1  —  issue #69 (3500008771): 5 stacks, 5 epochs, nuclei+cell, both GPUs
$ErrorActionPreference = 'Stop'   # stops on PS cmdlet errors; native exit codes still need explicit $LASTEXITCODE checks
$BFS = "C:\dev\BFS2_2.26.1_3.14\BFS"
$PY  = "$BFS\.venv\Scripts\python.exe"
$env:Path = "$BFS\.venv\Scripts;" + $env:Path
$BC   = "3500008771"
$BR   = '\\allen\programs\allencell\data\proj0\74a\cf7\11a\7d0\32d\a98\741\eeb\b60\2c5\29\br_20260428.nd2'
$BRID = "292c5b60eeb741a9832d7d011acf774a"
$ZOO  = "$BFS\models\labelfree"
$PROJ = "$BFS\project\$BC"

# 1. filelist + per-barcode params (first 5 stacks)
& $PY -m bfs2.tools.fms_barcode_filelist --barcode $BC --br-path $BR --br-fms-id $BRID `
    --file-type "nd2,czi" --variants "windows,linux,beaker" --select-first 5 `
    --base-params "$BFS\configs\processing_parameters.csv" --output-dir $PROJ
if ($LASTEXITCODE -ne 0) { throw "filelist build failed (exit $LASTEXITCODE)" }

# 2. validate
bfs tune analyze "$PROJ\$BC.processing_parameters.csv" --dataset-csv "$PROJ\windows\$BC.csv" `
    --stages "preprocess,segment,features,track,postprocess"
if ($LASTEXITCODE -ne 0) { throw "validation failed (exit $LASTEXITCODE) — fix params and re-run" }

# 3. process the 5 stacks
bfs batch "$PROJ\$BC.processing_parameters.csv" "$PROJ\windows\$BC.csv" `
    --stages "preprocess,segment,features,track,postprocess" --output-dir $PROJ --gpu
if ($LASTEXITCODE -ne 0) { throw "bfs batch failed (exit $LASTEXITCODE)" }
Copy-Item "$PROJ\$BC.processing_parameters.csv" "$PROJ\configs\processing_parameters.csv"

# 4. train nuclei + cell, 5 epochs, both GPUs
& $PY -m bfs2.tools.labelfree_train --projects "$BC=$PROJ" `
    --init-nuclei "$ZOO\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" `
    --init-cell   "$ZOO\Nikon_40x_WI_case1\cell\epoch_707.ckpt" `
    --compartments "nuclei,cell" --scope per-barcode --n-epochs 5 --test-split 0.2 `
    --output-dir "$BFS\training" --gpu-devices "0,1" `
    --params-csv "$PROJ\$BC.processing_parameters.csv"
if ($LASTEXITCODE -ne 0) { throw "training failed (exit $LASTEXITCODE)" }
```

> `$ErrorActionPreference = 'Stop'` covers PowerShell cmdlets (like `Copy-Item`), but **native**
> programs (`python`, `bfs`) only set `$LASTEXITCODE` — hence the explicit checks after each so a
> failed step aborts instead of copying stale outputs or training on bad inputs.

Run it with:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_5stack.ps1
```

For a **single‑GPU** host, change the last command's `--gpu-devices "0,1"` to `--gpu-devices 0`.
