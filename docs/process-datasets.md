# Process Datasets from GitHub Issues (FMS barcode → BFS processing)

Turn **dataset-tracking GitHub issues into finished BFS runs**. Each issue's **title is a
plate barcode** and its body links a **black reference** (an FMS file id + a VAST path).
This feature queries the internal **FMS** for every imaging position of that barcode,
writes **one filelist per barcode** (with the issue's black reference in the `br_path`
column and channel handling correct for that plate's layout), and hands off to the same
`bfs batch` / `bfs beaker` flow the GUI uses.

It runs three ways:

- **Interactively** — the `/process-datasets` Claude Code skill asks a few questions and drives the run.
- **On a cadence (watcher)** — under `/loop`, or as a durable `cron` / `systemd` timer.
- **Directly** — call `bfs2/tools/fms_barcode_filelist.py` yourself and run `bfs batch`.

```
GitHub issue (title = barcode, body = BR fms-id + VAST path)
  └─ fms.find({"Plate Barcode": <barcode>})            → one single-scene ND2 per position
       ├─ <barcode>.csv        (filelist: path + br_path per position, per run target)
       └─ <barcode>.processing_parameters.csv  (tuned config, channel indices remapped to this plate)
            └─ bfs tune analyze   (pre-flight: params vs the real file metadata)
                 └─ bfs batch (local GPU)   or   bfs beaker (cloud)
```

---

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| **`aicsfiles`** installed in the active env | `pip install -e /path/to/aicsfiles-python`. Core deps are public; no private index needed for the package itself. |
| **Allen internal network + LabKey login** | FMS targets `aics.corp.alleninstitute.org` and `production.int.allencell.org`; log in to LabKey (`http://aics/labkey`) once. **Under WSL** the default `resolv.conf` uses public DNS and can't resolve those hosts — run from Windows Python, point WSL at the corporate DNS, or add the two hosts to `/etc/hosts`. |
| **A tuned `processing_parameters.csv`** | From `/tune-pipeline` or a prior lumenoid project's `configs/`. This is the base config whose channel indices get remapped per plate. |
| **GitHub access to the issues repo** | `AllenCell/lumenoid-program` is SAML-SSO gated: the **`gh` CLI fails**; read issues via the GitHub **MCP** tools (`mcp__github__list_issues`, `mcp__github__issue_read`). |
| **GPU** (for local processing) | `bfs batch --gpu`. Data can stream from S3 (`https://`) if `/allen` isn't mounted. |

---

## 2. The FMS filelist tool — `bfs2/tools/fms_barcode_filelist.py`

Standalone tool (not imported by `bfs2`, so it never makes BFS un-installable for the public
mirror). It queries FMS by plate barcode and writes a full BFS filelist per run target.

### Usage

```bash
# Preview: how many positions + sample paths + channel layout, writes nothing
python -m bfs2.tools.fms_barcode_filelist \
    --issue-title '3500008771' --issue-body "$(gh issue view 69 ... --json body -q .body)" \
    --dry-run-count

# Full: filelists (windows/linux/beaker) + a per-barcode params CSV
python -m bfs2.tools.fms_barcode_filelist \
    --issue-title '3500008771' --issue-body "<issue body>" \
    --base-params /path/to/tuned/processing_parameters.csv \
    --output-dir out/3500008771 \
    --variants windows,linux,beaker
```

Equivalent explicit form: `--barcode 3500008771 --br-path '\\allen\...\br.nd2' --br-fms-id <32-hex>`.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--issue-title` / `--issue-body` | — | Raw issue; the tool parses the barcode + black reference (fms id + VAST path). |
| `--barcode` / `--br-path` / `--br-fms-id` | — | Explicit alternative to `--issue-*`. |
| `--output-dir` | — | Base dir; writes `<dir>/<variant>/<barcode>.csv` (+ `<dir>/<barcode>.processing_parameters.csv` with `--base-params`). |
| `--variants` | `windows,linux,beaker` | Which path forms to emit (see §4). |
| `--base-params` | — | Tuned `processing_parameters.csv` to **remap per this plate's channel layout** (see §3). |
| `--exclude-channel-names` | `Cam2 back,Dummy,EM B525/50` (the "empty" role set) | Channel **names** to drop as empty. |
| `--channels` | — | Explicit `channels_to_process` (`all` or `0,1,3`); overrides name-exclusion. |
| `--channels-scope` | `fl+bf` | Which roles land in the params CSV's `channels_to_process`: `fl+bf` (every non-empty channel) or `fl` (fluorescence only; brightfield stays in `Raw_Crop`). |
| `--file-type` | `nd2,czi` | Which FMS file types count as positions (`--all` keeps everything). |
| `--tp-start` / `--tp-end` | `1` / `1` | 1-based timepoint range written to every row (these plates are single-timepoint). |
| `--select-first N` | all | Mark only the first N rows `selected=True` — handy for a small test run. |
| `--limit N` | all | Cap the number of files returned from FMS. |
| `--env` | `prod` | FMS environment (`prod`/`stg`/`dev`). |
| `--dry-run-count` | off | Query + print counts/paths/channels, write nothing. |
| `--python` | — | Re-run under an external Python that has FMS and `\\allen` access (for WSL2); also read from `$BFS_WIN_PYTHON`. |

### Filelist columns produced

Full `CSV_COLUMN_ORDER` (`bfs2/io/filelist_generator.py`), one row per position:
`path, br_path, scene_index(=0), valid(=True), selected, scenes(=position label),
tp_start, tp_end, channels, crop_z_min…crop_x_max (blank — auto-computed at runtime),
tiff_layout_json`.

- **`scene_index=0`** — the FMS files are single-scene (one ND2 per position); `bfs batch` uses
  `scene_index` as a *physical* read index, so anything else would silently extract nothing.
- **`crop_*` blank** — `bfs batch` auto-computes the 3D bounding box at runtime when
  `crop_enabled=True`, and (with the fixes in this PR) propagates it to the black-reference step.

---

## 3. Channel handling (the important part)

**Two facts drive this:**

1. `bfs batch` **ignores the filelist `channels` column** headlessly — for the batch path,
   `channels_to_process` in the *params CSV* is authoritative (the column only matters in the
   GUI / `bfs run`). So channel selection lives in a **per-barcode params CSV**.
2. **Channel *layouts* vary across plates**, so the channel-index params differ per barcode.

Pass `--base-params <tuned.csv>`; the tool reads each barcode's actual channel names and writes
`<barcode>.processing_parameters.csv` with every channel-index param **remapped by name** —
`nuclei_channel_index`, `cyto_channel_index`, `bf_channel_index`, `channels_to_process`,
`blackref/zatt/denoise/crop_z_detect_channels`, `crop_roi_channel`, and `ch*_name`/`channel_count`.

Roles live in `CHANNEL_ROLE_SETS` in `bfs2/tools/fms_barcode_filelist.py`:

| Role | Channel names |
|---|---|
| `nuclei` | `640` |
| `cyto` | `488` |
| `brightfield` | `TL`, `Cam1 left` |
| `empty` (dropped) | `EM B525/50`, `Dummy`, `Cam2 back` |

Add plate-specific names there as new layouts appear. Layouts seen so far (issues #69–#76):

| Layout | nuclei(640) | cyto(488) | brightfield | empty |
|---|---|---|---|---|
| `488,640,EM B525/50,TL` (#70–75) | 1 | 0 | 3 (TL) | 2 (EM B525/50) |
| `Dummy,TL,488,640` (#69) | 3 | 2 | 1 (TL) | 0 (Dummy) |
| `640,488,Cam1 left,Cam2 back` (#76) | 0 | 1 | 2 (Cam1 left) | 3 (Cam2 back) |

A barcode missing a required role (no brightfield, no empty) is **flagged, not silently
mis-mapped** — add the name to the role set or hand-build its config.

**Always feed the per-barcode CSV to `bfs batch`/`bfs beaker`, not the base one.**

---

## 4. Path variants (run targets) — separate folders

The tool emits the same rows in three folders, differing only in path form, so you can repoint
the run per platform (and compare Windows vs Linux for determinism):

| Folder | `path` / `br_path` form | Use with |
|---|---|---|
| `windows/` | `\\allen\programs\…` (UNC) | Windows local `bfs batch` |
| `linux/` | `/allen/programs/…` | Linux local `bfs batch` (with `/allen` mounted) |
| `beaker/` | `s3://production.files.allencell.org/…` | Beaker cloud (S3-only visibility); BR resolved to S3 via its FMS id |

The black reference works from **any** of these — a remote (`s3://`/`https://`) BR is streamed and
median-projected in place via `RemoteND2Reader` (no download), exactly like a local `\\allen` BR.

**S3-only positions.** Some FMS files have **no VAST copy** (`FMSFile.local_path is None` — the content-store
leaf on `/allen` was never materialized). For those rows the `windows/` and `linux/` variants can't use a
`\\allen`/`/allen` path, so the tool emits the streamable **`https://…`** URL instead of a bare storage key
that resolves nowhere; `bfs batch` reads it via `RemoteND2Reader`. The tool prints a `NOTE: N/M position(s)
have no VAST local_path (S3-only)` at generation. Because those rows are URLs, the Load Data GUI also marks
them **valid** and reads their metadata remotely (a `\\allen` path with no VAST copy would validate as
invalid and hide the inspector). Prefer the `beaker/` variant when every position is S3-only.

---

## 5. Running the processing

Pre-flight, then run (use the **per-barcode** params CSV + the variant matching your host):

```bash
# Validate params vs the first file's real metadata (anisotropy WARN, channel-index ERROR)
bfs tune analyze out/3500008771/3500008771.processing_parameters.csv \
    --dataset-csv out/3500008771/linux/3500008771.csv \
    --stages preprocess,segment,features,track

# Local GPU (Windows -> windows/ ; Linux -> linux/)
bfs batch out/3500008771/3500008771.processing_parameters.csv \
    out/3500008771/windows/3500008771.csv \
    --stages preprocess,segment,features,track \
    --output-dir out/3500008771 --gpu

# Beaker cloud (S3 filelist)
bfs beaker spec out/3500008771/3500008771.processing_parameters.csv \
    out/3500008771/beaker/3500008771.csv \
    --cluster ai2/<cluster> --budget ai1/<budget> --gpu-count 8 --gpu-type h100 \
    --num-nodes <N> --stages preprocess,segment,features,track \
    --output out/3500008771/beaker-spec.yaml
bfs beaker submit out/3500008771/beaker-spec.yaml --workspace ai2/<ws>
```

---

## 5b. Label-free training (ranked) — `bfs2/tools/labelfree_train.py`

Once a barcode is processed into a project folder, fine-tune + **rank** label-free virtual-staining
models over it. This wraps PR #477's `bfs train_labelfree_select`: it fine-tunes every base checkpoint
you give it (plus an automatic from-scratch candidate) on the **same** held-out split and ranks them by
`psnr / pearson / ssim / mse / nrmse / mae` (tie-break SSIM→MSE), writing
`<training_root>/training/<model_name>_selection/model_selection.csv`.

**Base-model zoo.** Checkpoints live under `models/labelfree/` (git-ignored, machine-local). For the
Nikon 40× WI plates behind these FMS issues, the matching family is
`Nikon_40x_WI_case{1,2,3}/{nuclei,cell}/`. Pass all three so the ranking picks the best init **per plate**.
The prior experiment report (`Project_3.13_single tp_25%_488_40.6%_640/Training/retrain_experiments/EXPERIMENT_REPORT.md`)
established, on that project:

| finding | takeaway |
|---|---|
| best init | **`case1`** — nuclei `epoch_590.ckpt`, cell `epoch_707.ckpt` (same DynUNet 1→1) |
| best loss | plain **`--loss l1`** — no edge-aware loss (`l1_grad`, `l1_boundary`) beat it; `l1_msssim` diverged |
| free AP win | raise seg-eval `--seg-eval-out-max-percentile` 99.0 → **99.5** (no retrain) |
| ceiling | nuclei AP@0.5 ≈ 0.43 / IoU ≈ 0.70 (Cellpose over-segments the L1-blurred edge) |
| cell | trains identically (`--compartment cell` reads the cyto channel); SSIM 0.81, but instance AP low (hard downstream) |

That table is one early experiment on one project. Where it and the
[nuclei fine-tune guide](workflows/training/labelfree-finetune-nuclei.md) differ, follow the guide: its 2026-08
sweep, on a pinned holdout, puts `l1grad_boundary` slightly ahead of plain `l1`, and it has separate recipes for
single-timepoint plates, mitotic nuclei and a time-lapse plate
([which recipe to start from](workflows/training/labelfree-finetune-nuclei.md#which-recipe-to-start-from)).

```bash
ZOO=models/labelfree
python -m bfs2.tools.labelfree_train \
    --projects '3500008771=out/3500008771,3500008806=out/3500008806' \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt,$ZOO/Nikon_40x_WI_case2/nuclei/epoch_1165.ckpt,$ZOO/Nikon_40x_WI_case3/nuclei/epoch_1219.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case2/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case3/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope both \
    --output-dir out/_training --gpu-devices 0,1 \
    --params-csv out/3500008771/3500008771.processing_parameters.csv
```

- `--scope both` plans **per-barcode** models (one project each) **and** a **pooled** model (all projects together), for **both** compartments.
- `--target beaker` emits the commands for the cluster instead of running locally; `--dry-run` previews only.
- `--params-csv` copies the per-barcode params into each `<project>/configs/processing_parameters.csv` if missing — training reads it for `bf_channel_index` (input) and `nuclei_channel_index`/`cyto_channel_index` (target).
- **Few-position plates:** `--test-split` defaults to `0.2`, and the held-out count is `round(n_volumes * test_split)`, so a 2-position plate gets **0** held-out volumes (metrics come back `None` and the ranking is trivial). Raise it (e.g. `--test-split 0.5`) so the split yields ≥1 test volume.
- **Seg-eval bundle per candidate (on by default).** Every ranked candidate — each base checkpoint AND the auto from-scratch model — gets its own sub-folder with the full held-out validation bundle, identical to a single `bfs train_labelfree` run: `recipe.md`/`recipe.txt`/`run.sh` (the exact command that reproduces it), `training_report.*`, `config.yaml`, `loss_curve.png`, `z_profile.*`, and the seg-eval 3Ds (`accuracy_vs_iou.csv/.png`, `volumetric_object_eval.csv`, `accuracy_vs_depth_and_cnr.csv`, `accuracy_vs_zcentroid.*`, `accuracy_vs_cnr.*`) plus predicted stacks. So each candidate can be **validated on the held-out volumes**, not just compared on the regression ranking metric. Defaults to `--seg-eval-out-max-percentile 99.5` (the experiment recipe's white-point); pass `--no-seg-eval` for a faster ranking-only pass. Seg-eval needs the project's gold masks + a resolvable Cellpose model in the config.

**Validated end-to-end** on the 2-position test plate (1 epoch, `--test-split 0.5`, seg-eval on): fine-tuning
from the real `epoch_590` base gave held-out **pearson 0.82 / ssim 0.69 / AP@0.5 0.85**, vs **pearson 0.35**
from scratch — the base checkpoint wins, ranked `best=True` in `model_selection.csv` — and both candidate
folders (`epoch_590/`, `scratch/`) carry the full recipe + eval-3D bundle.

---

## 6. Interactive mode — `/process-datasets`

In Claude Code, run `/process-datasets` (see `.claude/commands/process-datasets.md`). It asks:

- **Scope** — an explicit range/list (`69-76`, `69,71,74`, `69-76,!70`), a **label** (`dataset`),
  or **label + not-yet-done**.
- **Params CSV** — your tuned base config.
- **Run target** — local (default) or Beaker.
- **State tracking** — local file, issue labels/comments, or both.

It then, per barcode: reads the issue via MCP → previews position count + channel layout →
writes filelists + the remapped params CSV → `bfs tune analyze` → launches `bfs batch`/`bfs beaker`
→ records state.

Usage examples:

```
/process-datasets 69-76
/process-datasets --label dataset --skip-done
/process-datasets 69-76 --target beaker
/process-datasets 69-76 --dry-run          # parse + FMS preview only
```

---

## 7. Watcher / loop mode (configurable cadence)

Three ways, matching how durable it must be:

- **One-shot** — `/process-datasets <scope>` now (supervised, current session).
- **`/loop` (supervised)** — `/loop <cadence> /process-datasets --auto`. Full agent reasoning per
  tick; reads `~/.bfs-issue-watcher/config.json` instead of prompting; not durable (dies with the
  session, 7-day cap). Good for "watch the queue with me today."
- **Durable OS timer (unattended)** — install `scripts/watcher_tick.sh` and a `cron` line or
  `systemd --user` timer that runs it **headless** on the GPU/data host (only the local host has
  the GPU + `\\allen` mounts; the cloud can't run `bfs batch`). No Claude session, so GitHub state
  goes through `bfs2/tools/github_issue_state.py` + `GITHUB_TOKEN`. Wrap each tick in `flock -n` so a
  long batch never double-launches:

  ```cron
  0 6 * * * GITHUB_TOKEN=ghp_... flock -n ~/.bfs-issue-watcher/.lock \
      ~/.bfs-issue-watcher/watcher_tick.sh >> ~/.bfs-issue-watcher/watcher.log 2>&1
  ```

Each tick: list open `dataset` issues not already marked done → parse → build filelists + params →
validate → launch → record outcome (dedupe by barcode via label + local state file).

**Full step-by-step setup** for all three tiers — the annotated `config.json`, the dry-run test,
cron **and** systemd unit files, how to verify it's running, and how to stop it — is in
[Running Loops (Automation)](running-loops.md#loop-a-dataset-watcher-process-datasets).

---

## 8. `bfs2` fixes included in this PR (surfaced by end-to-end testing)

These are general bug fixes to the headless batch + black-reference path (they also affect normal
GUI-produced headless runs), each with a regression test:

| Fix | File | Why |
|---|---|---|
| Project-root walk survives an unreadable drive root | `bfs2/utils/run_logger.py` | Output on a Windows drive (`/mnt/c`, `C:\`) reached the drive root and crashed on a locked system file (`DumpStack.log.tmp`, `$RECYCLE.BIN`). |
| BR crop fallback skips empty crop params | `bfs2/preprocessing/orchestrator.py` | Headless auto-crop leaves `crop_*` params blank (`""`) → `int("")` crash in black-reference subtraction. |
| **Remote (S3/HTTPS) `br_path` support** | `bfs2/io/remote_file_utils.py`, `bfs2/preprocessing/black_reference.py`, `orchestrator.py` | `Path()` collapsed `https://`→`https:/` and `.exists()` was False for remote. The BR is now streamed + median-projected in place (no download), reusing the existing `RemoteND2Reader` path. |
| **Auto-crop propagates to black reference** | `bfs2/preprocessing/raw_extraction.py` | The auto-computed crop is persisted to `params` so the black-reference step crops the cached full-size BR median to each position's XY box — same code path as the GUI (which carries crop coords in the file list). |

---

## 9. Worked example — issues #69–#76

```bash
BASE="/path/to/tuned/processing_parameters.csv"
for N in 69 70 71 72 73 74 75 76; do
  BODY=$(python -c "import json,sys; ...")   # or via the GitHub MCP tools
  TITLE=$(...)                               # issue title = barcode
  python -m bfs2.tools.fms_barcode_filelist \
      --issue-title "$TITLE" --issue-body "$BODY" \
      --base-params "$BASE" --output-dir out/"$TITLE"
done
# -> per barcode: out/<barcode>/{windows,linux,beaker}/<barcode>.csv
#                 out/<barcode>/<barcode>.processing_parameters.csv
```

Observed position counts: #69→123, #70(`3500008806`)→381, #71→380, #72→380, #73→375,
#74→337, #75→379, #76→116. (#70's original title `350008806` was a typo — a 9-digit
barcode returns 0 files; it was corrected upstream to `3500008806`.)

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `No barcode (>=6-digit run) found` | Issue title isn't a plate barcode. |
| `FMS returned no files for barcode` | Wrong/typo'd barcode, wrong `--env`, or over-filtered `--file-type`. |
| Tool can't reach FMS under WSL | Public DNS can't resolve internal hosts — run from Windows Python or fix WSL DNS / `/etc/hosts`. |
| `aicsfiles` import error | `pip install -e /path/to/aicsfiles-python`; connect to VPN + LabKey. |
| Barcode `FLAGGED` for the params CSV | Its channel layout is missing a role (no brightfield / no empty) — add the name to `CHANNEL_ROLE_SETS` or hand-build a config. |
| `bfs tune analyze` ❌ channel index | The params channel index is out of range for the file — check the remap / channel count. |
