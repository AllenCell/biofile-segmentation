# Runbook: GitHub issues → processed plates → fine-tuned label-free model

A concrete, opinionated walkthrough of the `/process-datasets` skill (PRs #509, #515) for the
one job people actually want: **take the dataset-tracking GitHub issues, process the barcoded
plates with `bfs batch`, then fine-tune a label-free model on the results — driven
interactively, with the skill prompting you at each decision point.**

This is the *task recipe*. For the exhaustive reference see
[Process Datasets from Issues](process-datasets.md) and [Running Loops](running-loops.md);
this page tells you exactly what to run, in what order, with the decisions already made.

---

## 0. The one thing to understand first: installer ≠ Claude Code

The **BFS Windows installer** and **Claude Code** are two different things, and the interactive
"skill prompts you what's next" experience needs both.

| | What it gives you | Ships the skill? |
|---|---|---|
| **BFS Windows installer** | The `bfs` CLI (`bfs batch`, `bfs beaker`, `bfs tune analyze`), the Streamlit GUI, the conda envs, the model zoo, and the tuned `configs/`. On this workstation's deployment it does **not** include `scripts/` or `.claude/` (see the verified layout in §1) — those come from the repo checkout. | **No.** It installs the *engine + assets*, not the conversational layer. |
| **Claude Code** (Anthropic CLI) | The `/process-datasets` and `/loop` skills, the `AskUserQuestion` "what's next" prompts, and the **GitHub MCP** that can read the SSO‑gated `AllenCell/lumenoid-program` issues. | **Yes** — the skill lives in `.claude/` in the BFS repo checkout. |

So, to answer the platform question directly:

- **Interactive mode (the skill drives and prompts you) requires Claude Code**, running against a
  BFS **repo checkout** (so it can reach `.claude/commands/process-datasets.md` + `scripts/`).
  Claude Code is **not Linux‑only** — it runs natively on Windows, WSL, macOS, and Linux. "Linux"
  is not the requirement; **Claude Code + the repo checkout** is.
- **Without Claude Code — installer only — you can still run the entire pipeline**, just not
  conversationally: you invoke `bfs2/tools/fms_barcode_filelist.py`, `bfs tune analyze`, `bfs batch`,
  and `bfs2/tools/labelfree_train.py` yourself (§4–§7 below are the exact commands), or you install the
  headless **watcher** (`scripts/watcher_tick.sh` + cron/systemd — pure bash/Python, no Claude). You
  lose the prompting, nothing else.

### Where it must run (this is the real constraint, not the OS)

Whatever drives it, the **execution host** must have all of:

1. **FMS reachability** — Allen corporate network + a prior LabKey login (`http://aics/labkey`).
   FMS resolves `aics.corp.alleninstitute.org` / `production.int.allencell.org`.
2. The **`\\allen`** mounts (Windows) or **`/allen`** mount (Linux).
3. A **GPU** for `bfs batch --gpu` and training.
4. The **model zoo** for training base checkpoints (`models/labelfree/…`, git‑ignored, machine‑local).

> ⚠️ **A default WSL environment fails #1 and usually #2/#4.** WSL's stock `resolv.conf` uses public
> DNS and *cannot resolve the FMS hosts*, and `\\allen` isn't mounted. That is why you cannot run
> the FMS query or `bfs batch` from a vanilla WSL box even though `bfs` imports fine there. (Reading
> the GitHub issues *does* work from WSL — that's plain HTTPS via MCP.) The cloud can't run
> `bfs batch` either. **The workstation with the microscope-data mounts and the GPU is the host.**

**This runbook assumes: Claude Code running natively on the Windows workstation** (Allen network,
`\\allen` mapped, GPU, zoo present). That uses the `windows/` filelist variant throughout. If you
instead drive it from a Linux GPU box on the corp net, substitute `linux/` for `windows/` in every
filelist path and `/allen/...` for `\\allen\...` — nothing else changes.

---

## 1. Your machine: installer deployment + source checkout (why you need both)

The verified layout on this workstation makes the installer‑vs‑Claude‑Code split concrete:

| Path | What it is | Has |
|---|---|---|
| **`C:\dev\BFS2_2.26.1_3.14\BFS`** | The **installer deployment** you asked to use — BFS **2.26.1**, py3.14. | ✅ `bfs` engine (`.venv\Scripts\bfs.exe`), ✅ model zoo (`models\labelfree\Nikon_40x_WI_case{0,1,2,3}`), ✅ tuned base `configs\processing_parameters.csv`, ✅ `project\` output dir. ❌ **no `aicsfiles`** (can't run the FMS query), ❌ no `scripts\`, ❌ no `.claude\` skill, ❌ not a git repo. |
| **`C:\dev\BFS2_main_source_aicsfiles\BFS`** | The **source checkout** (this repo). | ✅ `.claude\` skill (`/process-datasets`, `/loop`), ✅ `bfs2\tools\*.py` (FMS builder `fms_barcode_filelist.py`, `labelfree_train.py`, `github_issue_state.py`) and `scripts\watcher_tick.sh`, ✅ its `bfs2` conda env has **`aicsfiles`** + `bfs`. |

So neither directory alone can do the whole job — and that is exactly the answer to "installer route
vs Claude Code":

- The **installer deployment cannot** build the filelist (no `aicsfiles` → the `fms.find()` query
  fails to import) and has **no skill/scripts** at all. It is the *engine + assets*, nothing more.
- The **source checkout** has the skill, the scripts, and an `aicsfiles`‑capable env.

**Recommended arrangement (honours "use the 2.26.1 bfs"):**

1. **Launch Claude Code from the source checkout** `C:\dev\BFS2_main_source_aicsfiles\BFS` — so
   `.claude\` (the skill) and `scripts\` are on hand, and its `bfs2` env supplies `aicsfiles`.
2. **Build filelists + per‑barcode params in that env** (the only one with `aicsfiles`).
3. **Point the work at the installer's assets by path** — feed the **2.26.1** `bfs` engine, the
   installer's **zoo**, its tuned **`configs\processing_parameters.csv`**, and its **`project\`**
   output dir. To make `bfs batch`/`bfs train` actually use the 2.26.1 binary, put its Scripts dir
   first on `PATH` for the session:
   ```bash
   export PATH="/mnt/c/dev/BFS2_2.26.1_3.14/BFS/.venv/Scripts:$PATH"   # git-bash/WSL
   # PowerShell: $env:Path = "C:\dev\BFS2_2.26.1_3.14\BFS\.venv\Scripts;" + $env:Path
   which bfs   # -> the 2.26.1 one
   ```
   `bfs2/tools/labelfree_train.py` and the batch step shell out to whichever `bfs` is first on `PATH`,
   so this is all it takes to run the released 2.26.1 engine while driving from the source checkout.

> Alternative (self‑contained installer): `pip install aicsfiles` into
> `C:\dev\BFS2_2.26.1_3.14\BFS\.venv` and copy `scripts\` (and `.claude\` if you want the skill)
> into that folder. More setup, and Claude Code skills want a git checkout, so the split above is
> simpler. The *watcher* (§9) is the clean self‑contained option for that deployment.

The runbook below uses two shell variables for clarity:
```bash
SRC=/mnt/c/dev/BFS2_main_source_aicsfiles/BFS     # scripts + .claude + aicsfiles env
BFS=/mnt/c/dev/BFS2_2.26.1_3.14/BFS               # 2.26.1 engine + zoo + params + project
cd "$SRC"
export PATH="$BFS/.venv/Scripts:$PATH"
```

> **Shell:** every command block below uses **Bash** syntax (`export`, `$SRC`, `cp`,
> `\` line‑continuations). Run them in **Git Bash** (bundled with Git for Windows) or **WSL** —
> not `cmd.exe` or PowerShell. PowerShell users must translate (`$env:VAR = ...`, backtick
> continuations; the `PATH` line has its PowerShell form shown above). The no‑Bash alternative is the
> double‑click numbered `.bat` launchers, which wrap these same commands. They ship inside the package (`bfs2\tools\wrappers\windows\`; `bfs tools-path` prints the folder) and the installer copies them to `<install>\BFS\scripts\` — see the [quickstart](labelfree-quickstart-5stack.md#prefer-clickable-numbered-bat-files).

> **Interpreter for the FMS query:** `fms_barcode_filelist.py` needs **`aicsfiles`**. The `PATH`
> prepend above only picks the 2.26.1 **`bfs`** binary — it does **not** change which `python` has
> `aicsfiles`. Run the §4 FMS/build commands under an `aicsfiles`‑capable interpreter: activate the
> source checkout's `bfs2` conda env, **or** run `1_install_aicsfiles.bat` (from the wrappers above) once to
> install `aicsfiles` into `$BFS/.venv` and then invoke `$BFS/.venv/Scripts/python.exe` explicitly.

---

## 1b. One-time prerequisites

- **`aicsfiles` importable** in the env you build filelists from (the source checkout's `bfs2` env
  already has it): `python -m bfs2.tools.fms_barcode_filelist --help` must not error on import.
- **LabKey login** done once in a browser (`http://aics/labkey`) so `fms.find()` is authorized, and
  `\\allen` mapped on the workstation.
- **A tuned `processing_parameters.csv`** — the contract. The installer ships one at
  `$BFS/configs/processing_parameters.csv`; **check it before relying on it** — the default template
  has blank channel indices (the remap tool fills those by name, fine) but also `crop_enabled=False`.
  For these plates you almost certainly want cropping on and the right `anisotropy_ratio` (~3.09), so
  confirm it's genuinely tuned (from `/tune-pipeline`) rather than the stock defaults. No tuned CSV →
  run `/tune-pipeline new` first.
- **Model zoo** — present at `$BFS/models/labelfree/Nikon_40x_WI_case{1,2,3}/{nuclei,cell}/…`. ✅
  (`case0` is also present in the zoo but is **not** used as a fine‑tune init — the training commands
  below rank `case1`–`case3`.)
- **Claude Code** installed, launched from `$SRC` (for the interactive route).

---

## 2. The recommended plan (decisions already made)

You asked the two real questions up front. Here are the answers this runbook bakes in:

**▶ One plate first, then fan out, then pool.** Do a single barcode end-to-end plus a 1‑epoch
training *smoke* to prove the wiring before spending GPU‑days. The chosen first plate is
**#69 `3500008771`** — it's the exact barcode PR #509 live‑validated against prod FMS + S3
(filelist + remapped params consumed by `bfs batch`, ND2s streamed from S3, crop auto‑detected and
propagated to the black‑reference step). Lowest risk. After it's clean: process #70–#77, then train
a **pooled** model across all processed plates.

**▶ "How many stacks per fine-tuning run?"** You don't pick a stack count — `labelfree_train.py`
trains on **every processed position (Z‑stack) in the project(s) you pass**, holding out a fraction
(`--test-split`, default `0.2`) to rank candidates. So the knobs that matter are *which projects* and
*the split*, not a number of stacks:

| Run | `--projects` | Stacks used | `--test-split` |
|---|---|---|---|
| **Smoke** (first plate, prove wiring) | just `3500008771` | all its positions | `0.5`, `--n-epochs 1`, `--no-seg-eval` |
| **Per-barcode** (one model per plate) | that plate | all its positions | `0.2` (the held-out count is `round(n × split)`, so raise it to `0.3–0.5` on a plate with only a few positions, else the held-out split is empty and metrics come back `None`) |
| **Pooled** (best generalizer) | **all** plates, comma‑joined | sum across plates | `0.2` |

The exact per‑plate position count is only known after the FMS preview (§4, `--dry-run-count`) —
run that first; a plate with very few positions is the only case where you touch `--test-split`.
`--n-epochs` is `1` for the smoke and `30` for real runs. On a **real** run both compartments
(`nuclei,cell`) and all three Nikon_40x_WI base checkpoints are ranked (plus an auto from‑scratch
candidate) so the tool *confirms* the best init per plate rather than you hard‑coding it. The
**smoke** (§7a) deliberately ranks only **`case1` vs from‑scratch** — enough to prove the wiring
fast; pass all three checkpoint lists (as in §7b) only for the real run.

---

## 3. Interactive run: what the skill asks, and what to answer

In Claude Code on the workstation, type:

```
/process-datasets 69
```

The skill runs Steps 0→7 and **stops to ask you** at each gate. Here is the prompt sequence and the
answer for this plan:

| Skill prompts… | You answer |
|---|---|
| **Step 0 — config** (`scope`, `params_csv`, `target`, `state_mode`) | scope `69`; params `$BFS/configs/processing_parameters.csv` (the installer's tuned base — confirm crop/anisotropy per §1b); target **`local`**; `state_mode` **`local`** (don't write to the shared tracker while smoke‑testing). |
| **Step 2 — parsed barcode + black reference** ("barcode `3500008771`, `br_path=\\allen\…\br_20260428.nd2`, fms‑id `292c…774a` — correct?") | Confirm. (Title = barcode, body line = BR.) |
| **Step 3 — position count + channel role map** ("N positions; layout `Dummy,TL,488,640` → nuclei=3, cyto=2, bf=1 (TL), Dummy dropped — correct?") | Confirm the count is sane (not 0, not wildly off) and the role map matches. This plate's layout is known‑good. |
| **Step 5 — pre-flight validation** result | If it prints any ❌ ERROR, fix the params CSV and let it re‑run. **Never launch with known ERRORs.** WARN on `anisotropy_ratio ≈ 3.09` is expected for these plates. |
| **Step 6 — kick off `bfs batch`?** | Yes. It uses the **per‑barcode** params CSV (channel indices remapped for *this* plate) and the `windows/` filelist. |
| **Step 6c — chain label-free training?** | For the smoke: yes, but tell it **1 epoch, `--no-seg-eval`, per‑barcode scope** (the smoke row above). |
| **Step 7 — record state** | `local` only for now. |

The skill *is* the "what comes next" prompter — that per‑step stop‑and‑ask is the whole point of
interactive mode (in `--auto`/watcher mode those same gates become auto‑skip policies instead).

If you'd rather not use Claude Code, §4–§7 are the identical steps as raw commands.

---

## 4. Build the filelist + per-barcode params (FMS query)

The skill calls this for you; here it is explicitly (Windows paths shown).

```bash
# 4a. Preview — how many positions? writes nothing. THIS is where you learn the stack count.
python -m bfs2.tools.fms_barcode_filelist --issue-title "3500008771" \
    --issue-body "<paste issue #69 body, or pass --barcode/--br-path/--br-fms-id>" \
    --file-type nd2,czi --dry-run-count

# 4b. Write filelist + per-barcode params, channel indices remapped to THIS plate's layout
python -m bfs2.tools.fms_barcode_filelist --issue-title "3500008771" --issue-body "<...>" \
    --file-type nd2,czi --variants windows,linux,beaker \
    --base-params "$BFS/configs/processing_parameters.csv" \
    --output-dir "$BFS/project/3500008771"
# -> $BFS/project/3500008771/{windows,linux,beaker}/3500008771.csv
# -> $BFS/project/3500008771/3500008771.processing_parameters.csv   (feed THIS to bfs, not the base)
```

Why the per‑barcode params matter: `bfs batch` ignores the filelist `channels` column headlessly, so
`channels_to_process` (and every `*_channel_index`) comes from the params CSV — and channel layouts
differ per plate. The tool remaps by channel **name** (nuclei=`640`, cyto=`488`, bf=`TL`/`Cam1 left`,
empties like `Dummy`/`EM B525/50`/`Cam2 back` dropped). A plate missing a needed role is *flagged*,
not silently mis‑mapped.

---

## 5. Validate (always, before every launch)

```bash
bfs tune analyze "$BFS/project/3500008771/3500008771.processing_parameters.csv" \
    --dataset-csv "$BFS/project/3500008771/windows/3500008771.csv" \
    --stages preprocess,segment,features,track,postprocess
```

Reads the first file's real metadata and cross‑checks the params. Fix every ❌ ERROR
(channel index out of range, missing headless‑required param, anisotropy mismatch) and re‑run until
clean. `anisotropy_ratio ≈ 3.09` WARN is normal here.

---

## 6. Process (`bfs batch`, local GPU)

```bash
bfs batch "$BFS/project/3500008771/3500008771.processing_parameters.csv" \
    "$BFS/project/3500008771/windows/3500008771.csv" \
    --stages preprocess,segment,features,track,postprocess \
    --output-dir "$BFS/project/3500008771" --gpu
```

`bfs batch` auto‑computes the 3D crop box per position (filelist leaves `crop_*` blank) and writes
the **provenance** you need for training:

- `$BFS/project/3500008771/configs/detected_crops.csv` (during preprocess),
- `$BFS/project/3500008771/3500008771.processed.csv` (processed file list, at completion).

Then make sure the per‑barcode params live under `configs/` (training reads it):

```bash
cp "$BFS/project/3500008771/3500008771.processing_parameters.csv" \
   "$BFS/project/3500008771/configs/processing_parameters.csv"
```

---

## 7. Fine-tune the label-free model

### 7a. Smoke (prove the wiring — minutes, not GPU-days)

```bash
ZOO=$BFS/models/labelfree
python -m bfs2.tools.labelfree_train \
    --projects "3500008771=$BFS/project/3500008771" \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope per-barcode \
    --n-epochs 1 --test-split 0.5 --no-seg-eval \
    --output-dir "$BFS/training" --gpu-devices 0 \
    --params-csv "$BFS/project/3500008771/3500008771.processing_parameters.csv"
```

Expect the base checkpoint to beat from‑scratch even at 1 epoch (PR #509 smoke: held‑out pearson
**0.82** from the `epoch_590` base vs **0.37** from scratch, base ranked #1). If this runs and ranks,
the wiring is good.

### 7b. Real per-barcode run (this plate)

Rank all three case checkpoints (+ auto from‑scratch) on the plate's own held‑out split:

```bash
ZOO=$BFS/models/labelfree
python -m bfs2.tools.labelfree_train \
    --projects "3500008771=$BFS/project/3500008771" \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt,$ZOO/Nikon_40x_WI_case2/nuclei/epoch_1165.ckpt,$ZOO/Nikon_40x_WI_case3/nuclei/epoch_1219.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case2/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case3/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope per-barcode \
    --n-epochs 30 --test-split 0.2 \
    --output-dir "$BFS/training" --gpu-devices 0,1 \
    --params-csv "$BFS/project/3500008771/3500008771.processing_parameters.csv"
```

Read the ranking at `$BFS/training/training/<model_name>_selection/model_selection.csv`. Every candidate
gets the full held‑out validation bundle (`recipe.md`/`run.sh` to reproduce, `training_report.*`,
`loss_curve.png`, `z_profile.*`, and seg‑eval 3Ds). The winner drops in as `model.ckpt`+`config.yaml`
for the label‑free inference path. (Prior experiment: **case1** wins with `--loss l1`; let the ranking
confirm per plate — don't hard‑code it.)

---

## 8. Fan out, then pool

Once the first plate is clean end‑to‑end:

```
# Process the rest (interactive skill handles the per-plate channel-layout differences)
/process-datasets 70-77                 # or: /process-datasets --label dataset --skip-done
```

Layouts to expect (the tool remaps automatically; plate #77 is a new Nikon2 plate — confirm its
layout at the Step‑3 prompt):

- plates #70–75: `488,640,EM B525/50,TL`
- plate #76: `640,488,Cam1 left,Cam2 back` (dual‑camera)
- plate #69: `Dummy,TL,488,640`

Then train the **pooled** model over every processed project — the biggest training set, the best
generalizer:

```bash
ZOO=$BFS/models/labelfree; P=$BFS/project
python -m bfs2.tools.labelfree_train \
    --projects "3500008771=$P/3500008771,3500008806=$P/3500008806,3500008807=$P/3500008807,3500008808=$P/3500008808,3500008811=$P/3500008811,3500008816=$P/3500008816,3500008817=$P/3500008817,3500008847=$P/3500008847,3500008848=$P/3500008848" \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt,$ZOO/Nikon_40x_WI_case2/nuclei/epoch_1165.ckpt,$ZOO/Nikon_40x_WI_case3/nuclei/epoch_1219.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case2/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case3/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope pooled \
    --n-epochs 30 --test-split 0.2 \
    --output-dir "$BFS/training" --gpu-devices 0,1
```

(`--scope both` does per‑barcode **and** pooled in one plan if you want every model at once.)

---

## 9. Later: run it unattended (the loop)

When the manual flow is proven, promote it to a watcher so new issues process themselves — see
[Running Loops](running-loops.md). Two tiers:

- **`/loop 1h /process-datasets --auto`** — supervised, inside a live Claude Code session; full agent
  reasoning per tick, GitHub via MCP; dies with the session (good for "watch the queue with me today").
- **Durable cron/systemd** — the only tier that survives a closed laptop. Runs headless **on this same
  workstation/GPU host** (the cloud can't run `bfs batch`), so there's no MCP: GitHub state goes
  through `bfs2/tools/github_issue_state.py` (REST + a `GITHUB_TOKEN` SSO‑authorized PAT). Copy
  `scripts/templates/bfs-issue-watcher.config.json` → `~/.bfs-issue-watcher/config.json`, copy
  `scripts/watcher_tick.sh`, and install a `flock -n`‑guarded cron line. The config's `training` block
  chains §7 automatically after each `bfs batch`.
  > **Native Windows:** this durable tier assumes a POSIX shell (`cron`/`systemd`, `flock`, bash). On a
  > Windows workstation, run it under **WSL** — provided the `\\allen` mounts and GPU are reachable
  > inside WSL (see the §0 warning; a stock WSL box fails FMS/DNS and lacks the mounts) — **or** wrap
  > `watcher_tick.sh` in a **Task Scheduler** job that invokes Git Bash with a lock file. The supervised
  > `/loop` tier above needs none of this.

Both modes obey **auto‑skip** (0‑position / validation‑ERROR / missing‑role → `flag` or `skip`) so a
loop never blocks on a stop‑and‑ask. Turn on `state_mode: labels` only when you're ready to write
`bfs-processing`/`bfs-done`/`bfs-failed` back to the shared `AllenCell/lumenoid-program` tracker.

---

## Quick reference — the whole path

```
/process-datasets 69            ← interactive, one plate, skill prompts each gate
  ├─ fms_barcode_filelist.py    → project/3500008771/{windows}/3500008771.csv
  │                             → project/3500008771/3500008771.processing_parameters.csv
  ├─ bfs tune analyze           → validate params vs real FMS metadata (fix ERRORs)
  ├─ bfs batch --gpu            → processed volumes + configs/ + *.processed.csv
  └─ labelfree_train.py         → smoke (1 ep) → per-barcode (30 ep) → ranking + model.ckpt
/process-datasets 70-77         ← fan out
labelfree_train.py --scope pooled  ← final pooled model across all plates
```
