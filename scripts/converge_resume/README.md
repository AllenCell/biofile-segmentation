# converge_resume

Recovery kit for the label-free **denoise batch-norm convergence** run that hard-crashed the
workstation on 2026-07-12 (GPU TDR → Windows bugcheck `0x7F`, full lock, hard reset). Resumes the
interrupted run without repeating the ~60 min that already succeeded, and gates itself so it can't
re-trigger the crash or silently run stale code.

## Files

| File | Purpose |
|------|---------|
| `converge_resume.sh` | Resume the convergence: restore raw_max → bootstrap 847 → pass A (817+847) → batch_norm → fresh pass B → contrast table. |
| `gpu_healthcheck.sh` | Run **after** the driver reinstall + reboot, **before** the resume: nvidia-smi + TdrDelay + XID/ECC + a torch matmul per GPU. Hard-gates on nvidia-smi and the matmul. |
| `set_tdr_delay.bat` | Raise the WDDM TDR timeout (`TdrDelay`/`TdrDdiDelay` = 60s). Run **elevated**, then reboot. |
| `patch_rundir_from_report.py` | Phase-2 helper: copies batch-norm const_ch (raw_max/out_min/out_max) from `batch_norm_report.csv` into each barcode's run-dir params CSV. |
| `train_5_good.sh` | Optional: train label-free (nuclei+cell) NOW on the 5 barcodes whose pass-A denoise finished, without waiting on convergence. Per-barcode scope; CURRENT (un-batch-norm'd) denoise — see the caveat in the script header. |

## Run order (do NOT skip)

1. **Editable `bfs2`** (see gotcha below) — the run refuses to start otherwise.
2. **Clean-reinstall the NVIDIA driver** (DDU + latest). The crash logged a *corrupt* driver
   (`nvlddmkm` "message table not found"); the corrupt driver is why the TDR escalated to a
   bugcheck instead of recovering. This is the real fix — `TdrDelay` was already 10s and still crashed.
3. `set_tdr_delay.bat` (elevated) → **reboot**.
4. `bash gpu_healthcheck.sh` → must print `GPU_HEALTHCHECK_OK`.
5. `bash converge_resume.sh` (~85 min, unattended) → ends in `CONVERGENCE_DONE`.

`converge_resume.sh` self-gates on: `TdrDelay >= 60`, `bfs2` resolving to source, and per-barcode
completeness (`float_stats scenes == raw scenes`). It stops with a fix hint rather than proceed on
a bad precondition.

## The editable-install gotcha

The numbered playbook wrappers now live at `bfs2/tools/wrappers/{windows,linux}/` and ship *inside*
the installed package, so there is only **one** path to configure: **`BFS`**, the install folder
(`...\BFS2_2.26.1_3.14\BFS`) holding the `.venv` whose `bfs2` package does the work and backs
`bfs batch`. `0_configure.bat` remembers it as `BFS_INSTALL_PATH`. The tool logic itself is
`python -m bfs2.tools.<name>`, so it can never be out of step with the package it drives.

**The trap:** if the venv's `bfs2` is a *pinned* (non-editable) install, `bfs batch` imports that
pinned copy — so newer preprocessing fixes (float-stats sidecar, BR-crop fix, GPU/CPU perf) silently
don't run. A pinned copy from 2026-07-10 is what made the first convergence attempt run pre-fix code.
This only arises in a split dev setup, where `SRC` below is a separate source checkout.

**The fix — install `bfs2` editable so the venv always tracks your checkout:**

```
<BFS>\.venv\Scripts\python.exe -m pip install -e <SRC> --no-deps
```

Verify from a **neutral** cwd (not inside `SRC`, or cwd-shadowing gives a false pass):

```
cd /d C:\ && <BFS>\.venv\Scripts\python.exe -c "import bfs2; print(bfs2.__file__)"
```

Expected: the **source** path (`...BFS2_main_source_aicsfiles\BFS\bfs2\__init__.py`), not
`...\.venv\Lib\site-packages\bfs2\...`.

## Playbook (Windows), for context

```
0_configure.bat              set + remember BFS_INSTALL_PATH (BFS)
1_install_aicsfiles.bat      one-time: aicsfiles (FMS) + imaging deps into the BFS venv
2_build_filelists_from_issues.bat   GitHub dataset issues -> per-barcode params + filelists
   -- (GUI) tune each plate's processing_parameters.csv --
3_batch_process.bat          headless `bfs batch` (processing only)     ] pick one
5_process_and_train.bat      process + label-free training in one go    ]
Batch-norm loop:  3 or 5  ->  7_batch_norm.bat  ->  re-run 3 or 5 with Params=batch_norm
```

**Version notes.** The wrappers ship as package data, so the installer copies them to
`<install>\BFS\scripts\` (see also `bfs tools-path`) pinned to that release — they do **not**
auto-update; a new release means reinstalling. `0_configure.bat` lets you point them at whichever
install/version you want. A plain single-folder install needs no source checkout at all, so the
editable gotcha above only matters in a split dev setup (separate source checkout + runtime venv
folder), which is this kit's situation.
