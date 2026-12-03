# Regenerating the paper's BFS runs on Beaker, one job at a time

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

[`regen.py`](regen.py) is a serial queue driver over the route files in [`routes/`](routes/). Each route is one
`beaker_run.py plan` (the guide's Beaker command); the driver plans it, checks the shared storage, waits for the
workspace's single GPU slot, runs `beaker_run.py go` (upload, submit, poll, collect), and records everything in a
state file it can resume from. Outputs go to VAST, checked file by file against the job's `SHA256SUMS`. Nothing is
submitted by `list`, `plan-all` or `status`.

Run it from any folder with the Python that has beaker-py (on this workstation `/home/derekt/miniforge3/bin/python`)
and the `aws` CLI's `aihub-storage` profile ([`../common/BEAKER.md`](../common/BEAKER.md#what-you-need)). Every
`beaker_run.py` call runs from the root of the BFS checkout `regen.py` is in, so route files use repo-relative paths.

```bash
R="$BFS_REPRO_ENV_BASE/bin/python reproducibility/regen/regen.py"   # --state-dir D (default $BFS_REPRO_LOCAL_ROOT/regen_state;
                                          #   the 2026-11-08 queue used /mnt/d/BFS_regen_beaker_20261108)
$R list                                   # the routes, their order, dependencies and estimates
$R plan-all                               # dry run of every route: plans only, into <state>/plan_all/<time>/
$R plan-all --only fig7_feat_raw,s1_megaseg   # dry run of some routes
$R run --only fig6_window                 # one route (its `after` routes must be collected already)
$R run --only s1_run1,s1_run3,s1_segment  # one figure whose routes share a run folder, in order
$R run                                    # every route, in queue order, until nothing is ready
$R run --max-routes 2                     # start at most two new routes, then stop
$R run --retry fig3_F3L_pre               # try a failed route again (attempt 2, a new stage folder and VAST name;
                                          #   a job that ran but whose collect failed is collected again instead)
$R status                                 # the queue table (the same as REGEN_QUEUE.md)
```

`run` takes a lock in the state folder, so only one queue runs per state folder. Leave it in a `tmux` session: a
route waits for its job (fig6_ft_dn takes about 9 h). If it stops (a crash, a reboot, Ctrl-C), run the same command
again: a route that was in flight comes first, and `go` resumes its recorded workload (or its upload, if it had not
been submitted). If a crash came between a submission and its being recorded, and a workload of that run is active,
the route is failed with that workload's id rather than submitted twice.

## What a route run does

1. **Plan**, twice, into `<state>/stages/<route>/`: `beaker_run.py plan <stage> <the route's plan> --dest vast
   --dest-name <queue date>_<route>_<release> --image latest`. The first plan measures the uploads; the second adds
   the job's free-space guard, `--min-data-free-gb` = uploads + `out_gb_est` + `--reserve-gb` (50). The uploads count
   because `/data` is FSx over S3: an uploaded file takes no FSx space (and is not in `df /data`) until the job first
   reads it and FSx restores the whole file. The plan must
   pass the dry run's checks (no rewritten CSV value names a workstation path, every input exists here) and must have
   resolved the release the VAST name was made with.
2. **Storage check**, before anything is uploaded: `aws s3 ls --recursive --summarize` of the workspace storage. The
   run folders it holds outside the five protected folders, plus this route's need (uploads + `out_gb_est`) and
   `--reserve-gb`, must fit in `--budget-gb` (default 380: on 2026-11-09 the jobs' `data free:` readings put `/data`
   at about 400 GB free with no queue run folder on it, down from about 540 GB two hours earlier; it is shared with
   other projects). A route that does not fit is **deferred** (its plan is kept) and the queue tries the next ready route;
   when nothing fits it stops. Inside the job, the guard checks the real free space (`df /data`) once more before it
   reads anything, and stops the job (exit 3) rather than fill the storage. The reading is kept in the state
   (`data_free_at_start`). The first route of a run folder fails here if the workspace already holds a folder of that
   name (it is not the route's). **Local disk**: the staging copy each VAST delivery downloads through is kept, so
   the copies add up over the queue; a route whose `out_gb_est` would leave less than `--local-min-free-gb` (150)
   free on `$BFS_REPRO_LOCAL_ROOT`'s disk (D:) is deferred too, until `repro_out.py remove-local` frees space.
3. **GPU slot**: wait until no workload of `ai1/aihub-cell-bioimage-suite2` is active (anyone's; the workspace has one
   slot), then `beaker_run.py go <stage> [--keep-storage]`; a route resumed before its submission was recorded
   waits for the slot too. A Beaker API error while waiting or polling is retried (20 times in a row at most), so
   it does not end a route whose job runs on. The output goes to `<state>/logs/<stage>.log`.
4. **Collect** (inside `go`), then **post**: the route's `post` commands run on the workstation's CPU
   (`CUDA_VISIBLE_DEVICES` empty), output in `<state>/posts/`. A failing post command is noted; it does not undo the
   delivery.
5. **Report**: `REGEN_QUEUE.md` (and a copy of the state) is rewritten after every step, in `<state>/queue_md/` and on
   VAST at `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/<queue date>_regen_queue/`. It links every route's run
   folder, its `REGEN_REPORT.md` and its Beaker workload, with its status. Each delivered run folder carries its own
   `REGEN_REPORT.md` (Beaker workload and job links), `RUN_INFO.json` and `SHA256SUMS`.

A failed route (plan, upload, job, delivery or verification) is marked failed, and the queue goes on with every route
that does not depend on it. Its dependents stay pending.

## What is deleted, and when

- **A route's own run folder on the workspace storage** (`s3://.../aihub-cell-bioimage-suite2/<run>/`), only by
  `beaker_run.py collect` and only after:
  - the download matched the job's `SHA256SUMS`, file by file;
  - the delivery to VAST was re-read and every file's sha256 matched the same list (plus `RUN_INFO.json` and
    `REGEN_REPORT.md`, which collect adds and lists);
  - `beaker_run.json` recorded `"delivery": {"verified": true}`.

  `clean` checks that record again, rebuilds the prefix from the checked run name (never empty, never outside the
  workspace, never one of `lattice_aics61_full`, `liberali_ft_v6`, `trt_cache`, `tvox_pipeline`,
  `zebrahub_zsns001_A_deblur_cpdino_ds2_cp2`, always with a trailing slash), and refuses if another plan's job ran in
  that folder after this one. Routes that share a run folder (`same_run_as`) keep it until the last of them is
  collected (`--keep-storage` for the others).
- **Kept**: the storage of a failed job (its logs are delivered to `<name>__FAILED`), of a failed or interrupted
  delivery, and of a route whose plan failed after an upload. Delete one of those only by hand, once you agree, with
  `beaker_run.py clean <stage> --abandon <run name>`. The driver never does.
- **Local staging copies** (approved by the author on 2026-11-09): the `_staging` copy each VAST delivery goes
  through (`$BFS_REPRO_LOCAL_ROOT/_staging/`, default `/mnt/d/BFS_repro/_staging/`) is deleted by
  `repro_out.py remove-local --dest vast --name <name> --verify-hash`, which re-reads every VAST file's sha256
  against the copy's SHA256SUMS and keeps the copy on any mismatch. The driver does this once the route is
  collected, its post commands have run, and every route that reads the copy is collected: a route reads it with
  `{local:<route>}` in its plan or posts, or names it in `reads_local:` when its posts find it another way (fig2_4's
  `post.py` reads copies through `regen_state.json`). A copy whose reader failed is kept for the retry; a failed
  `remove-local` is recorded (`local_remove_error`) and not tried again. `run --keep-local` keeps every copy. The
  log is `<state>/logs/remove_local.log`.
- **Never deleted by the driver or by `beaker_run.py`**: anything else local, anything on VAST
  (a destination that holds files is never written into; only the queue's own `REGEN_QUEUE.md` and
  `regen_state.json` are replaced), and any Beaker job or workload (the driver only reads other workloads' status).

## Two routes at once (`slots`)

One slot of `ai1/octo-hub-aws-l40s` is 1 GPU + 12 CPUs + 93.2 GiB, and the workspace's unallocated slot limit is 2.
beaker_run.py's default job (16 CPUs, 128 GiB) takes both, so a route runs alone unless its route entry says
`slots: 1`: the driver then plans it at `--cpus 12 --memory 90GiB`, and two such routes run at once (`run --slots 2`,
the default). Routes with large single inputs keep two slots: fig3_F3L_pre, the Figure 6 / S11 arms, the S1 chain,
the Table S3 tracking routes, s7_ctc, and the two fig2_4 routes that run the S3/S5 edge metrics. Each route runs in a
worker thread; the storage check reserves every route in flight at its whole need (uploads + outputs), the local-disk
check reserves their outputs, and a route submits only when the slots of the workspace's active workloads (a
workload of a route in flight holds that route's slots, any other two) plus those of routes still uploading leave
room for it.

## Adding routes

Put a new `routes/<group>.yaml` next to [`routes/validation.yaml`](routes/validation.yaml); `run` re-reads the folder
on every loop, so it can be added while the queue runs. That holds only while the running driver's own code
understands the file. A route file that uses a feature newer than the running `regen.py` needs the driver restarted on
the new commit first. For example, the ported routes need `{local:<route>}`, and they need validation.yaml first in
queue order; a driver started before 2026-11-09 has neither. Without the restart, that driver would leave
`{local:...}` unresolved, so those routes would fail their plans, and it would queue fig1_5_s7.yaml ahead of
validation.yaml. So the queue's checkout is moved only together with a restart.

To restart without stopping anything, wait until `queue.log` ends with `queue stopped:`. Then move the checkout and
start the driver again:

```bash
Q=/home/derekt/bfs_wt/regen_queue
git -C $Q fetch origin && git -C $Q checkout --detach origin/feat/reproducibility-workflow
cd $Q && setsid nohup /home/derekt/miniforge3/bin/python reproducibility/regen/regen.py run \
    >> /mnt/d/BFS_regen_beaker_20261108/queue.log 2>&1 < /dev/null &
```

To restart sooner, while a route's job runs on Beaker, do it only while that route's `go` is polling. Polling shows
as `<workload>: running` lines at the end of `logs/<route>.log`, before `collect` begins. Then stop the driver's
process group, which ends `go` as well. The driver was started with `setsid`, so its pid is the group id. The Beaker
job is not touched and keeps running:

```bash
kill -TERM -- -$(pgrep -o -f '^/home/derekt/miniforge3/bin/python reproducibility/regen/regen.py run')
```

Then run the three commands above. `regen_state.json` still records the route as `running` with its workload, so the
new driver takes it first, and `go` resumes polling that workload and collects it. Nothing is submitted twice.

The format:

```yaml
group: <short group id>
vars:                          # optional: ${NAME} in plan/post strings (regen.py --var NAME=VALUE overrides;
  P313: /mnt/f/...             #   a name not here is read from the environment)
routes:
  - name: <unique route name>  # names the stage folder, the log and the VAST folder (<date>_<name>_<release>)
    figures: [<figure labels>]
    after: [<route names that must be collected first>]          # optional
    same_run_as: <earlier route with the same --run>              # optional: share its run folder, in order
    plan: [<beaker_run.py plan arguments, as the guide prints them, WITHOUT --dest/--dest-name/--image/--min-data-free-gb>]
    upload: <notes on inputs and sizes>                           # for people; plan measures the real sizes
    out_gb_est: <GB the job writes to out/>                       # storage need; default: the upload size
    gpu_hours_est: <number>
    post: [<workstation shell commands after collect>]            # optional; {local} = the kept local copy,
                                                                  #   {out} = the delivered VAST folder
```

- `{stage:<route>}` in a plan argument is that route's stage folder, for a plan that starts from an earlier plan's
  rewritten file list (S1 runs 3 and segment).
- `{local:<route>}` in a plan argument or a post command is the local copy that route's collect kept (its VAST
  delivery's staging folder, `regen_state.json`'s `local_copy`), for a route that uploads an earlier route's outputs
  or a post that compares several routes (`fig6_hoct`, `s10c_segment` in
  [`routes/fig6_s10_s11.yaml`](routes/fig6_s10_s11.yaml); `s1_megaseg`, `fig7_feat_den` in
  [`routes/fig7_s1.yaml`](routes/fig7_s1.yaml)). Name that route in `after`. A plan naming a route with no local
  copy yet fails before uploading anything (and one whose copy `repro_out.py remove-local` deleted fails its plan
  check, `upload not found here`); a post that cannot resolve it is recorded as not run. `plan-all` delivers
  nothing, so give such a value through a `vars` entry and override it there with `--var` (for example the local
  regeneration's folder); `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/plan_all_full_v2.40.0.out` shows the overrides used.
- Routes that share a `--run` must name the first of them in `same_run_as`; the last one collected cleans the folder.
- Queue order: `validation.yaml`'s routes first, then the other files by name, each in file order, with every route
  after its `after` and `same_run_as` routes; a group file therefore never moves a validation route.
- A job body that `plan` cannot express goes in a script with `--script` (see [`scripts/`](scripts/) and
  [`../common/BEAKER.md`](../common/BEAKER.md#steps)); a public input with no local copy with `--upload-url`.
- Check a new file with `regen.py list` (it reports route-file errors) and `regen.py plan-all [--only a,b]`.

## The validation routes

[`routes/validation.yaml`](routes/validation.yaml) holds the routes tested on Beaker on 2026-10-31/11-01
([`../regen_main/beaker/README.md`](../regen_main/beaker/README.md)), as
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_all.sh` plans them, without Figure 5 from raw (not run
on Beaker; the workstation run is used) and without the S8/S9 scaling benchmarks (their archived records are kept).
Each change from the dry-run script comes from the guide's current command or the tested record, and is written at
the top of the file:

- F2-L and F3-L preprocessing (and Figure 1 panel B, whose pin is the F2-L pin) use the final main pins
  `regen_main/preprocessing/pins/F2-L_main.csv` and `F3-L_main.csv`, because the paper pins do not reproduce the
  published z-attenuation on main. `F3-L_main.csv` is **one pass in place of the paper's two pins**, so the dry run's
  two `fig3_F3L_*` plans are one route, `fig3_F3L_pre`: **13 routes**, not 14.
- The Figure 2/3/4 segmentation routes use the four-column pin copies the tested runs used (`bfs batch` refuses the
  two-column pins).
- S10 A uses `label_free_model_dir=models/labelfree` and the tested `seg_tile_grid=anchored`,
  `seg_roi_extend_dim_edges=True`.
- S1 uses the compat CSVs, streams the raw ND2 from its FMS URL (`--upload-url`; the cluster gets HTTP 403 for it),
  and runs run 3 through [`scripts/s1_run3.sh`](scripts/s1_run3.sh), which moves run 1's label-free C2/C3 aside first.

Dependencies are data dependencies only: `s1_run1` → `s1_run3` → `s1_segment` (one run folder), and `fig6_ft_dn`
(8.7 h) after `fig6_window`, its smoke test. The Figure 2/3/4 segmentation routes read the archived stage images on
F:, not the preprocessing routes' outputs, so a failed preprocessing route does not hold them up. Figure 1 panel B
and Figure 2 F2-L are the same run (same pin content, same file-list content); run both only if you want the
duplicate. About 22 GPU hours in all.

`fig3_F3L_pre` is the storage-critical route: 261 GB of inputs plus about 125 GB of outputs, 436 GB with the
reserve. The default budget (380 GB) defers it; raise `--budget-gb` for it only when the recent `data free:`
readings show at least about 450 GB free with nothing of the queue's on `/data`. Its job's guard needs 436 GB free.
(From 2026-11-09 to 2026-11-10 the guard counted only the outputs, 175 GB. Attempt 2 then started with 274 GB free,
and every FSx restore of its 256 GB ND2 failed after about 15 minutes with `[Errno 61] No data available`; no scene
was preprocessed, and the job was cancelled.) If the guard stops the job, its 261 GB of inputs stay on the
storage (a failed route's storage is kept) until you delete them with `clean --abandon fig3_F3L`, so check the
recent `data free:` readings in `<state>/stages/*/beaker.log` (`regen.py status` shows them) before letting the queue
reach it, or run it with `--only fig3_F3L_pre` at a quiet time.

## What was tested (2026-11-08, nothing submitted)

- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/plan_all_v2.40.0.out`: `regen.py plan-all` on release v2.40.0
  (`derekt/bfs2-gpu-v2-40-0`): **13/13 routes pass** — beaker-py parses every spec, no rewritten CSV names a
  workstation path, every input exists here (the `\\allen` inputs through the symlink tree over the downloaded FMS
  copies; the S1 ND2's URL answers with its 75,098,226,688 bytes).
- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen/selftest_regen.out`: [`selftest_regen.py`](selftest_regen.py), the queue logic with every
  Beaker, storage and VAST call replaced (route-file validation, order, failure isolation, `--keep-storage` for
  shared run folders, storage deferral, retry, resume of an in-flight route, `--max-routes`; since the 2026-11-08
  audit, 33 checks: the GPU slot before every submission, an existing run folder, the local-disk deferral, a
  retry that resumes a submitted job's collect, an unexpected error in one route).
- `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/selftest_cleanup.out`: when `beaker_run.py` deletes a run folder
  (118 checks; [`../common/BEAKER.md`](../common/BEAKER.md#what-was-tested)).

Not tested: a route on the cluster through the driver (the first `run` will be), the VAST copy of
`REGEN_QUEUE.md` (tested against a local folder with the same robocopy call).
