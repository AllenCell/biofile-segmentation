# Running a guide's BFS steps on Beaker

Each guide that has a `bfs batch` step can run it three ways: in the GUI, headless (`bfs batch` on a
workstation), or on Beaker, where the same `bfs batch` call runs inside the BFS image on an AI Hub cluster. The
Beaker route uses the same project CSV and file list as the headless route. [`beaker_run.py`](beaker_run.py) only
rewrites the paths they hold, uploads the inputs and submits the job, so the parity argument the guides make for
GUI against `bfs batch` carries over unchanged. The guides whose published outputs came from job runners or
benchmark harnesses (CTC, the graphical abstract, the S5 boundary metrics and `regen_main/`) have no `bfs batch`
step and so no Beaker route. Every guide's tier-1 figure build is CPU-only and runs wherever the figures repo's
environment does.

## What you need

- A Beaker account in organisation `ai1` with access to workspace `ai1/aihub-cell-bioimage-suite2`, which is also
  the budget. beaker-py 2.8 or later; the Go `beaker` CLI is not needed. On this workstation beaker-py is in conda
  base (`/home/derekt/miniforge3/bin/python`) and the token is in `~/.beaker/config.yml`.
- The `aws` CLI with a profile named `aihub-storage`, made from the workspace's storage keys (secrets
  `WS_FOLDER_ACCESS_KEY_ID` and `WS_FOLDER_SECRET_ACCESS_KEY`). The workspace storage is
  `s3://octo.hub.workspaces/workspaces/aihub-cell-bioimage-suite2/`; a job sees it through FSx as `/data`.
- A BFS checkout. Run the helper from its root: `plan` imports `bfs2.beaker` from it to write the spec.
- Every input the CSV and the file list name, readable where you run `run`:
  - processed inputs (preprocessed stacks, masks, checkpoints, harness folders) on the VAST mount, under
    `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` (on Windows `\\allen\aics\bfs\BFS_paper_2026`;
    [QUICKSTART.md](../QUICKSTART.md#the-vast-archive) says how to mount it);
  - raw ND2s and black references from their public S3 URLs (`--upload-url`, below; `fetch_raw.py list` prints
    them);
  - the Figure 5 lattice series only from `\\allen\aics\lumenoid`, mounted with `--alias '\\allen=<mount>'`.
- The settings of [`repro_settings.env`](repro_settings.env), in particular `BFS_REPRO_VAST_MOUNT`,
  `BFS_REPRO_LOCAL_ROOT` and `BFS_REPRO_ENV_BASE` (the Python with beaker-py).

## Inputs come from the VAST archive

A Beaker job cannot read a workstation disk or the VAST share. `plan` therefore lists every file the CSV and the
file list name, and `run` uploads each one to the workspace storage on S3 (`inputs/<its name>`), from the VAST mount
for a processed input or from its public URL for a raw file. `plan` refuses a rewritten CSV that still names a
workstation path. The guides' Beaker commands and the routes in [`../regen/routes/`](../regen/README.md) name their
inputs at their archive paths, `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/<group>/<kind>/…`. A recorded parameter CSV or
file list that names a workstation path (`F:\…`, `/mnt/d/…`) is resolved to its archive path through
[`vast_paths.tsv`](vast_paths.tsv) (`python3 -I repro_settings.py vast '<path>'`), and a path the archive does not
hold is an error, not a fallback to the drive.

## The image

**By default every plan uses the image of the latest BFS release.** `--image latest` (the default) asks GitHub
for the newest release of `derekthirstrup/BFS` and uses the Beaker image made from it,
`<beaker user>/bfs2-gpu-<tag>` with the tag's dots as dashes (v2.40.0 → `derekt/bfs2-gpu-v2-40-0`). A regeneration
started after a release therefore runs that release with no edit to any command. `plan` stops, and names the command
to run, if Beaker does not hold that image yet, or holds only a record whose upload never finished:

```bash
python reproducibility/common/beaker_run.py image            # the latest release; --tag vX.Y.Z for another
```

`image` finds the commit the GHCR image `ghcr.io/allencell/bfs2-gpu:<version>` was built from (the commit tag
on the same package version) and checks it against the release: it must be the release commit, or a descendant
whose changes are only the release workflow's follow-ups (`install/requirements/`, `THIRD_PARTY_NOTICES.md`,
`docs/`, `CHANGELOG.md`). v2.40.0's image is built at `f0dec5b6e`, two such commits after the release commit
`af631657c`. It then pulls the image with podman if it is not local (the GHCR package is private, so the cluster
cannot pull it itself), uploads it with beaker-py through podman's Docker API socket, and writes both commits into
the image's description. Each plan records the release, its commit and the image id in `beaker_run.json`, and the
delivered run folder carries them in `RUN_INFO.json`.

Pass a Beaker image name to pin an older image, for example to repeat a recorded run exactly:
`--image derekt/bfs2-gpu-main-df2b8ce56` is the image every run below used.

**The image the recorded runs used is `derekt/bfs2-gpu-main-df2b8ce56`** (the default until 2026-11-07), BFS main `df2b8ce56` (v2.39.0), which includes #864 (the
TensorRT fp16 export fix behind the Figure 2–4 republish). It is the release image
`ghcr.io/allencell/bfs2-gpu:2.39.0` (podman id `0c99b2f80bf0`), uploaded on 2026-10-31
(`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/regen_main/beaker/beaker_image_upload.out`). Its
`bfs2/*.py` hash is `90147164ca2738b1`, the same as a checkout of `df2b8ce56`; the release commit and `df2b8ce56`
differ only in dependency lock files. Its models, Cellpose 3 environment and `NVIDIA_REQUIRE_CUDA` are the ones in the
table below. Every guide's Beaker route ran on it on 2026-10-31/11-01
([`../regen_main/beaker/`](../regen_main/beaker/README.md)), and it is `beaker_run.py`'s default.

The first image, `derekt/bfs2-gpu-main-568fced4e`, is BFS main `568fced4e`. It includes #848 (mitotic mask
correction) and #857 (`seg_roi_extend_dim_edges`) but predates #864. It was built on 2026-10-28 from a checkout of
that commit with

```bash
bash scripts/docker_build.sh --models-dir /mnt/c/dev/models --tag main-568fced4e   # podman; 25.6 GB, id bdbb9c7a31d3
```

and uploaded with beaker-py (`Beaker.image.create`, through a podman API socket; see
`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_image_upload.out`). `docker.yml` builds images only for release tags, so CI has
no image of a main commit between releases. Checked in the image on the CPU (`podman run --entrypoint bash`; the
image's entrypoint is `bfs`):

| Check | Result |
|---|---|
| `bfs2/*.py` (sha256 of the sorted per-file sha256 list) | `eb954eef11afc2c0`, the same as a checkout of `568fced4e` (`df2b8ce56` image: `90147164ca2738b1`) |
| `/app/cellpose_cache/denoise_cyto3` | `2d78729118f7…`, the copy the Figure 6 projects used |
| `/app/models/segmentation_models/nuclei/H2B_3D_compare_cpdino` | `614022963be8…`, the S10 checkpoint; also the nuclear model of the Figure 3/4 pins |
| `/app/models/segmentation_models/cell/cpsam_20250930_083829` | `f9807c3daf11…`, the cell model the Figure 2 pins name |
| Cellpose 3 environment | `/app/.venv-cp3/bin/python`, cellpose 3.1.1.3 |
| `NVIDIA_REQUIRE_CUDA` | `cuda>=13.0` (set by the image since #845) |

To run another commit, build its image the same way from a checkout of it and upload it:

```bash
podman system service --time=0 unix:///run/user/1000/podman/podman.sock &
DOCKER_HOST=unix:///run/user/1000/podman/podman.sock python - <<'EOF'
import docker
_env = docker.from_env
docker.from_env = lambda **kw: _env(timeout=7200, **kw)   # a 25 GB push outlasts the 60 s default
from bfs2.beaker.client import beaker_client
with beaker_client("ai1/aihub-cell-bioimage-suite2") as b:
    ws = b.workspace.get("ai1/aihub-cell-bioimage-suite2")
    b.image.create("bfs2-gpu-main-<sha>", "ghcr.io/allencell/bfs2-gpu:main-<sha>", workspace=ws,
                   budget="ai1/aihub-cell-bioimage-suite2")
EOF
```

`scripts/docker_build.sh` also re-tags the local `bfs2-gpu:latest`; point it back if something else uses it.

## Steps

```bash
cd <BFS checkout>
B="python reproducibility/common/beaker_run.py"        # a Python with beaker-py
# 1. Make <proj>/configs/processing_parameters.csv as the guide's headless route does (set_params.py or a copy),
#    or pass the pinned CSV itself when that route only copies it: plan never edits its input.
# 2. Plan (dry run: nothing is uploaded or submitted). Read the uploads, their sizes and rewrites.tsv.
#    --dest local (default) or vast says where the finished outputs go (below).
$B plan <stage>/<name> --run <name> --params <csv> --filelist <file list> --stages <stages> [--stages <next>] \
    [--upload <file or folder> ...] [--upload-row <key> ...] [--upload-from-filelist] \
    [--project-dir <folder>=<path in the project> ...] [--set key=value ...] [--add key=value ...] \
    [--dest local|vast] [--dest-name <folder name>]
# 3. One command for the rest: upload, submit, wait for the job, deliver and verify its outputs, then delete the
#    run's storage.
$B go <stage>/<name>
# or the same in steps:
$B run <stage>/<name>                       # upload, wait for S3 -> FSx (150 s), submit
$B status <stage>/<name>                    # also writes <stage>/<name>/beaker.log
$B collect <stage>/<name>                   # after the job: deliver to --dest, verify, then delete the storage
```

`fetch <stage> <local folder>` still copies a finished job's outputs without delivering or deleting anything.
`clean <stage>` deletes a run's storage by hand only when that stage's `beaker_run.json` records a verified delivery
(below); a run that will not be delivered (a failed one, say) is deleted with `clean <stage> --abandon <run name>`,
an explicit author's step that `collect`, `go` and `reproducibility/regen/regen.py` never take.

Five `plan` options cover job bodies and inputs the flags above cannot express. Without them `job.sh` is byte-identical
to before (checked on 18 combinations of stages, batch arguments and run names):

- `--script <repo-relative bash file>` runs that script in place of the `bfs batch` calls, with `DATA`, `JOB`,
  `PROJ`, `OUT`, `CSV`, `FILELIST`, `STAGES` and `BATCH_ARGS` set; the script's text is embedded in `job.sh` (the
  image has no `reproducibility/` folder). For several `bfs batch` calls, a loop over cases, or a step between runs
  such as S1 run 3's move of run 1's label-free files ([`../regen/scripts/s1_run3.sh`](../regen/scripts/s1_run3.sh)).
- `--min-data-free-gb N` makes the job log `data free: <bytes>` and stop (exit 3, `FAILED_beaker_<stage>`) before it
  reads anything when the shared storage has less than N GB free. Inputs are restored to FSx lazily, during the job,
  so N should cover the inputs as well as the outputs (the 2026-11-07 F3-L run failed at 15/25 scenes when other
  users filled the storage mid-run).
- `--upload-url <https URL>` makes `run` stream a public file (an FMS S3 copy) into `inputs/<its name>` with no local
  copy, and check its size against the URL's Content-Length; every CSV or file-list cell that names the URL is
  rewritten to that `/data` path. The S1 raw ND2 goes up this way.
- `--upload-subset <local folder>=<list file>` uploads the folder as `--upload` does (`inputs/<its name>`, the same
  path rewrites) but only the files the list names, one path per line relative to the folder (`#` comments and
  blank lines skipped; no `..` and no glob characters, since `run` hands them to `aws s3 sync --exclude '*'
  --include <file> ...`). `plan` measures only those files and stops if one is missing; `run` lists the uploaded
  folder afterwards and checks that each listed file arrived at its local size. The Figure 7 feature routes upload
  the 526 images of the 263 masked scenes this way, out of stage folders that also hold C3 and 116 unmasked scenes
  ([`../regen/routes/fig7_s1.md`](../regen/routes/fig7_s1.md)).
- `--upload-tree <list file>` is for a `--script` that runs a harness whose own tables name workstation paths: `run`
  uploads every absolute path the file lists (one per line, `#` comments; files or folders, none inside another) to
  `inputs/tree<the same path>`, through a folder of symlinks in the stage folder and one `aws s3 sync` (no
  `--delete`), and the script links each one back at its workstation path inside the container. `plan` counts the
  listed paths' sizes into the upload total (so the storage check and the job's guard see them), refuses relative or
  unnormalized paths, and rewrites a CSV or file-list cell that names a listed path like any other upload. The
  Figure 2–4 republish routes use it ([`../regen/routes/fig2_4.md`](../regen/routes/fig2_4.md));
  [`selftest_upload_tree.py`](selftest_upload_tree.py) checks it (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/selftest_upload_tree.out`).

`--upload-subset` and `--upload-tree` can be given together (an `--upload-subset` folder named `tree` is refused, as
an `--upload` one is).

`plan` also refuses a stage folder that was already submitted, and a `--run` that names one of the workspace's
protected folders (`lattice_aics61_full`, `liberali_ft_v6`, `trt_cache`, `tvox_pipeline`,
`zebrahub_zsns001_A_deblur_cpdino_ds2_cp2`).

What `plan` changes, all listed in `rewrites.tsv`:

- every path covered by an `--upload`, `--upload-row`, `--upload-from-filelist` or `--project-dir` becomes its
  `/data/<run>/...` form, in the CSV and in the file list (Windows `D:\...`, WSL `/mnt/d/...` and, with `--alias`,
  `\\server\...` spellings all match);
- `project_root`, `raw`, `file_list_csv` and `csv_filepath` name the project on the node's own disk
  (`/tmp/bfs_job/project`, `--job-scratch`); the GUI's debug auto-load rows are cleared;
- every `*gpu_device` and `*gpu_devices` row becomes `0` (a job gets one GPU) and `denoise_cuda_visible_devices`
  is cleared;
- `cp3_python` becomes `/app/.venv-cp3/bin/python` and `cp3_env_path` is cleared;
- every non-blank `*trt_cache_dir` row points into `/tmp/bfs_job/trt_cache/`, and so does `BFS2_TRT_CACHE_DIR`.

`plan` stops if any row or file-list cell still names a local path. `--allow-local` turns that into a warning. The
guides use it only for runs that start from folders already in the project (segment-only, track-only), where
`bfs batch` uses the file-list path for its file name and never opens it (`BFS2CLI.batch`, `bfs2/cli.py`).
Parameter rows such a run never reads (`br_path`, `bead_path`, `cls_model_file`) are cleared with `--set key=`.

The job runs each `--stages` value as one `bfs batch <csv> <file list> --stages <s> --output-dir
/tmp/bfs_job/project`, in order. Several plans may share one `--run` (two preprocessing pins in order, for
example): finish every plan but the last with `go --keep-storage` (or `collect --keep-storage`), so the next job
starts from its outputs; the last plan's `go` delivers the whole project and deletes the run.

## Where the outputs go

**On the cluster, a run holds the shared storage only while it is in flight.** Before this change every output,
and the TensorRT caches, were written to the shared workspace storage and stayed there until someone ran `clean`;
the storage filled up. Now:

1. `run` first claims the run folder: it creates `<run>/BFS_RUN_OWNER.json`, or joins a folder that holds one (a
   later plan of the same run, a resumed upload). A folder of that name that exists without it is another user's or
   another tool's: `run` refuses to write into it, and `clean` refuses to delete it. Then it uploads the inputs
   (`/data/<run>/inputs/`) and the rewritten project (`/data/<run>/project/`).
2. The job copies the project to `/tmp/bfs_job/project` on the node's own disk, runs every stage there with the
   TensorRT caches beside it, writes `SHA256SUMS` over the finished project, copies the project once to
   `/data/<run>/out/project/`, writes `out/DONE_beaker_<stage>` and deletes its scratch (`rm -rf` of
   `--job-scratch`, which `plan` accepts only as a normalized absolute path of two or more components that is not,
   does not hold and is not inside `/data`). A job that fails copies
   only its logs, configs and performance reports, and writes `out/FAILED_beaker_<stage>` with the exit code.
3. `collect` (or `go`, which waits for the job first) downloads `out/project` until it holds the job's own
   `SHA256SUMS` and every file that lists (FSx exports file by file, so the DONE marker can reach S3 first; it
   syncs again every minute for up to 30 minutes, `BFS_EXPORT_WAIT_S`, and never writes a `SHA256SUMS` of a partial
   download), checks every file against it (a mismatched file is fetched once more by name, then the collect fails),
   adds
   `RUN_INFO.json` and `REGEN_REPORT.md`, and delivers the folder to `--dest` with [`repro_out.py`](repro_out.py),
   which re-reads every delivered file and checks its sha256 (`--verify-hash`; on VAST with PowerShell 7's parallel
   `Get-FileHash`). Only then does it record `"delivery": {"verified": true, ...}` in `beaker_run.json` and delete
   what the run put on the shared storage (`<run>/`: inputs, project, outputs).
4. Nothing is deleted when the download, the delivery or the check fails, with `--keep-storage`, or when the job
   failed: a failed job's logs, configs and report are delivered to `<dest name>__FAILED` and its storage is kept.
5. `clean` (which `collect` calls) deletes only `s3://.../<run>/`, with the trailing slash, rebuilt from a checked
   run name: never empty, never outside the workspace, never a protected folder, never different from the
   `s3` field of `beaker_run.json`. It refuses without a verified delivery of this stage, and when another plan's
   job ran in the same run folder after this one (its `DONE_`/`FAILED_` marker is newer), when the folder holds no
   `BFS_RUN_OWNER.json`, and when `aws s3 ls` fails (an error is never read as an empty folder). It records
   `clean_started_utc` before the `aws s3 rm`, so a delete that broke half way is finished by the next `collect`.
6. `collect` resumes after an interruption: it records its phase in `beaker_run.json` (`"collect"`), re-syncs only
   into the staging folder it recorded, and finishes a delivery it had started; a second `collect` after a verified
   delivery does nothing but finish an unfinished clean. A destination that already holds files is refused before
   `"delivering"` is recorded, so a resumed delivery only ever adds to its own partial copy, and the staging
   `SHA256SUMS` must still start with the job's own list (its sha256 is recorded at the download).

**Every run's `REGEN_REPORT.md`** names the release, its commit and the image; links the Beaker workload
(`https://beaker.org/ex/<workload>`), the job and the workspace
(<https://beaker.org/orgs/ai1/workspaces/aihub-cell-bioimage-suite2>); gives the times, exit code, resources and
stages; lists every input with where it was uploaded from and its source of record; and summarizes the outputs.
A failed run's report ends with the last lines of the job log. A copy stays beside the plan.

**`--dest local`** delivers to `$BFS_REPRO_LOCAL_ROOT/<dest name>` on the machine that runs `collect`.
**`--dest vast`** delivers to `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_runs/<dest name>` (`$BFS_REPRO_VAST_ROOT`): the download goes to
`$BFS_REPRO_LOCAL_ROOT/_staging/` first, is copied to the share and checked file by file. The local copy is
kept until the author agrees to `repro_out.py remove-local`, which checks the VAST copy again before deleting it. `<dest name>` defaults to `<date>_<run>_<release>`, for example `2026-11-07_fig6_window_v2.40.0`;
`--dest-name fig6/window_v2.40.0` groups runs by figure. A destination that already holds files is never
written into. The workstation's own (headless) runs use the same two destinations through
`repro_out.py run` ([README](../README.md#where-a-run-writes-the-workstation-or-vast)).

The node's local disk is the container's own filesystem; its size is not published for these clusters, so each
job logs it (`job scratch:` in `beaker.log`). Point `--job-scratch` elsewhere if a cluster mounts a larger local
volume.

## Limits

- **One GPU slot per workspace.** A job queues while another workload in `ai1/aihub-cell-bioimage-suite2` holds
  it; the scheduler says `using 1/1 allowed allocated slot`. Clusters: `ai1/octo-hub-aws-l40s` (L40S 46 GB) and
  `ai1/octo-hub-aws-h200`. Both were full on 2026-10-28 (L40S 8 running and 25 queued, H200 32 and 67).
- **The storage is shared, institute-readable and nearly full.** Upload only what the run reads: `plan` prints
  each upload's size, and `--zarr-timepoints A-B` uploads only frames A-B of an OME-Zarr v3 input (all metadata,
  and the chunks `*/c/<A-1..B-1>/*`). `go` and `collect` delete the run once its outputs are delivered; a run's
  peak use is its inputs plus one copy of its finished outputs, no longer every intermediate and engine. A new run from raw for Figure 5
  would upload about 770 GB, which the storage cannot take.
- **A different GPU builds its own TensorRT engines.** Engines live in folders named after the GPU model
  (`trt_engines_<GPU>_<sm>`), so a cluster GPU never reuses a workstation's plans. Masks made through a rebuilt
  engine are not expected to be byte-identical to a workstation run. The CPU-only steps (crop, offset) are.

## What was tested

- **The output options and the storage lifecycle, off the cluster** (2026-11-07):
  [`selftest_outputs.py`](selftest_outputs.py), recorded in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/selftest_outputs.out`. It plans a
  two-stage job with the real `plan`, runs the generated `job.sh` with stand-in `bfs` and `python` commands against
  a fake `/data` and node scratch (once succeeding, once failing in the second stage), runs `collect` against a
  stand-in `aws` that maps the workspace bucket onto that fake `/data`, and delivers a folder to
  `\\allen\aics\bfs\_repro_out_selftest\` with robocopy, checks it by size and sha256, keeps the local
  copy, then removes it with `remove-local` (which re-checks the VAST copy) and deletes the test folder. 30 checks
  pass. Not tested: a job on the cluster with the new script (the node scratch's size and the FSx export of
  `out/` are unchanged paths of the old flow, but have not run in this form).

- **When the storage is deleted, off the cluster** (2026-11-08): [`selftest_cleanup.py`](selftest_cleanup.py),
  recorded in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/selftest_cleanup.out`, 62 checks against the same stand-ins: the protected
  and malformed run names; clean refused before a delivery; a download that does not match `SHA256SUMS` keeps the
  storage; a failed job keeps it (and `--abandon` must repeat the run name); an interrupted download resumes into
  its own staging folder, verifies and then cleans; two plans of one run (the first keeps the storage, its clean is
  refused once the second has run, the second cleans); a sibling folder with the same leading letters and the
  protected folders survive; the free-space guard and `--script`. After the audit of the same day, 118 checks: also
  a job scratch that is or holds `/data` (`//data`, `/tmp/../data`, `/`); a folder of the run's name that `run`
  did not create is neither written into nor cleaned; an `aws s3 ls` error stops clean; a `SHA256SUMS` or a listed
  file not on S3 yet fails collect (no `SHA256SUMS` is written from the partial download), and collect delivers once
  they arrive; a changed staging `SHA256SUMS` is refused; a delivery into a VAST folder (a stand-in mount here) that
  already holds files is refused, twice, without touching it; a crash between the copy and its check resumes, a
  same-size corrupted copy is caught; an interrupted `aws s3 rm` is finished by the next collect.
  `selftest_outputs.py` passes on the new code too
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/selftest_outputs_2026-11-08.out`, without its `--vast` step).
- **Every guide's Beaker command in plan mode on the latest-release default** (2026-11-07): the same script with
  `--image latest`, which resolved v2.40.0 (`derekt/bfs2-gpu-v2-40-0`, uploaded by `image` that day), recorded in
  `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_v2.40.0.out`. All 15 plans pass, and every CSV names the node scratch
  (`/tmp/bfs_job/project`) for the project and `/data/<run>/inputs` for the inputs.
- **Every guide's Beaker command in plan mode**, as its README prints it: `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_all.sh`,
  recorded in `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_dryrun_all.out`. All 15 plans pass: beaker-py parses every spec, and
  no rewritten CSV names a local path. The file lists of the five segment-only and track-only runs keep theirs, by
  design. The routes that start from an ND2 list their `\\allen` uploads as not found, because the share is not
  mounted on this workstation.
- **The image**, on the CPU (table above).
- **A run on Beaker: the Figure 6 window** (T95–T115, the denoised arm), whose GUI and headless runs are
  byte-identical (`../fig6_liberali/gui_parity/`). Workload `01M61TBE1SWC9RA92PNMR2YQTS` ran on 2026-10-28 on
  `ai1/octo-hub-aws-l40s` with the image above and succeeded (exit 0). Against the headless run
  (`$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/reproduction_guide_records/BFS_PR841_4074fbfcf/reproducibility/common/beaker_window_test.out`):
  - the raw crop (`FixedOffsetCorrected_Crop`) is byte-identical, 42/42 files;
  - the denoised images differ (max 206 ADU), because the L40S builds its own TensorRT engines;
  - the masks differ in 1.8 × 10⁻⁴ of their voxels and the tracked masks in 1.2 × 10⁻⁵;
  - every frame holds the same objects with the same track ids, and the lowest overlap of one track's mask between
    the two runs is IoU 0.96 (14 objects below 0.99): boundary pixels, not different tracking.

  That run uploaded its inputs as `0_<name>`, so its files were paired with the prefix removed; the helper now keeps
  each input's own name (it numbers only inputs that share a name), and a Beaker run's files match a local run's.
  To repeat it:

  ```bash
  R=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen
  $B plan <stage>/fig6_window --run fig6_window --stages preprocess,segment --stages track \
      --params $R/window_headless/configs/processing_parameters.csv --filelist $R/window_headless/paths_csv/file_list.csv \
      --upload $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/liberali_datasets/W1-P11/roi00/fused.ome.zarr --zarr-timepoints 95-115 \
      --upload $R/fig6_ft_dn/models/liberali_cpsam_v5_epoch_0070          # 1.81 GB
  $B run <stage>/fig6_window; $B status <stage>/fig6_window              # until STATUS_SUCCEEDED
  $B fetch <stage>/fig6_window <work>/window_beaker
  python reproducibility/fig6_liberali/run/cmp_runs.py $R/window_headless <work>/window_beaker
  $B clean <stage>/fig6_window
  ```

  `cmp_runs.py` compares every preprocessed image, mask and tracked mask pixel for pixel, the tracks, and the CSV
  rows (the path rows differ by construction). Expect the raw crop (`FixedOffsetCorrected_Crop`) to be identical.
  Denoised images, masks and tracks are not expected to be identical, because the cluster GPU builds its own
  TensorRT engines.
