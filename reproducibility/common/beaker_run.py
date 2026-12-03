"""Run a guide's headless `bfs batch` steps on Beaker, from the same project CSV and file list.

    python beaker_run.py image  [--tag vX.Y.Z]   # make sure Beaker holds the image of the latest (or given) release
    python beaker_run.py plan   <stage dir> --run <name> --params <csv> --filelist <csv> --stages <s> [--stages <s> ...]
                                [--upload <local path> ...] [--upload-row <key> ...] [--upload-from-filelist]
                                [--project-dir <local folder>=<path in project> ...]
                                [--alias <CSV spelling>=<local path> ...] [--zarr-timepoints A-B]
                                [--set key=value ...] [--add key=value ...] [--batch-arg ...] [--allow-local]
                                [--upload-url <public URL> ...] [--script <repo-relative script>]
                                [--min-data-free-gb N] [--upload-tree <list file> ...]
                                [--upload-subset <local folder>=<list file> ...]
                                [--dest {local,vast}] [--dest-name <name>] [--job-scratch <dir>]
                                [--image latest|<beaker image>] [--cluster ...] [--priority ...]
    python beaker_run.py go     <stage dir>     # run, wait for the job, collect: one command per job
    python beaker_run.py run    <stage dir>     # upload the inputs and the project, wait for FSx, submit
    python beaker_run.py status <stage dir>     # workload status; also saves the job log to <stage dir>/beaker.log
    python beaker_run.py collect <stage dir>    # after the job: deliver to --dest, verify every sha256, then clean
    python beaker_run.py fetch  <stage dir> <local project dir>   # copy the outputs back without delivering
    python beaker_run.py clean  <stage dir>     # delete s3://.../<run>/, only after collect verified the delivery

**Image.** `--image latest` (the default) resolves the newest release of derekthirstrup/BFS on GitHub and uses
the Beaker image built from it, `<beaker user>/bfs2-gpu-<tag with dots as dashes>` (v2.40.0 ->
`bfs2-gpu-v2-40-0`). `plan` stops if Beaker does not hold it yet; `image` uploads it from
ghcr.io/allencell/bfs2-gpu:<version> (pulled with podman if needed; the GHCR package is private, so the
cluster cannot pull it itself) after checking that the image's revision label is the release commit. Pass a Beaker
image name to pin an older one, e.g. to repeat a recorded run exactly. The release, its commit and the image id are
recorded in <stage dir>/beaker_run.json, in the delivered folder's RUN_INFO.json, and in its REGEN_REPORT.md,
which also links the Beaker workload and job.

**Storage.** The shared workspace storage (s3://octo.hub.workspaces/workspaces/aihub-cell-bioimage-suite2/<run>/,
which a job sees as /data/<run>/) holds a run only while it is in flight:
  inputs/<name>   one per --upload (read by the job in place)
  project/        the rewritten configs, the file list and the --project-dir folders (copied to the job at start)
  out/project/    the finished project with SHA256SUMS, written once by the job when it ends
  out/DONE_beaker_<stage> or out/FAILED_beaker_<stage>
The job copies project/ (and a previous plan's out/project/, for runs that chain plans) to --job-scratch on the
node's own disk, runs every `bfs batch <csv> <file list> --stages <s> --output-dir <scratch>/project` there,
with the TensorRT caches in <scratch>/trt_cache, writes SHA256SUMS, copies the project to out/ and deletes the
scratch. A failed job copies only its logs and configs. `collect` then downloads out/project, checks SHA256SUMS,
adds RUN_INFO.json and REGEN_REPORT.md (with the Beaker workload and job links), delivers the folder with repro_out.py
(--dest local: $BFS_REPRO_LOCAL_ROOT/<dest name>; --dest vast: \\\\allen\\aics\\bfs\\BFS_paper_2026_not_released\\reproduction_runs\\
<dest name>; the local copy it went through is kept until `repro_out.py remove-local`), re-reads every delivered
file and checks its sha256 against the job's SHA256SUMS, records that in beaker_run.json ("delivery"), and only
then deletes the run from the workspace storage. If the download, the delivery or the check fails, nothing is
deleted. A failed job's logs and report go to <dest name>__FAILED and its storage is kept (no output was delivered).
`clean` deletes only s3://.../<run>/ of a run whose beaker_run.json records a verified delivery, and never one of
PROTECTED_RUNS; `clean --abandon <run>` is the author's explicit override for a run that will not be delivered.
`go` does run, waits, and collect. `collect` resumes after an interruption: it re-syncs into the staging folder it
recorded, and finishes a delivery it had started.
Several plans may share one --run (two pins in order): give every plan but the last `collect --keep-storage` (or
`go --keep-storage`), so the next one starts from its outputs.

**Job bodies `plan` cannot express otherwise** (all off by default; without them job.sh is unchanged):
  --script <repo-relative file>  runs that bash script in place of the `bfs batch` calls, with DATA, JOB, PROJ, OUT,
                                 CSV, FILELIST, STAGES and BATCH_ARGS set (several calls, a loop, a move between runs)
  --min-data-free-gb N           logs `data free: <bytes>` and stops the job (exit 3, FAILED marker) before it reads
                                 anything, when the shared storage has less than N GB free
  --upload-url <URL>             `run` streams a public file (an FMS S3 copy) into inputs/<its name> with no local
                                 copy; every CSV or file-list cell that names the URL becomes that /data path
  --upload-tree <list file>      uploads every path the file lists (one per line, # comments): a list of paths
                                 relative to the VAST archive uploads each to inputs/vast/<the same path> (read from
                                 $BFS_REPRO_VAST_MOUNT/BFS_paper_2026); a list of absolute paths uploads each to
                                 inputs/tree<the same path>. A --script links them where its harness expects them;
                                 CSV cells naming a listed file are rewritten too
  --upload-subset <dir>=<list>   uploads <dir> as --upload does (inputs/<its name>, the same path rewrites), but only
                                 the files the list names (one relative path per line); `run` checks each one arrived

`plan` writes nothing remote. It copies the CSV and the file list into <stage dir>/project/, rewrites every path
they hold (inputs to /data/<run>/inputs/..., the project to <job scratch>/project), pins every *gpu_device(s)
parameter to 0 (a Beaker job gets one GPU), points cp3_python at the image's Cellpose 3 environment, writes the
experiment spec (bfs2.beaker.generate_beaker_spec, as `bfs beaker spec` does) and parses it with beaker-py.
It lists every rewrite in <stage dir>/rewrites.tsv, and stops if a value still names a local file that no
--upload covers (--allow-local turns that into a warning, for a file-list path BFS only uses as a name).

Inputs are read from the paper's VAST archive ($BFS_REPRO_VAST_MOUNT/BFS_paper_2026, repro_settings.env): a CSV
or file-list cell, an --alias'ed value or an --upload naming a workstation path (F:\\..., /mnt/d/...) is read from
its archive copy (repro_settings.vast_rel, the map vast_paths.tsv), so any machine with the share mounted plans and
uploads the same run; a raw acquisition comes from its public FMS URL (--upload-url).

Run it from the root of a BFS checkout with a Python that has beaker-py and the `aws` CLI with the
`aihub-storage` profile ($BFS_REPRO_ENV_BASE/bin/python).
"""

import argparse
import csv
import hashlib
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_urls  # noqa: E402  (a raw source's current public URL, from public_data_manifest.csv)
import repro_out  # noqa: E402  (this folder's output-location helper)
import repro_settings  # noqa: E402  (the guide's settings, and the VAST archive copy of a workstation path)

WORKSPACE = "ai1/aihub-cell-bioimage-suite2"
S3_ROOT = "s3://octo.hub.workspaces/workspaces/aihub-cell-bioimage-suite2"
HOST_PATH = "/workspacedata/aihub-cell-bioimage-suite2"  # the same storage through FSx, mounted at /data
AWS = ["aws", "--profile", "aihub-storage"]
CP3_PYTHON = "/app/.venv-cp3/bin/python"
FSX_WAIT_S = 150  # S3 -> FSx import lag observed on this workspace (FSx -> S3 export is similar)
GITHUB_REPO = "derekthirstrup/BFS"
GHCR = "ghcr.io/allencell/bfs2-gpu"
JOB_SCRATCH = "/tmp/bfs_job"  # inside the container: the node's local disk, not the shared storage
TERMINAL = {"STATUS_SUCCEEDED", "STATUS_FAILED", "STATUS_CANCELED"}
# Rows that name the project itself (relative to the project folder), and GUI rows that only auto-load a local
# file and are cleared.
PROJECT_KEYS = {
    "project_root": "",
    "raw": "paths_csv/file_list.csv",
    "file_list_csv": "paths_csv/file_list.csv",
    "csv_filepath": "paths_csv/file_list.csv",
}
CLEARED_KEYS = {"debug_params_csv_path", "debug_filelist_csv_path"}
# A run name becomes one folder under the shared workspace storage, and `clean` deletes everything under it.
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Folders of the workspace storage that belong to other work: never planned into, never cleaned.
PROTECTED_RUNS = frozenset(
    {"lattice_aics61_full", "liberali_ft_v6", "trt_cache", "tvox_pipeline", "zebrahub_zsns001_A_deblur_cpdino_ds2_cp2"}
)
SCRIPT_EOF = "BFS_ROUTE_SCRIPT_EOF"  # the heredoc that carries a --script into job.sh
# Written by `run` into a run folder it creates. `run` refuses a folder that exists without it (another user's or
# another tool's), and `clean` deletes only a folder that holds it, so a run name that collides with a folder this
# tooling did not create can never get that folder deleted.
OWNER_FILE = "BFS_RUN_OWNER.json"


def local_form(value: str, aliases: list[tuple[str, str]]) -> str:
    """Where this machine reads a CSV path: an --alias prefix replaced; else a workstation path the VAST archive
    holds (repro_settings.vast_rel) becomes its archive copy on the mount; else D:\\x -> /mnt/d/x, backslashes -> /
    (a path no upload covers, which the plan then reports)."""
    for spelled, local in aliases:
        if value.lower().startswith(spelled.lower()):
            return local + value[len(spelled) :].replace("\\", "/")
    if repro_settings.WORKSTATION_PATH.match(value) and not repro_settings.under_vast_mount(value):
        try:
            rel = repro_settings.vast_rel(value)
        except SystemExit:
            rel = ""
        if rel:
            return str(repro_settings.vast(rel))
    if re.match(r"^[A-Za-z]:[\\/]", value):
        p = PureWindowsPath(value)
        return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])
    return value


def rewrite(value: str, mapping: list[tuple[str, str]], aliases: list[tuple[str, str]]) -> str:
    # a raw source's URL as recorded (e.g. its FMS URL) -> its public URL now (raw_urls), then the upload it maps to
    v = local_form(raw_urls.current(value), aliases)
    for local, remote in mapping:
        if v == local or v.startswith(local + "/"):
            return remote + v[len(local) :]
    return v if v.startswith(("https://", "http://", "s3://")) else value


def read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def write_rows(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def checked_run(name: str) -> str:
    """Refuse a run name that is not one plain path component (empty, ".", "..", or containing "/")."""
    if not isinstance(name, str) or not RUN_NAME.match(name) or name in (".", ".."):
        raise SystemExit(f"--run must be one non-empty path component of letters, digits, . _ -: {name!r}")
    if name.lower() in {p.lower() for p in PROTECTED_RUNS}:
        raise SystemExit(f"--run {name!r} is a protected folder of the workspace storage; choose another name")
    return name


def checked_scratch(path: str) -> str:
    """The job's node-local working folder, which job.sh ends with `rm -rf`: an absolute, normalized path of at least
    two components that neither is, holds nor lies inside the shared storage's mount (/data)."""
    raw = path.rstrip("/")
    norm = posixpath.normpath(re.sub(r"/+", "/", path)) if path.startswith("/") else ""
    if (
        not norm
        or norm != raw
        or norm.count("/") < 2
        or norm == "/data"
        or norm.startswith("/data/")
        or "/data".startswith(norm + "/")
        or any(c in norm for c in '$`"\\\n')
    ):
        raise SystemExit(
            "--job-scratch must be a normalized absolute path of two or more components on the node's own disk, "
            f"not under /data: {path!r}"
        )
    return norm


def run_prefix(st: dict) -> str:
    """The run's own folder on the workspace storage, the only thing `clean` deletes.

    Rebuilt from a checked run name (beaker_run.json can be edited by hand, so st["s3"] is compared, never used),
    with a trailing slash so `aws s3 rm --recursive` cannot reach a sibling folder starting with the same letters."""
    run = checked_run(st.get("run"))
    prefix = f"{S3_ROOT}/{run}/"
    if st.get("s3") != prefix.rstrip("/"):
        raise SystemExit(f"beaker_run.json names s3 {st.get('s3')!r}, not {prefix.rstrip('/')!r}: refusing to delete")
    inside = prefix[len(S3_ROOT) + 1 :] if prefix.startswith(S3_ROOT + "/") else ""
    if not run or inside != run + "/" or inside.count("/") != 1 or run in PROTECTED_RUNS:
        raise SystemExit(f"refusing to delete {prefix!r}: not exactly one run folder inside {S3_ROOT}/")
    return prefix


# ---------------------------------------------------------------------------------------------------- the image


def github(path: str) -> dict:
    """GET a GitHub REST path, with a token from GH_TOKEN/GITHUB_TOKEN or `gh auth token` when there is one."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        token = r.stdout.strip() if r.returncode == 0 else ""
    req = urllib.request.Request(f"https://api.github.com/{path}", headers={"Accept": "application/vnd.github+json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def release(tag: str = "") -> dict:
    """The latest release of GITHUB_REPO (or the one tagged `tag`): its tag, commit and publication time."""
    rel = github(f"repos/{GITHUB_REPO}/releases/" + (f"tags/{tag}" if tag else "latest"))
    commit = github(f"repos/{GITHUB_REPO}/commits/{rel['tag_name']}")["sha"]
    return {"tag": rel["tag_name"], "commit": commit, "published": rel.get("published_at", "")}


# What may differ between a release commit and the commit its image was built from: the release workflow's
# follow-up commits regenerate the dependency lock files, the third-party notices and the HTML docs from
# pyproject.toml. Any other change (bfs2/ above all) means the image is not the release.
FOLLOW_UP_FILES = re.compile(r"^(THIRD_PARTY_NOTICES\.md|CHANGELOG\.md|docs/.*|install/requirements/.*)$")


def image_commit(version: str) -> str:
    """The commit the GHCR image tagged `version` was built from: the hex tag on the same package version."""
    owner, package = GHCR.split("/")[1:3]
    for v in github(f"users/{owner}/packages/container/{package}/versions?per_page=50"):
        tags = v.get("metadata", {}).get("container", {}).get("tags", [])
        if version in tags:
            shas = [t for t in tags if re.fullmatch(r"[0-9a-f]{7,40}", t)]
            if not shas:
                raise SystemExit(
                    f"{GHCR}:{version} carries no commit tag ({tags}); cannot check what it was built from"
                )
            return github(f"repos/{GITHUB_REPO}/commits/{shas[0]}")["sha"]
    raise SystemExit(f"GHCR has no {GHCR}:{version}; the release's docker workflow has not published it yet")


def check_built_from_release(rel: dict, built: str) -> None:
    """The image commit must be the release commit, or a descendant that only regenerated FOLLOW_UP_FILES."""
    if built == rel["commit"]:
        print(f"image built at the release commit {built[:9]}")
        return
    cmp = github(f"repos/{GITHUB_REPO}/compare/{rel['commit']}...{built}")
    other = [f["filename"] for f in cmp.get("files", []) if not FOLLOW_UP_FILES.match(f["filename"])]
    if cmp.get("status") != "ahead" or other:
        raise SystemExit(
            f"the {rel['tag']} image was built at {built[:9]}, which is {cmp.get('status')} of the release commit "
            f"{rel['commit'][:9]} and changes {other[:5] or 'nothing allowed'}: not the release"
        )
    print(
        f"image built at {built[:9]}, {cmp['ahead_by']} follow-up commit(s) after the release commit "
        f"{rel['commit'][:9]}; they change only lock files, notices and docs ({len(cmp.get('files', []))} files)"
    )


def image_name(tag: str) -> str:
    return "bfs2-gpu-" + re.sub(r"[^A-Za-z0-9]+", "-", tag).strip("-")


def beaker_image(b, ref: str):
    """The Beaker image `ref`, or None if Beaker does not hold it."""
    from beaker.exceptions import BeakerImageNotFound

    try:
        return b.image.get(ref)
    except BeakerImageNotFound:
        return None


def committed(img) -> bool:
    """Whether an image's upload finished. A push that fails leaves a record with no `committed` time."""
    return img is not None and img.HasField("committed")


def resolve_image(choice: str) -> dict:
    """What `--image` means: the latest release's Beaker image, or a pinned Beaker image name."""
    checkout_bfs2()
    from bfs2.beaker.client import beaker_client

    with beaker_client(WORKSPACE) as b:
        if choice == "latest":
            rel = release()
            ref = f"{b.user.get().name}/{image_name(rel['tag'])}"
            img = beaker_image(b, ref)
            if not committed(img):
                raise SystemExit(
                    f"Beaker has no complete image for the latest release {rel['tag']} ({ref}). Upload it first:\n"
                    f"  python {Path(__file__).name} image"
                )
            return {
                "image": ref,
                "image_id": img.id,
                "image_description": img.description,
                "release": rel["tag"],
                "release_commit": rel["commit"],
            }
        img = beaker_image(b, choice)
        if not committed(img):
            raise SystemExit(f"Beaker has no complete image {choice!r}")
        return {
            "image": choice,
            "image_id": img.id,
            "image_description": img.description,
            "release": "pinned",
            "release_commit": "",
        }


def image(a) -> int:
    """Make sure Beaker holds the image of the latest (or --tag) release, uploading it from GHCR if not."""
    rel = release(a.tag)
    version = rel["tag"].lstrip("v")
    ref = f"{GHCR}:{version}"
    checkout_bfs2()
    from bfs2.beaker.client import beaker_client

    with beaker_client(WORKSPACE) as b:
        name = image_name(rel["tag"])
        full = f"{b.user.get().name}/{name}"
        have = beaker_image(b, full)
        if committed(have):
            print(f"{rel['tag']} ({rel['commit'][:9]}): Beaker already holds {full} ({have.id})")
            return 0
        if have is not None:  # an earlier push failed and left an empty record under the name
            print(f"deleting {full} ({have.id}): its upload never finished")
            b.image.delete(have)
        built = image_commit(version)
        check_built_from_release(rel, built)
        if subprocess.run(["podman", "image", "exists", ref]).returncode:
            sh(["podman", "pull", ref])
        sock = f"/run/user/{os.getuid()}/podman/podman.sock"
        os.environ["DOCKER_HOST"] = f"unix://{sock}"
        import docker

        def api_up() -> bool:
            try:
                return bool(docker.DockerClient(base_url=os.environ["DOCKER_HOST"], timeout=5).ping())
            except Exception:
                return False

        # beaker-py pushes through the Docker API; podman serves it on a socket. Reuse a running service.
        svc = None if api_up() else subprocess.Popen(["podman", "system", "service", "--time=0", f"unix://{sock}"])
        try:
            deadline = time.time() + 120
            while not api_up():
                if time.time() > deadline or (svc is not None and svc.poll() is not None):
                    raise SystemExit(f"the podman API did not come up on {sock}")
                time.sleep(1)
            _env = docker.from_env
            docker.from_env = lambda **kw: _env(timeout=7200, **kw)  # a 20+ GB push outlasts the 60 s default
            ws = b.workspace.get(WORKSPACE)
            print(f"uploading {ref} to Beaker as {full} (about 20 minutes per 20 GB)", flush=True)
            img = b.image.create(
                name,
                ref,
                workspace=ws,
                budget=WORKSPACE,
                description=f"BFS {rel['tag']}: release commit {rel['commit']}, image built at {built} ({ref})",
            )
            print(f"created {full} ({img.id})")
        finally:
            if svc is not None:
                svc.terminate()
    return 0


# ---------------------------------------------------------------------------------------------------- plan


def job_script(a, stage: Path, data: str, proj: str, scratch: str) -> str:
    """The job: seed the node-local project, run each stage there, then hand the result to the shared storage once."""
    done, failed = f"DONE_beaker_{stage.name}", f"FAILED_beaker_{stage.name}"
    calls = []
    csvs = [f"{proj}/configs/processing_parameters.csv", f"{proj}/paths_csv/file_list.csv"]
    for s in a.stages:
        calls.append(
            " ".join(shlex.quote(x) for x in ["bfs", "batch", *csvs, "--stages", s, "--output-dir", proj, *a.batch_arg])
        )
    q = shlex.quote
    guard = []
    if getattr(a, "min_data_free_gb", 0):
        need = int(a.min_data_free_gb * 1e9)
        guard = [
            '_free=$(df -B1 --output=avail "$DATA" | tail -n 1 | tr -d " ")',
            f'echo "data free: $_free bytes (need {need})"',
            f'[ "$_free" -ge {need} ] || {{ echo "guard: the shared storage has $_free B free, need {need}; '
            'not starting"; exit 3; }',
        ]
    if getattr(a, "script", ""):
        body = Path(a.script).read_text(encoding="utf-8")
        calls = [
            f"cat > \"$JOB/route_script.sh\" <<'{SCRIPT_EOF}'",
            body.rstrip("\n"),
            SCRIPT_EOF,
            f"export DATA JOB PROJ OUT CSV={q(csvs[0])} FILELIST={q(csvs[1])} STAGES={q(' '.join(a.stages))} "
            f"BATCH_ARGS={q(' '.join(a.batch_arg))}",
            f'echo "route script {a.script}"',
            'bash "$JOB/route_script.sh"',
        ]
    return "\n".join(
        [
            "set -euo pipefail",
            f"DATA=${{BFS_JOB_DATA:-/data}}/{a.run}   # the shared workspace storage (FSx view of S3)",
            f"JOB={q(scratch)}                       # the node's own disk: every output is written here",
            f"PROJ={q(proj)}",
            'OUT="$DATA/out"',
            "finish() {",
            "  rc=$?",
            "  set +e",
            "  # A signal (a cancel, a node preemption) can end the script with rc 0 here although its last step never",
            "  # ran (2026-11-10: a cancelled fig3_F3L job wrote DONE and was delivered as a success with no outputs).",
            '  [ "$rc" -eq 0 ] && [ "$_JOB_REACHED_END" != 1 ] && rc=98',
            '  mkdir -p "$OUT/project"',
            '  if [ "$rc" -eq 0 ]; then',
            '    (cd "$PROJ" && rm -f SHA256SUMS && find . -type f -print0 | sort -z'
            " | xargs -0 -r sha256sum > ../SHA256SUMS.tmp && mv ../SHA256SUMS.tmp SHA256SUMS) || rc=90",
            '    [ "$rc" -eq 0 ] && { cp -a "$PROJ/." "$OUT/project/" || rc=91; }',
            "  fi",
            '  if [ "$rc" -eq 0 ]; then',
            f'    date -u > "$OUT/{done}"',
            "  else",
            "    # keep what explains the failure, not partial images",
            '    (cd "$PROJ" 2>/dev/null && find . -type f \\( -name "*.log" -o -path "./configs/*"'
            ' -o -path "./paths_csv/*" -o -path "./logs/*" -o -path "./performance_reports/*" \\)'
            ' -exec cp --parents {} "$OUT/project/" \\;)',
            f'    echo "exit $rc ($(date -u))" > "$OUT/{failed}"',
            "  fi",
            '  rm -rf "$JOB"',
            '  exit "$rc"',
            "}",
            "_JOB_REACHED_END=0",
            "trap finish EXIT",
            "trap 'exit 143' TERM INT HUP",
            f'rm -f "$OUT/{done}" "$OUT/{failed}"',
            'mkdir -p "$PROJ" "$JOB/trt_cache"',
            'df -h "$JOB" | tail -n 1 | sed "s/^/job scratch: /"',
            *guard,
            '[ -d "$OUT/project" ] && cp -a "$OUT/project/." "$PROJ/"   # a previous plan of this run',
            'cp -a "$DATA/project/." "$PROJ/"   # this plan: configs, file list, --project-dir folders',
            'cd "${BFS_JOB_APP:-/app}"   # the image\'s BFS checkout, as the headless routes run from theirs',
            "python -c 'import bfs2, sys; print(\"bfs2\", bfs2.__file__, sys.version)'",
            *calls,
            "_JOB_REACHED_END=1",
        ]
    )


def url_size(url: str) -> int:
    """Content-Length of a public URL (HEAD), or -1 when it does not answer 200."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.headers.get("Content-Length", -1)) if resp.status == 200 else -1
    except (OSError, ValueError):  # urllib's URLError and HTTPError are OSErrors
        return -1


S3_HTTPS = re.compile(r"^https://s3[.-]([a-z0-9-]+)\.amazonaws\.com/([^/]+)/(.+)$")


def plan(a) -> int:
    stage = Path(a.stage).resolve()
    checked_run(a.run)
    if (stage / "beaker_run.json").exists() and load(stage).get("workload"):
        raise SystemExit(f"{stage} was submitted as workload {load(stage)['workload']}; plan into a new stage folder")
    if a.script:
        if Path(a.script).is_absolute() or not Path(a.script).is_file():
            raise SystemExit(f"--script must be a file relative to the BFS checkout root: {a.script!r}")
        if SCRIPT_EOF in Path(a.script).read_text(encoding="utf-8").splitlines():
            raise SystemExit(f"--script {a.script} contains the line {SCRIPT_EOF}, which ends its heredoc in job.sh")
    data = f"/data/{a.run}"
    scratch = checked_scratch(a.job_scratch)
    proj = f"{scratch}/project"
    s3 = f"{S3_ROOT}/{a.run}"
    img = resolve_image(a.image)
    dest_name = a.dest_name or f"{time.strftime('%Y-%m-%d')}_{a.run}_{img['release']}"
    repro_out.checked_name(dest_name)
    # an --alias target or --upload-url given as a raw source's recorded URL is used at its current public URL
    aliases = [(k, raw_urls.current(v)) for k, v in (x.split("=", 1) for x in a.alias)]
    a.upload_url = [raw_urls.current(u) for u in a.upload_url]
    subsets = {}
    for item in a.upload_subset:  # a folder of which only the listed files are uploaded
        if "=" not in item:
            raise SystemExit(f"--upload-subset needs <local folder>=<list file>: {item!r}")
        folder, listing = item.split("=", 1)
        subsets[local_form(folder, aliases).rstrip("/")] = subset_list(Path(listing))
    sources = list(a.upload) + list(subsets)
    rows = {r[0]: r[1] for r in read_rows(Path(a.params))[1:] if len(r) > 1}
    for key in a.upload_row:  # the file a parameter row names, e.g. fine-tuned weights
        if not rows.get(key):
            raise SystemExit(f"--upload-row {key}: the row is missing or blank in {a.params}")
        sources.append(rows[key])
    if a.upload_from_filelist:  # every distinct input file of the rows bfs batch will process
        with open(a.filelist, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("selected", "True").strip().lower() in ("true", "1", "yes"):
                    sources += [row[c] for c in ("path", "br_path", "bead_path") if row.get(c)]
    uploads = []
    distinct = list(dict.fromkeys(local_form(s, aliases).rstrip("/") for s in sources))
    names = [Path(src).name for src in distinct]
    for i, src in enumerate(distinct):
        # BFS names its outputs after its inputs, so an input keeps its own name and a Beaker run's files match a
        # local run's; a number is prefixed only when two inputs share a name.
        name = names[i] if names.count(names[i]) == 1 else f"{i}_{names[i]}"
        uploads.append({"local": src, "remote": f"{data}/inputs/{name}", "s3": f"{s3}/inputs/{name}"})
    for item in a.project_dir:
        src, rel = item.split("=", 1)
        local = local_form(src, aliases).rstrip("/")
        # uploaded beside the configs, copied into the node-local project when the job starts
        uploads.append({"local": local, "remote": f"{proj}/{rel}", "s3": f"{s3}/project/{rel}"})
    for u in uploads:
        u["exists"] = Path(u["local"]).exists()
    for u in uploads:
        if u["local"] in subsets:
            if u["local"] in {local_form(s, aliases).rstrip("/") for s in a.upload}:
                raise SystemExit(f"{u['local']} is given to both --upload and --upload-subset")
            u["only"] = subsets[u["local"]]
            u["exists"] = u["exists"] and all((Path(u["local"]) / rel).is_file() for rel in u["only"])
    tree_map = []
    for lst in a.upload_tree:  # listed files and folders keep their (archive or absolute) path under inputs/
        folder, paths, keys = tree_paths(Path(lst), aliases)
        tree_map += [(p, f"{data}/inputs/{folder}/{k}") for p, k in zip(paths, keys, strict=True)]
        missing = [p for p in paths if not Path(p).exists()]
        uploads.append(
            {
                "local": lst,
                "tree": paths,
                "keys": keys,
                "remote": f"{data}/inputs/{folder}",
                "s3": f"{s3}/inputs/{folder}",
                "source": f"{len(paths)} paths listed in {lst}, each at inputs/{folder}/<its path>",
                "exists": not missing,
            }
        )
        if missing:
            print(f"  --upload-tree {lst}: {len(missing)} of {len(paths)} paths not found here, e.g. {missing[:3]}")
    trees = {u["remote"] for u in uploads if "tree" in u}
    if any(u["remote"] in trees for u in uploads if "tree" not in u):
        raise SystemExit("an --upload named 'tree' or 'vast' collides with --upload-tree's inputs/ folder")
    taken = {Path(u["remote"]).name for u in uploads if u["remote"].startswith(f"{data}/inputs/")}
    for url in a.upload_url:  # streamed by `run` from the public URL into inputs/, never stored here
        name = url.rstrip("/").rsplit("/", 1)[-1]
        if not url.startswith("https://") or not name or name in taken:
            raise SystemExit(f"--upload-url needs an https URL whose file name no other input has: {url!r}")
        taken.add(name)
        size = url_size(url)
        uploads.append(
            {"local": url, "url": url, "remote": f"{data}/inputs/{name}", "s3": f"{s3}/inputs/{name}", "bytes": size}
        )
        uploads[-1]["exists"] = size >= 0
    mapping = sorted(
        [(u["local"], u["remote"]) for u in uploads if "tree" not in u] + tree_map, key=lambda m: -len(m[0])
    )
    sets = {k: v.replace("{project}", proj) for k, v in (s.split("=", 1) for s in a.set)}
    unresolved, changed = [], []

    params = read_rows(Path(a.params))
    missing = set(sets) - {r[0] for r in params[1:] if r}
    if missing:
        raise SystemExit(f"--set {sorted(missing)}: no such row in {a.params} (use --add for a new row)")
    for item in a.add:
        key, value = item.split("=", 1)
        if any(r and r[0] == key for r in params[1:]):
            raise SystemExit(f"--add {key}: the row exists in {a.params}; use --set")
        params.append([key, value.replace("{project}", proj), "", "added for this run"])
        changed.append((key, "(no row)", params[-1][1]))
    for r in params[1:]:
        if len(r) < 2:
            continue
        key, old = r[0], r[1]
        if key in sets:
            new = rewrite(sets[key], mapping, aliases)  # a local path given here maps like any other
        elif key in PROJECT_KEYS:
            new = f"{proj}/{PROJECT_KEYS[key]}".rstrip("/") if old else old
        elif key in CLEARED_KEYS:
            new = ""
        elif key.endswith(("gpu_device", "gpu_devices")):
            new = "0"
        elif key == "denoise_cuda_visible_devices":
            new = ""
        elif key == "cp3_python":
            new = CP3_PYTHON
        elif key == "cp3_env_path":
            new = ""  # cp3_python names the image's Cellpose 3 environment
        elif key.endswith("trt_cache_dir") and old:
            new = f"{scratch}/trt_cache/{key}"
        else:
            new = rewrite(old, mapping, aliases)
        if new != old:
            r[1] = new
            changed.append((key, old, new))
        if repro_settings.names_unreachable_path(r[1]) and not r[1].startswith(scratch + "/"):
            unresolved.append(f"params {key} = {r[1]}")

    flist = read_rows(Path(a.filelist))
    for n, r in enumerate(flist[1:], start=2):
        for j, cell in enumerate(r):
            new = rewrite(cell, mapping, aliases)
            if new != cell:
                r[j] = new
                changed.append((f"file list row {n} {flist[0][j]}", cell, new))
            if repro_settings.names_unreachable_path(r[j]) and not r[j].startswith(scratch + "/"):
                unresolved.append(f"file list row {n} {flist[0][j]} = {r[j]}")

    write_rows(stage / "project/configs/processing_parameters.csv", params)
    write_rows(stage / "project/paths_csv/file_list.csv", flist)
    with open(stage / "rewrites.tsv", "w", encoding="utf-8") as f:
        f.write("where\told\tnew\n" + "".join(f"{k}\t{o}\t{n}\n" for k, o, n in changed))

    # The image's BFS checkout root, as the headless routes run from theirs: relative model folders
    # (label_free_model_dir=models/labelfree) resolve against it. Every CSV path is absolute.
    script = job_script(a, stage, data, proj, scratch)
    (stage / "job.sh").write_text(script + "\n", encoding="utf-8")
    import yaml

    from bfs2.beaker import BeakerJobConfig, generate_beaker_spec  # from the BFS checkout this runs in
    from bfs2.beaker.submit import submit_spec

    env = {"BFS2_TRT_CACHE_DIR": f"{scratch}/trt_cache"}
    if "h200" in a.cluster:
        env["NVIDIA_REQUIRE_CUDA"] = "cuda>=13.0"  # images built before #845 ask for >=13.2, which H200 hosts refuse
    spec = generate_beaker_spec(
        BeakerJobConfig(
            beaker_image=img["image"],
            workspace=WORKSPACE,
            cluster=a.cluster,
            budget=WORKSPACE,
            priority=a.priority,
            preemptible=a.priority in ("low", "preemptible"),
            gpu_count=1,
            memory=a.memory,
            cpu_count=a.cpus,
            task_name=re.sub(r"[^a-z0-9-]", "-", a.run.lower()),
            command_args=["-c", script],
            extra_data_mounts={"/data": HOST_PATH},
            env_vars=env,
            description=f"BFS reproducibility: {a.run} on {img['release']} ({img['image']})",
        )
    )
    spec["tasks"][0]["command"] = ["bash"]
    (stage / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    state = {
        "run": a.run,
        "s3": s3,
        "uploads": uploads,
        "stages": a.stages,
        "zarr_timepoints": a.zarr_timepoints,
        **img,
        "cluster": a.cluster,
        "job_scratch": scratch,
        "dest": a.dest,
        "dest_name": dest_name,
        "workload": None,
    }
    if a.script:
        state["script"] = {"path": a.script, "sha256": repro_out.sha256(Path(a.script))}
    if a.min_data_free_gb:
        state["min_data_free_gb"] = a.min_data_free_gb
    (stage / "beaker_run.json").write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    submit_spec(str(stage / "spec.yaml"), dry_run=True)

    print(f"plan: {stage}\n  {len(changed)} values rewritten ({stage}/rewrites.tsv)")
    print(f"  image {img['image']} ({img['image_id']}), release {img['release']}")
    where = repro_out.final(a.dest, dest_name)
    print(f"  outputs: node scratch {proj} -> {S3_ROOT}/{a.run}/out/project -> {a.dest}: {where}")
    total = 0
    for u in uploads:
        if "url" in u:
            size = max(u["bytes"], 0)
        elif "tree" in u:
            size = sum(upload_bytes(Path(p), "") for p in u["tree"] if Path(p).exists())
            u["bytes"] = size
        elif "only" in u:
            size = sum((Path(u["local"]) / rel).stat().st_size for rel in u["only"]) if u["exists"] else 0
        else:
            size = upload_bytes(Path(u["local"]), a.zarr_timepoints) if u["exists"] else 0
        total += size
        note = f"{size / 1e9:.2f} GB" if u["exists"] else "NOT FOUND HERE"
        note += ", streamed from the URL" if "url" in u and u["exists"] else ""
        note += f", {len(u['tree'])} listed paths" if "tree" in u else ""
        if "only" in u:
            gone = 0 if u["exists"] else sum(not (Path(u["local"]) / r).is_file() for r in u["only"])
            note += f", {len(u['only'])} listed files" + (f" ({gone} not found)" if gone else "")
        print(f"  upload {u['local']} -> {u['remote']}   ({note})")
    print(f"  uploads total {total / 1e9:.2f} GB (held on the shared storage only until `collect` cleans the run)")
    state["upload_bytes"] = total
    save(stage, state)
    if unresolved:
        print(
            ("WARNING" if a.allow_local else "UNRESOLVED") + " local paths (cover them with --upload, --project-dir "
            "or --alias, or --set the row):"
        )
        print("\n".join("  " + x for x in unresolved))
        return 0 if a.allow_local else 1
    print("  every input is a /data path and every output a node-scratch path")
    return 0


def tree_paths(lst: Path, aliases: list[tuple[str, str]]) -> tuple[str, list[str], list[str]]:
    """What an --upload-tree list names, as (its folder under inputs/, the paths to read here, each one's path under
    that folder). A list names either paths relative to the VAST archive (folder `vast`: read from
    $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/<path>, or the same path in BFS_paper_2026_not_released; a folder split between
    the two is refused) or absolute paths (folder `tree`: <path> itself), never both;
    every path normalized, none inside another listed path."""
    lines = [x.strip() for x in lst.read_text(encoding="utf-8").splitlines()]
    lines = [x for x in lines if x and not x.startswith("#")]
    relative = [x for x in lines if not x.startswith("/") and not repro_settings.WORKSTATION_PATH.match(x)]
    if relative and len(relative) != len(lines):
        raise SystemExit(f"--upload-tree {lst}: mixes archive-relative and absolute paths")
    keys = []
    for line in lines:
        p = line.rstrip("/") if relative else local_form(line, aliases).rstrip("/")
        if relative:
            if posixpath.normpath(p) != p or p.startswith(".") or "\\" in p:
                raise SystemExit(f"--upload-tree {lst}: not a normalized path inside the archive: {line!r}")
        elif not p.startswith("/") or posixpath.normpath(p) != p or p == "/":
            raise SystemExit(f"--upload-tree {lst}: not an absolute normalized path: {line!r}")
        keys.append(p if relative else p.lstrip("/"))
    keys = sorted(set(keys))
    for prev, k in zip(keys, keys[1:], strict=False):
        if k.startswith(prev + "/"):
            raise SystemExit(f"--upload-tree {lst}: {k} lies inside {prev}, which is listed too")
    if relative:
        split = [k for k in keys if repro_settings.split_folder(k)]
        if split:
            raise SystemExit(
                f"--upload-tree {lst}: {', '.join(split)} holds files in both BFS_paper_2026 and "
                "BFS_paper_2026_not_released, so neither copy is the whole folder: list the files it needs"
            )
        return "vast", [str(repro_settings.vast(k)) for k in keys], keys
    return "tree", ["/" + k for k in keys], keys


def subset_list(path: Path) -> list[str]:
    """The files an --upload-subset list names: one path per line, relative to its folder, in / form; blank lines and
    lines starting with # are skipped. Each must be a plain relative path (no .., no glob characters: `run` passes
    them to `aws s3 sync --include`, which would read * ? [ as patterns)."""
    rels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rel = line.strip()
        if not rel or rel.startswith("#"):
            continue
        parts = rel.split("/")
        if rel.startswith("/") or "\\" in rel or any(p in ("", ".", "..") for p in parts) or set("*?[]") & set(rel):
            raise SystemExit(f"--upload-subset {path}: not a plain relative path: {rel!r}")
        rels.append(rel)
    if not rels or len(set(rels)) != len(rels):
        raise SystemExit(f"--upload-subset {path}: the list is empty or names a file twice")
    return rels


def upload_bytes(src: Path, timepoints: str) -> int:
    """Bytes `run` would upload from src (with --zarr-timepoints, only those frames' chunks and the metadata)."""
    if src.is_file():
        return src.stat().st_size
    keep = None
    if timepoints and src.suffix == ".zarr":
        lo, hi = (int(x) for x in timepoints.split("-"))
        keep = {str(t - 1) for t in range(lo, hi + 1)}
    total, stack = 0, [(str(src), False)]
    while stack:  # scandir reuses the listing's stat: one network round trip per folder on a mounted drive
        folder, chunk_ok = stack.pop()
        with os.scandir(folder) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    inside = chunk_ok or (keep is None) or (Path(folder).name == "c" and e.name in keep)
                    if keep is not None and Path(folder).name == "c" and e.name not in keep:
                        continue
                    stack.append((e.path, inside))
                elif keep is None or chunk_ok or e.name == "zarr.json":
                    total += e.stat(follow_symlinks=False).st_size
    return total


def zarr_filters(timepoints: str) -> list[str]:
    """aws s3 sync filters for an OME-Zarr v3 store: all metadata, and the chunks of frames A-B only."""
    lo, hi = (int(x) for x in timepoints.split("-"))
    f = ["--exclude", "*", "--include", "*zarr.json"]
    for t in range(lo, hi + 1):
        f += ["--include", f"*/c/{t - 1}/*"]  # frame numbers are 1-based, the t chunk index 0-based
    return f


def sh(cmd: list[str]) -> None:
    print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def checkout_bfs2() -> None:
    """Import bfs2 from the BFS checkout this script is in. `python <script>` puts the script's folder on
    sys.path, not the checkout, so a bare import follows an editable install that may point at another clone."""
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import bfs2

    if not Path(bfs2.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"bfs2 resolves to {bfs2.__file__}, not to this checkout ({root})")


def load(stage: Path) -> dict:
    return json.loads((stage / "beaker_run.json").read_text(encoding="utf-8"))


def save(stage: Path, st: dict) -> None:
    (stage / "beaker_run.json").write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- run


def s3_listing(prefix: str) -> list[str] | None:
    """`aws s3 ls <prefix>` lines; [] when nothing is there. None never: an error of the CLI (not 'nothing found',
    which it reports as exit 1 with no output) stops, so a network failure is never read as an empty folder."""
    r = subprocess.run(AWS + ["s3", "ls", prefix], capture_output=True, text=True)
    if r.returncode == 0:
        return [x for x in r.stdout.splitlines() if x.strip()]
    if r.returncode == 1 and not r.stdout.strip() and not r.stderr.strip():
        return []
    raise SystemExit(f"aws s3 ls {prefix} failed (exit {r.returncode}): {r.stderr.strip()[:300]}")


def claim_run_folder(st: dict, stage: Path) -> None:
    """Before `run` writes anything: create the run folder with its OWNER_FILE, or join one that holds it (a later
    plan of the same run, or a resumed upload). A folder that exists without it is not this tooling's: refused."""
    prefix = run_prefix(st)
    if s3_listing(prefix):
        if s3_size(prefix + OWNER_FILE) < 0:
            raise SystemExit(
                f"{prefix} already exists on the workspace storage and was not created by beaker_run.py (no "
                f"{OWNER_FILE}): refusing to write into it or ever clean it. Choose another --run."
            )
        print(f"run folder {prefix} exists and is this tooling's ({OWNER_FILE}); joining it")
        return
    tmp = stage / OWNER_FILE
    owner = {"run": st["run"], "created_by_stage": str(stage), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    tmp.write_text(json.dumps(owner, indent=1) + "\n", encoding="utf-8")
    sh(AWS + ["s3", "cp", str(tmp), prefix + OWNER_FILE, "--only-show-errors"])


def s3_size(key: str) -> int:
    """Size of one object on the workspace storage, or -1 when there is none."""
    r = subprocess.run(AWS + ["s3", "ls", key], capture_output=True, text=True)
    for line in r.stdout.splitlines() if r.returncode == 0 else []:
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[3] == key.rsplit("/", 1)[-1]:
            return int(parts[2])
    return -1


def stream_url(u: dict) -> None:
    """Stream a public file into the run's inputs/ with no local copy (the cluster cannot read FMS S3 itself), and
    check the stored size against the URL's Content-Length. Skipped when the object is already there at that size."""
    size = url_size(u["url"])
    if size < 0:
        raise SystemExit(f"cannot upload, the URL does not answer: {u['url']}")
    if s3_size(u["s3"]) == size:
        print(f"already uploaded: {u['s3']} ({size} B)")
        return
    m = S3_HTTPS.match(u["url"])
    src = (
        ["aws", "s3", "cp", "--no-sign-request", "--region", m.group(1), f"s3://{m.group(2)}/{m.group(3)}", "-"]
        if m
        else ["curl", "-sfL", u["url"]]
    )
    dst = AWS + ["s3", "cp", "-", u["s3"], "--expected-size", str(size), "--only-show-errors"]
    print("+", " ".join(shlex.quote(c) for c in src), "|", " ".join(shlex.quote(c) for c in dst), flush=True)
    rc = subprocess.run(f"set -o pipefail; {shlex.join(src)} | {shlex.join(dst)}", shell=True, executable="/bin/bash")
    got = s3_size(u["s3"])
    if rc.returncode or got != size:
        raise SystemExit(f"streaming {u['url']} failed (exit {rc.returncode}; stored {got} B of {size})")


def sync_subset(src: Path, dst: str, rels: list[str]) -> None:
    """Upload only the listed files of src to dst (`aws s3 sync --exclude '*' --include <file> ...`), then list dst
    and check that every listed file is there at its local size."""
    filters = ["--exclude", "*"] + [x for rel in rels for x in ("--include", rel)]
    print(f"+ aws s3 sync {src} {dst}/ --exclude '*' --include <each of the {len(rels)} listed files>", flush=True)
    subprocess.run(AWS + ["s3", "sync", str(src), dst, "--only-show-errors"] + filters, check=True)
    r = subprocess.run(AWS + ["s3", "ls", "--recursive", dst + "/"], capture_output=True, text=True, check=True)
    key = dst.split("/", 3)[3] + "/"  # the object keys under the bucket
    got = {}
    for line in r.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[3].startswith(key):
            got[parts[3][len(key) :]] = int(parts[2])
    bad = [rel for rel in rels if got.get(rel) != (src / rel).stat().st_size]
    if bad:
        raise SystemExit(f"{len(bad)} of the {len(rels)} listed files are not at {dst}/ at their size, e.g. {bad[:3]}")
    print(f"  {len(rels)} listed files at {dst}/, each at its local size")


def run(a) -> int:
    stage = Path(a.stage).resolve()
    st = load(stage)
    missing = [u["local"] for u in st["uploads"] if "url" not in u and not Path(u["local"]).exists()]
    missing += [p for u in st["uploads"] if "tree" in u for p in u["tree"] if not Path(p).exists()]
    missing += [
        f"{u['local']}/{r}"
        for u in st["uploads"]
        if "only" in u
        for r in u["only"]
        if not Path(u["local"], r).is_file()
    ]
    if missing:
        raise SystemExit(f"cannot upload, not found here: {missing}")
    claim_run_folder(st, stage)
    for u in st["uploads"]:
        if "url" in u:
            stream_url(u)
            continue
        if "tree" in u:
            # a folder of symlinks that spells every listed path; `aws s3 sync` follows them (its default)
            farm = stage / f"upload_tree_{st['uploads'].index(u)}"
            for p, key in zip(u["tree"], u.get("keys") or [x.lstrip("/") for x in u["tree"]], strict=True):
                link = farm / key
                if not link.is_symlink():
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(p)
            sh(AWS + ["s3", "sync", str(farm), u["s3"], "--follow-symlinks", "--only-show-errors"])
            continue
        src = Path(u["local"])
        if "only" in u:  # --upload-subset: only the listed files of the folder, then check each one arrived
            sync_subset(src, u["s3"], u["only"])
            continue
        if src.is_dir():
            extra = zarr_filters(st["zarr_timepoints"]) if st["zarr_timepoints"] and src.suffix == ".zarr" else []
            if extra and not (src / "zarr.json").exists():
                raise SystemExit(f"--zarr-timepoints handles OME-Zarr v3 stores only: {src}")
            sh(AWS + ["s3", "sync", str(src), u["s3"], "--only-show-errors"] + extra)
        else:
            sh(AWS + ["s3", "cp", str(src), u["s3"], "--only-show-errors"])
    sh(AWS + ["s3", "sync", str(stage / "project"), f"{st['s3']}/project", "--only-show-errors"])
    print(f"waiting {FSX_WAIT_S} s for S3 -> FSx", flush=True)
    time.sleep(FSX_WAIT_S)
    checkout_bfs2()
    from bfs2.beaker.submit import submit_spec

    st["workload"] = submit_spec(str(stage / "spec.yaml"), workspace=WORKSPACE)
    st["submitted_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save(stage, st)
    return 0


def workload_status(st: dict, stage: Path | None = None) -> str:
    checkout_bfs2()
    from bfs2.beaker.client import beaker_client
    from bfs2.beaker.submit import get_workload_status

    with beaker_client(WORKSPACE) as b:
        label = get_workload_status(st["workload"], client=b)
        if stage is not None:
            job = b.workload.get_latest_job(b.workload.get(st["workload"]))
            if job is not None:
                # A chunk is a message whose .message holds the line's bytes, with no trailing newline.
                lines = (getattr(c, "message", c) for c in b.job.logs(job, follow=False))
                text = "\n".join(x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in lines)
                (stage / "beaker.log").write_text(text + "\n", encoding="utf-8")
    return label


def status(a) -> int:
    stage = Path(a.stage).resolve()
    label = workload_status(load(stage), stage)
    return 0 if label not in ("STATUS_FAILED", "STATUS_CANCELED") else 1


def s3_exists(key: str) -> bool:
    return subprocess.run(AWS + ["s3", "ls", key], capture_output=True, text=True).returncode == 0


def marker(stage: Path, st: dict, wait_s: int) -> str:
    """'done' or 'failed' once the job's marker is on S3 (FSx exports with a lag); waits up to wait_s."""
    out = f"{st['s3']}/out"
    deadline = time.time() + wait_s
    while True:
        if s3_exists(f"{out}/DONE_beaker_{stage.name}"):
            return "done"
        if s3_exists(f"{out}/FAILED_beaker_{stage.name}"):
            return "failed"
        if time.time() > deadline:
            raise SystemExit(
                f"no DONE/FAILED marker under {out}/ yet: the job has not finished, or FSx has not exported it"
            )
        time.sleep(30)


def fetch(a) -> int:
    stage = Path(a.stage).resolve()
    st = load(stage)
    if marker(stage, st, 0) != "done":
        raise SystemExit("the job failed; `collect` keeps its logs")
    sh(AWS + ["s3", "sync", f"{st['s3']}/out/project", a.dest, "--only-show-errors"])
    return 0


WORKSPACE_URL = "https://beaker.org/orgs/ai1/workspaces/aihub-cell-bioimage-suite2"


def ts(pb) -> str:
    """A protobuf timestamp as ISO UTC, or '' when unset."""
    sec = getattr(pb, "seconds", 0)
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(sec)) if sec else ""


def job_outcome(state: str, rec: dict) -> str:
    """'done' only when the job's marker says so AND Beaker agrees: a DONE marker of a job that Beaker reports as
    failed or cancelled, or with a non-zero exit code, is a failure (its outputs may be partial)."""
    if state != "done":
        return state
    if rec.get("status") in ("STATUS_FAILED", "STATUS_CANCELED") or rec.get("exit_code") not in (None, 0):
        print(
            f"the job wrote DONE but Beaker reports {rec.get('status')} with exit code {rec.get('exit_code')}: "
            "treated as failed",
            flush=True,
        )
        return "failed"
    return state


def job_record(st: dict) -> dict:
    """Links, times, exit code and resources of the run's Beaker workload and its latest job."""
    rec = {"workload": st.get("workload"), "workspace_url": WORKSPACE_URL}
    if not st.get("workload"):
        return rec
    checkout_bfs2()
    from bfs2.beaker.client import beaker_client
    from bfs2.beaker.submit import _status_label as status_label

    with beaker_client(WORKSPACE) as b:
        w = b.workload.get(st["workload"])
        rec["workload_url"] = b.workload.url(w)
        j = b.workload.get_latest_job(w)
        if j is not None:
            s_ = j.status
            rec.update(
                job_id=j.id,
                job_url=b.job.url(j),
                status=status_label(s_.status),
                created=ts(s_.created),
                started=ts(s_.started),
                exited=ts(s_.exited),
                exit_code=getattr(s_, "exit_code", None),
                gpus=j.container_spec.resource_request.gpu_count,
                cpus=j.container_spec.resource_request.cpu_count,
                memory_gb=round(j.container_spec.resource_request.memory_bytes / 2**30),
            )
            if s_.started.seconds and s_.exited.seconds:
                rec["run_minutes"] = round((s_.exited.seconds - s_.started.seconds) / 60, 1)
    return rec


def regen_report(st: dict, stage: Path, folder: Path, outcome: str, rec: dict) -> str:
    """REGEN_REPORT.md: what ran, on which release and image, where, how it went, and the Beaker links."""
    files = repro_out.files(folder)
    dest_name = st["dest_name"] + ("" if outcome == "succeeded" else "__FAILED")
    top: dict[str, list[int]] = {}
    for rel, size in files.items():
        t = top.setdefault(rel.split("/", 1)[0], [0, 0])
        t[0] += 1
        t[1] += size
    lines = [
        f"# Regen report: {st['run']} ({outcome})",
        "",
        f"- **Beaker workload:** {rec.get('workload_url', 'not submitted')}",
        f"- **Beaker job:** {rec.get('job_url', '')}  (workspace: {WORKSPACE_URL})",
        f"- **Outcome:** {outcome}; status {rec.get('status', '')}, exit code {rec.get('exit_code', '')}",
        f"- **Times (UTC):** submitted {st.get('submitted_utc', '')}, started {rec.get('started', '')}, "
        f"exited {rec.get('exited', '')}; {rec.get('run_minutes', '?')} min on the node",
        f"- **Release:** {st.get('release', '')} (commit {st.get('release_commit', '')})",
        f"- **Image:** {st.get('image', '')} ({st.get('image_id', '')}): {st.get('image_description', '')}",
        f"- **Cluster and resources:** {st.get('cluster', '')}; {rec.get('gpus', '?')} GPU, "
        f"{rec.get('cpus', '?')} CPU, {rec.get('memory_gb', '?')} GiB",
        f"- **Stages:** {' then '.join(st.get('stages', []))}",
        f"- **Plan:** `{stage}` (spec.yaml, job.sh, rewrites.tsv, beaker_run.json)",
        f"- **Delivered to:** {repro_out.final(st['dest'], dest_name)}",
        "",
        "## Inputs",
        "",
        "| Uploaded from | Source of record | Path in the job |",
        "|---|---|---|",
    ]
    for u in st.get("uploads", []):
        lines.append(f"| `{u['local']}` | {u.get('source', '')} | `{u['remote']}` |")
    lines += [
        "",
        "## Outputs",
        "",
        f"{len(files)} files, {sum(files.values()) / 1e9:.2f} GB; `SHA256SUMS` lists every file with its sha256.",
        "",
        "| Folder | Files | GB |",
        "|---|---:|---:|",
    ]
    for name, (n, size) in sorted(top.items(), key=lambda kv: -kv[1][1])[:25]:
        lines.append(f"| `{name}` | {n} | {size / 1e9:.2f} |")
    log = stage / "beaker.log"
    if outcome != "succeeded" and log.exists():
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        lines += ["", "## Last lines of the job log", "", "```", *tail, "```"]
    return "\n".join(lines) + "\n"


def add_file(folder: Path, name: str, text: str) -> None:
    """Write a file into a delivered folder and list it in its SHA256SUMS."""
    (folder / name).write_text(text, encoding="utf-8")
    with open(folder / repro_out.SUMS, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{repro_out.sha256(folder / name)}  ./{name}\n")


# how long collect waits for FSx to export every file the job's SHA256SUMS lists (the self-tests set it low)
EXPORT_WAIT_S = int(os.environ.get("BFS_EXPORT_WAIT_S", "1800"))


def download_job_outputs(st: dict, local: Path, wait_s: int) -> dict[str, str]:
    """Sync out/project into the staging folder until it holds the job's own SHA256SUMS and every file it lists.

    FSx exports to S3 file by file, so the DONE marker can be on S3 before the outputs are: a SHA256SUMS that is not
    there yet, or a listed file that is not, means "wait and sync again", never "write a SHA256SUMS of what came"
    (repro_out.ensure_sums would, and the partial download would then pass every later check)."""
    deadline = time.time() + wait_s
    while True:
        # incremental on a resume: a SHA256SUMS that collect had appended to differs in size and is fetched again
        sh(AWS + ["s3", "sync", f"{st['s3']}/out/project", str(local), "--only-show-errors"])
        missing = ["SHA256SUMS"] if not (local / repro_out.SUMS).is_file() else []
        if not missing:
            # the job wrote SHA256SUMS on the node: this checks the S3 round trip, file by file
            sums = repro_out.ensure_sums(local, allow_unlisted=("RUN_INFO.json", "REGEN_REPORT.md"))
            missing = [rel for rel in sums if not (local / rel).is_file()]
            if not sums:
                missing = ["(SHA256SUMS lists no file)"]
        if not missing:
            return sums
        if time.time() > deadline:
            raise SystemExit(
                f"out/project on S3 still lacks {len(missing)} files of the job's SHA256SUMS, e.g. {missing[:3]}; "
                "storage kept (FSx has not exported them, or the job's output is incomplete)"
            )
        print(f"{len(missing)} files of the job's SHA256SUMS not on S3 yet (e.g. {missing[:2]}); waiting", flush=True)
        time.sleep(max(1, min(60, deadline - time.time())))


def job_part_of_sums(local: Path, job_files: int) -> str:
    """sha256 of the first job_files lines of the staging SHA256SUMS: the job's own list, before collect's two."""
    lines = (local / repro_out.SUMS).read_bytes().splitlines(keepends=True)
    return hashlib.sha256(b"".join(lines[:job_files])).hexdigest()


def verified_delivery(st: dict) -> bool:
    """Whether collect recorded a delivery whose every file it re-read and matched against the job's SHA256SUMS."""
    d = st.get("delivery") or {}
    return d.get("verified") is True and bool(d.get("target")) and d.get("target") == st.get("delivered_to")


def collect(a) -> int:
    """Deliver a finished job's outputs and its regen report to --dest, check every delivered file's sha256 against
    the job's SHA256SUMS, and only then delete the run from the shared storage.

    Resumable: each phase is recorded in beaker_run.json ("collect"), so after an interruption collect re-syncs into
    the staging folder it recorded (and only that one), or finishes the delivery it had started. A failed job, a
    failed download, delivery or check, and --keep-storage all leave the storage as it is. The local copy a
    --dest vast delivery downloads through is kept; `repro_out.py remove-local` deletes it once the author agrees."""
    stage = Path(a.stage).resolve()
    st = load(stage)
    if verified_delivery(st):
        print(f"already delivered and verified: {st['delivered_to']}")
        if not a.keep_storage and not st.get("cleaned_utc"):
            clean(a)
        return 0
    state = marker(stage, st, a.wait)
    rec = job_record(st)
    st["job"] = rec
    state = job_outcome(state, rec)
    if state == "failed":
        if st.get("failed_report"):
            print(f"the job failed; its logs were delivered to {st['failed_report']}; the storage is kept")
            return 1
        name = st["dest_name"] + "__FAILED"
        logs = repro_out.staging(st["dest"], name)
        if logs.exists() and any(logs.iterdir()):
            raise SystemExit(f"{logs} already holds files; plan with another --dest-name")
        sh(AWS + ["s3", "sync", f"{st['s3']}/out", str(logs), "--only-show-errors"])
        repro_out.ensure_sums(logs)
        add_file(logs, "REGEN_REPORT.md", regen_report(st, stage, logs, "failed", rec))
        st["failed_report"] = repro_out.deliver(logs, st["dest"], name, verify_hash=True)
        save(stage, st)
        print(
            f"the job failed; its logs, configs and REGEN_REPORT.md are in {st['failed_report']}.\n"
            f"Its storage ({st['s3']}/) is kept: no output was delivered. Retry with a new plan of the same --run, "
            f"or, once the author agrees, delete it with `clean {stage} --abandon {st['run']}`."
        )
        return 1
    local = repro_out.staging(st["dest"], st["dest_name"])
    col = st.get("collect") or {}
    if col.get("staging") not in (None, str(local)):
        raise SystemExit(f"beaker_run.json records the staging folder {col['staging']}, not {local}: refusing")
    phase = col.get("phase", "")
    if phase not in ("prepared", "delivering"):
        if local.exists() and any(local.iterdir()) and col.get("staging") != str(local):
            raise SystemExit(f"{local} already holds files; plan with another --dest-name")
        st["collect"] = col = {"staging": str(local), "phase": "download"}
        save(stage, st)
        sums = download_job_outputs(st, local, max(getattr(a, "wait", 0), EXPORT_WAIT_S))
        bad = [rel for rel, digest in sums.items() if repro_out.sha256(local / rel) != digest]
        if bad:  # sync skips a same-size file, so a resumed download fetches a mismatched one again by name
            print(f"{len(bad)} downloaded files do not match SHA256SUMS; fetching them again", flush=True)
            for rel in bad:
                sh(AWS + ["s3", "cp", f"{st['s3']}/out/project/{rel}", str(local / rel), "--only-show-errors"])
            bad = [rel for rel in bad if repro_out.sha256(local / rel) != sums[rel]]
            if bad:
                raise SystemExit(
                    f"{len(bad)} files under {local} do not match SHA256SUMS, e.g. {bad[:3]}; storage kept"
                )
        col.update(
            phase="verified_download", job_files=len(sums), job_sums_sha256=repro_out.sha256(local / "SHA256SUMS")
        )
        save(stage, st)
        info = {
            k: st.get(k)
            for k in ("run", "image", "image_id", "image_description", "release", "release_commit", "cluster", "stages")
        }
        info.update(job=rec, stage_dir=str(stage), collected_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        add_file(local, "RUN_INFO.json", json.dumps(info, indent=1) + "\n")
        add_file(local, "REGEN_REPORT.md", regen_report(st, stage, local, "succeeded", rec))
        col["phase"] = "prepared"
        save(stage, st)
    target = repro_out.final(st["dest"], st["dest_name"])
    if job_part_of_sums(local, col["job_files"]) != col["job_sums_sha256"]:
        raise SystemExit(f"{local}/SHA256SUMS no longer starts with the job's own list; storage kept")
    resume = phase == "delivering" and col.get("target") == target
    if not resume and repro_out.target_holds_files(st["dest"], st["dest_name"], local):
        # checked before "delivering" is recorded, so a resumed delivery can only ever add to its own partial copy
        raise SystemExit(f"{target} already holds files; plan with another --dest-name (storage kept)")
    col.update(phase="delivering", target=target)
    save(stage, st)
    # verify_hash: every copied file is read back from the destination and checked against SHA256SUMS
    delivered = repro_out.deliver(local, st["dest"], st["dest_name"], verify_hash=True, resume=resume)
    sums = repro_out.ensure_sums(local)
    if st["dest"] == "local" and Path(delivered).resolve() == local.resolve():
        repro_out.check_sums(local, sums)  # delivered in place: nothing was copied, so check the folder itself
    if delivered != target or len(sums) != col["job_files"] + 2:
        raise SystemExit(f"delivery to {delivered} does not match the plan ({target}, {len(sums)} files listed)")
    st["delivered_to"] = delivered
    st["delivery"] = {
        "target": delivered,
        "verified": True,
        "files": len(sums),
        "job_files": col["job_files"],
        "job_sums_sha256": col["job_sums_sha256"],
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    col["phase"] = "delivered"
    st["local_copy"] = str(local) if st["dest"] == "vast" else ""
    save(stage, st)
    (stage / "REGEN_REPORT.md").write_text((local / "REGEN_REPORT.md").read_text(encoding="utf-8"), encoding="utf-8")
    if st["local_copy"]:
        print(
            f"kept the local copy {local}; once the author agrees, remove it with\n"
            f"  python {Path(repro_out.__file__).name} remove-local --dest vast --name {st['dest_name']}"
        )
    if not a.keep_storage:
        clean(a)
    return 0


def go(a) -> int:
    """run, wait for the workload to end, collect: the whole life of one job, ending with its storage deleted once
    its outputs are delivered and verified."""
    stage = Path(a.stage).resolve()
    if load(stage).get("workload") is None:
        run(a)
    st = load(stage)
    errors = 0
    while True:
        try:
            label = workload_status(st)
            errors = 0
        except Exception as e:  # noqa: BLE001  a Beaker API hiccup must not end go while the job runs on
            errors += 1
            if errors > 20:
                raise
            print(f"{time.strftime('%H:%M:%S')} status check failed ({errors}/20): {e}", flush=True)
            time.sleep(a.poll)
            continue
        if label in TERMINAL:
            break
        print(f"{time.strftime('%H:%M:%S')} {st['workload']}: {label}", flush=True)
        time.sleep(a.poll)
    workload_status(st, stage)  # saves beaker.log
    print(f"workload {st['workload']}: {label}")
    a.wait = max(a.wait, 2 * FSX_WAIT_S)
    return collect(a)


def run_markers(prefix: str) -> dict[str, str]:
    """The DONE_/FAILED_ markers in <run>/out/, name -> 'YYYY-MM-DD HH:MM:SS' as `aws s3 ls` prints it."""
    r = subprocess.run(AWS + ["s3", "ls", f"{prefix}out/"], capture_output=True, text=True)
    found = {}
    for line in r.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and re.match(r"^(DONE|FAILED)_beaker_", parts[3]):
            found[parts[3]] = f"{parts[0]} {parts[1]}"
    return found


def clean(a) -> int:
    """Delete the run's own folder from the workspace storage: only once collect has recorded a verified delivery
    of this stage's outputs, and only while this stage's job is the last one that ran in the folder.

    `--abandon <run name>` (the author's explicit override, never used by collect, go or regen.py) deletes a run
    that will not be delivered, e.g. a failed one. The prefix comes from run_prefix(): one checked run name,
    inside the workspace, never a protected folder."""
    stage = Path(a.stage).resolve()
    st = load(stage)
    prefix = run_prefix(st)
    abandon = getattr(a, "abandon", "") or ""
    if abandon:
        if abandon != st["run"]:
            raise SystemExit(f"--abandon must repeat this stage's run name ({st['run']!r}), not {abandon!r}")
        print(f"abandoning {prefix}: deleting it without a verified delivery, as asked")
    else:
        if not verified_delivery(st):
            raise SystemExit(
                f"refusing to delete {prefix}: {stage}/beaker_run.json records no verified delivery of its outputs "
                "(run collect; or, for a run that will not be delivered, clean --abandon <run name>)"
            )
        if not s3_listing(prefix):  # deleted before, by a clean that did not get to record it
            print(f"{prefix} holds nothing; nothing to delete")
            st["cleaned_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save(stage, st)
            return 0
        if st.get("clean_started_utc"):  # an rm this clean started was interrupted: it already passed every check
            print(f"finishing the interrupted delete of {prefix} (started {st['clean_started_utc']})")
        else:
            if s3_size(prefix + OWNER_FILE) < 0:
                raise SystemExit(f"refusing to delete {prefix}: it holds no {OWNER_FILE}, so `run` did not create it")
            marks = run_markers(prefix)
            own = f"DONE_beaker_{stage.name}"
            if own not in marks:
                raise SystemExit(f"refusing to delete {prefix}: its out/ has no {own} (another plan's job owns it now)")
            later = [m for m, t in marks.items() if m != own and t > marks[own]]
            if later:
                raise SystemExit(f"refusing to delete {prefix}: {later} ran after this stage and are not its delivery")
            st["clean_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save(stage, st)
    sh(AWS + ["s3", "rm", prefix, "--recursive", "--only-show-errors"])
    st["cleaned_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save(stage, st)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    im = sub.add_parser("image")
    im.add_argument("--tag", default="", help="a release tag (default: the latest release)")
    p = sub.add_parser("plan")
    p.add_argument("stage")
    p.add_argument(
        "--run", required=True, help="the run folder on the workspace storage: one name of letters, digits, . _ -"
    )
    p.add_argument("--params", required=True, help="the project CSV, as the headless route builds it")
    p.add_argument("--filelist", required=True)
    p.add_argument("--stages", action="append", required=True, help="one bfs batch call per value, in order")
    p.add_argument("--upload", action="append", default=[], help="local file or folder the CSVs refer to")
    p.add_argument(
        "--upload-from-filelist",
        action="store_true",
        help="also upload every path, br_path and bead_path of the selected file-list rows",
    )
    p.add_argument("--upload-row", action="append", default=[], help="also upload the file this parameter row names")
    p.add_argument("--project-dir", action="append", default=[], help="<local folder>=<path inside the project>")
    p.add_argument("--alias", action="append", default=[], help="<prefix as the CSV spells it>=<local prefix>")
    p.add_argument("--zarr-timepoints", default="", help="A-B: upload only these frames of an OME-Zarr v3 input")
    p.add_argument(
        "--set", action="append", default=[], help="key=value for a parameter row; {project} is the project folder"
    )
    p.add_argument("--add", action="append", default=[], help="key=value for a row the CSV does not have")
    p.add_argument("--batch-arg", action="append", default=[], help="extra bfs batch argument, e.g. --batch-arg=--gpu")
    p.add_argument("--allow-local", action="store_true", help="warn about unresolved local paths, do not stop")
    p.add_argument("--dest", choices=("local", "vast"), default="local", help="where collect delivers the outputs")
    p.add_argument("--dest-name", default="", help="folder name under the destination (default <date>_<run>_<release>)")
    p.add_argument("--job-scratch", default=JOB_SCRATCH, help="the job's working folder on the node's own disk")
    p.add_argument("--image", default="latest", help="'latest' (the newest release's image) or a Beaker image name")
    p.add_argument("--cluster", default="ai1/octo-hub-aws-l40s")
    p.add_argument("--priority", default="normal")
    p.add_argument("--memory", default="128GiB")
    p.add_argument("--cpus", type=float, default=16.0)
    p.add_argument(
        "--upload-url", action="append", default=[], help="public https file `run` streams into inputs/ (no local copy)"
    )
    p.add_argument(
        "--script", default="", help="repo-relative bash script the job runs in place of the bfs batch calls"
    )
    p.add_argument(
        "--min-data-free-gb", type=float, default=0, help="the job stops first when the shared storage has less free"
    )
    p.add_argument(
        "--upload-tree",
        action="append",
        default=[],
        help="file listing archive-relative paths (to inputs/vast/<path>) or absolute ones (to inputs/tree<path>)",
    )
    p.add_argument(
        "--upload-subset",
        action="append",
        default=[],
        help="<local folder>=<list file>: upload the folder as --upload does, but only the files the list names",
    )
    for name in ("run", "status"):
        sub.add_parser(name).add_argument("stage")
    cl = sub.add_parser("clean")
    cl.add_argument("stage")
    cl.add_argument(
        "--abandon",
        default="",
        metavar="RUN",
        help="delete without a verified delivery; repeat the run name to confirm",
    )
    for name in ("collect", "go"):
        c = sub.add_parser(name)
        c.add_argument("stage")
        c.add_argument("--keep-storage", action="store_true", help="leave the run on the shared storage (a next plan)")
        c.add_argument("--wait", type=int, default=0, help="seconds to wait for the job's marker to reach S3")
        c.add_argument("--poll", type=int, default=120, help="go: seconds between status checks")
    f = sub.add_parser("fetch")
    f.add_argument("stage")
    f.add_argument("dest")
    a = ap.parse_args()
    cmds = {
        "image": image,
        "plan": plan,
        "run": run,
        "status": status,
        "fetch": fetch,
        "collect": collect,
        "go": go,
        "clean": clean,
    }
    return cmds[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
