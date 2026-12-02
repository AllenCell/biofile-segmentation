"""Where a reproduction run writes: the workstation's local folder, or the paper's VAST share.

    python repro_out.py path    --dest {local,vast} <name>                  # print the folder a run delivers to
    python repro_out.py run     --dest {local,vast} --name <name> -- <command ...>
    python repro_out.py deliver --dest {local,vast} --name <name> <finished folder> [--move] [--verify-hash]
    python repro_out.py remove-local --dest vast --name <name> [--verify-hash]   # only once the author agrees

<name> is a relative folder name, e.g. `fig2/2026-11-07_check_v2.40.0`; letters, digits, `. _ - +` and `/` only.

- `--dest local` writes to `$BFS_REPRO_LOCAL_ROOT/<name>`.
- `--dest vast` writes to fast local storage first (`$BFS_REPRO_LOCAL_ROOT/_staging/<name>`), then copies the
  finished folder to `$BFS_REPRO_VAST_ROOT\\<name>` and checks the copy. The local folder is kept: only
  `remove-local`, run once the author agrees, deletes it, after checking the VAST copy against it again.
The settings' defaults are in repro_settings.env (BFS_REPRO_LOCAL_ROOT has none: set it).

`run` runs the command with `OUT` and `WORK` set to the folder it should write, and replaces `{out}` in its
arguments with that folder. A guide command such as `WORK=<new folder> bash check.sh` becomes
`python repro_out.py run --dest vast --name fig2/check -- bash check.sh`.

The copy to VAST uses `rsync -aH` when the share is mounted (`$BFS_REPRO_VAST_MOUNT`, the mount point of
`\\\\allen\\aics\\bfs`: it holds BFS_paper_2026), and Windows `robocopy` otherwise. robocopy writes each hard link as a full file, so a folder that holds hard links is
refused on that path (pass `--expand-hardlinks` to accept the extra space, or mount the share).

Every delivered folder carries `SHA256SUMS` (written here if the run did not write one). The copy is checked
file by file (relative path and size); `--verify-hash` also re-reads every copied file and checks its sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repro_settings  # noqa: E402  (this folder's settings: repro_settings.env)

_LOCAL = repro_settings.get("BFS_REPRO_LOCAL_ROOT", required=False)
LOCAL_ROOT: Path | None = Path(_LOCAL).expanduser() if _LOCAL else None  # local_root() stops when it is not set
VAST_ROOT = repro_settings.get("BFS_REPRO_VAST_ROOT")
# The mount point of \\allen\aics\bfs (not of VAST_ROOT): the same relative layout is used below it.
VAST_MOUNT = repro_settings.get("BFS_REPRO_VAST_MOUNT", required=False)
VAST_SHARE = r"\\allen\aics\bfs"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*(/[A-Za-z0-9][A-Za-z0-9._+-]*)*$")
SUMS = "SHA256SUMS"


def checked_name(name: str) -> str:
    """A relative folder name of plain components; never absolute, never '..'."""
    name = name.strip("/")
    if not NAME.match(name) or any(p in (".", "..") for p in name.split("/")):
        raise SystemExit(f"--name must be relative components of letters, digits, . _ - + joined by '/': {name!r}")
    return name


def local_root() -> Path:
    """BFS_REPRO_LOCAL_ROOT, which has no default: every local output goes under it."""
    if LOCAL_ROOT is None:
        repro_settings.get("BFS_REPRO_LOCAL_ROOT")  # stops with what to set
    return LOCAL_ROOT


def staging(dest: str, name: str) -> Path:
    """The folder a run writes into: the final folder for local, a local staging folder for vast."""
    name = checked_name(name)
    return local_root() / name if dest == "local" else local_root() / "_staging" / name


def vast_unc(name: str) -> str:
    return VAST_ROOT.rstrip("\\") + "\\" + checked_name(name).replace("/", "\\")


def vast_mounted(name: str) -> Path | None:
    """The mounted path of VAST_ROOT/<name> when the share is mounted (VAST_MOUNT holds BFS_paper_2026; it may be
    a folder inside a larger mount, such as /allen/aics/bfs under /allen), else None."""
    if not VAST_MOUNT or VAST_MOUNT.startswith(("\\\\", "//")) or not Path(VAST_MOUNT, "BFS_paper_2026").is_dir():
        return None
    if not VAST_ROOT.lower().startswith(VAST_SHARE.lower()):
        raise SystemExit(
            f"BFS_REPRO_VAST_ROOT {VAST_ROOT} is not under {VAST_SHARE}, the share BFS_REPRO_VAST_MOUNT mounts"
        )
    rel = VAST_ROOT[len(VAST_SHARE) :].strip("\\").replace("\\", "/")
    return Path(VAST_MOUNT, rel, checked_name(name))


def final(dest: str, name: str) -> str:
    if dest == "local":
        return str(staging("local", name))
    mounted = vast_mounted(name)
    return str(mounted) if mounted else vast_unc(name)


def files(root: Path) -> dict[str, int]:
    """Every regular file under root: relative POSIX path -> size. Symlinks are not followed."""
    out = {}
    for dirpath, _dirs, filenames in os.walk(root):
        for f in filenames:
            p = Path(dirpath, f)
            if p.is_symlink():
                raise SystemExit(f"{p} is a symlink; resolve it before delivering (the copy would not keep it)")
            out[PurePosixPath(p.relative_to(root)).as_posix()] = p.stat().st_size
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def ensure_sums(root: Path, allow_unlisted: tuple[str, ...] = ()) -> dict[str, str]:
    """Read root/SHA256SUMS, writing it first if the run did not. Every other file must be listed in it, except the
    top-level names in allow_unlisted (files a resumed collect is about to write again)."""
    sums_file = root / SUMS
    listed = files(root)
    listed.pop(SUMS, None)
    if not sums_file.exists():
        with open(sums_file, "w", encoding="utf-8", newline="\n") as f:
            for rel in sorted(listed):
                f.write(f"{sha256(root / rel)}  ./{rel}\n")
    sums = {}
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        digest, rel = line.split(None, 1)
        sums[rel.lstrip("*").removeprefix("./")] = digest
    unlisted = sorted(set(listed) - set(sums) - set(allow_unlisted))
    if unlisted:
        raise SystemExit(f"{root}/{SUMS} does not list {len(unlisted)} files, e.g. {unlisted[:3]}")
    return sums


def check_sums(root: Path, sums: dict[str, str]) -> None:
    bad = [rel for rel, digest in sums.items() if sha256(root / rel) != digest]
    if bad:
        raise SystemExit(f"{len(bad)} files under {root} do not match {SUMS}, e.g. {bad[:3]}")


def has_hardlinks(root: Path) -> bool:
    return any(Path(d, f).stat().st_nlink > 1 for d, _, fs in os.walk(root) for f in fs)


def sh(cmd: list[str], ok=(0,)) -> int:
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc not in ok:
        raise SystemExit(f"{cmd[0]} exited {rc}")
    return rc


def winpath(p: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True, check=True).stdout.strip()


def ps(script: str) -> str:
    r = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        cwd="/mnt/c",
    )
    if r.returncode:
        raise SystemExit(f"powershell failed ({r.returncode}): {r.stderr.strip()[:500]}")
    return r.stdout


def unc_files(unc: str) -> dict[str, int]:
    q = unc.replace("'", "''")
    out = ps(
        f"$r='{q}'; if (-not (Test-Path -LiteralPath $r)) {{ exit 0 }}; "
        "Get-ChildItem -LiteralPath $r -Recurse -File -Force | ForEach-Object { "
        "$_.FullName.Substring($r.Length).TrimStart('\\').Replace('\\','/') + \"`t\" + $_.Length }"
    )
    listing = {}
    for line in out.splitlines():
        if line.strip():
            rel, size = line.rstrip("\r").rsplit("\t", 1)
            listing[rel] = int(size)
    return listing


# PowerShell 7 hashes files of a UNC folder in parallel (Windows PowerShell 5 only one at a time).
PWSH7 = os.environ.get("BFS_REPRO_PWSH7", "/mnt/c/Program Files/PowerShell/7/pwsh.exe")


def unc_hashes(unc: str) -> dict[str, str]:
    q = unc.replace("'", "''")
    if os.path.exists(PWSH7):
        r = subprocess.run(
            [
                PWSH7,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                f"$r='{q}'; Get-ChildItem -LiteralPath $r -Recurse -File -Force | ForEach-Object -ThrottleLimit 16 "
                "-Parallel { $h = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256; "
                "$h.Path.Substring($using:r.Length).TrimStart('\\').Replace('\\','/') + \"`t\" + $h.Hash }",
            ],
            capture_output=True,
            text=True,
            cwd="/mnt/c",
        )
        if r.returncode:
            raise SystemExit(f"pwsh failed ({r.returncode}): {r.stderr.strip()[:500]}")
        out = r.stdout
    else:
        out = ps(
            f"$r='{q}'; Get-ChildItem -LiteralPath $r -Recurse -File -Force | Get-FileHash -Algorithm SHA256 | "
            "ForEach-Object { $_.Path.Substring($r.Length).TrimStart('\\').Replace('\\','/') + \"`t\" + $_.Hash }"
        )
    return {
        rel: h.lower() for rel, h in (line.rstrip("\r").rsplit("\t", 1) for line in out.splitlines() if line.strip())
    }


def compare(src: dict[str, int], dst: dict[str, int], where: str) -> None:
    missing = sorted(set(src) - set(dst))
    wrong = sorted(r for r in set(src) & set(dst) if src[r] != dst[r])
    if missing or wrong:
        raise SystemExit(
            f"copy at {where} is incomplete: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(wrong)} with another size (e.g. {wrong[:3]}); the source was kept"
        )


def target_holds_files(dest: str, name: str, src: Path) -> bool:
    """Whether the destination folder of a delivery already holds files (False for a local in-place delivery)."""
    target = final(dest, name)
    if dest == "local" or vast_mounted(name):
        tgt = Path(target)
        if dest == "local" and tgt.resolve() == Path(src).resolve():
            return False
        return tgt.exists() and any(tgt.iterdir())
    return bool(unc_files(target))


def deliver(
    src: Path,
    dest: str,
    name: str,
    move: bool = False,
    verify_hash: bool = False,
    expand_hardlinks: bool = False,
    resume: bool = False,
) -> str:
    """Copy a finished run folder to its destination, check the copy, and (with move) delete the source.

    Returns the destination path. Refuses to write into a destination that already holds files, unless resume is
    set: the caller recorded that this same source had started this same delivery (an interrupted copy)."""
    src = Path(src).resolve()
    if not src.is_dir():
        raise SystemExit(f"{src} is not a folder")
    sums = ensure_sums(src)
    listing = files(src)
    target = final(dest, name)
    if dest == "local":
        tgt = Path(target)
        if tgt.resolve() == src:
            print(f"delivered in place: {tgt}")
            return target
        if not resume and tgt.exists() and any(tgt.iterdir()):
            raise SystemExit(f"{tgt} already holds files; choose another --name")
        tgt.mkdir(parents=True, exist_ok=True)
        sh(["rsync", "-aH", f"{src}/", f"{tgt}/"])
        compare(listing, files(tgt), target)
        if verify_hash:
            check_sums(tgt, sums)
    elif vast_mounted(name):
        tgt = Path(target)
        if not resume and tgt.exists() and any(tgt.iterdir()):
            raise SystemExit(f"{tgt} already holds files; choose another --name")
        tgt.mkdir(parents=True, exist_ok=True)
        sh(["rsync", "-aH", f"{src}/", f"{tgt}/"])
        compare(listing, files(tgt), target)
        if verify_hash:
            check_sums(tgt, sums)
    else:
        if not expand_hardlinks and has_hardlinks(src):
            raise SystemExit(
                f"{src} holds hard links, which robocopy writes as full copies. Mount the share and set "
                "BFS_REPRO_VAST_MOUNT (rsync -aH keeps them), or pass --expand-hardlinks."
            )
        if not resume and unc_files(target):
            raise SystemExit(f"{target} already holds files; choose another --name")
        log = local_root() / "_logs" / (checked_name(name).replace("/", "__") + ".robocopy.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        # robocopy exit codes 0-7 are success (bit 0: files copied, bit 1: extra files, bit 2: mismatches).
        sh(
            [
                "robocopy.exe",
                winpath(src),
                target,
                "/E",
                "/COPY:DAT",
                "/DCOPY:T",
                "/R:3",
                "/W:10",
                "/MT:16",
                "/NP",
                "/NFL",
                "/NDL",
                f"/LOG:{winpath(log)}",
            ],
            ok=range(0, 8),
        )
        compare(listing, unc_files(target), target)
        if verify_hash:
            got = unc_hashes(target)
            bad = [r for r, d in sums.items() if got.get(r) != d]
            if bad:
                raise SystemExit(
                    f"{len(bad)} copied files at {target} do not match {SUMS}, e.g. {bad[:3]}; source kept"
                )
    print(f"delivered {len(listing)} files ({sum(listing.values()) / 1e9:.2f} GB) to {target}")
    if move:
        shutil.rmtree(src)
        print(f"removed the local copy {src}")
    return target


def remove_local(dest: str, name: str, verify_hash: bool = False) -> None:
    """Delete the local copy of a run delivered to VAST, after checking the VAST copy against it once more."""
    if dest != "vast":
        raise SystemExit("remove-local applies to --dest vast runs: a --dest local run's folder is the delivered copy")
    src = staging("vast", name)
    if not src.is_dir():
        raise SystemExit(f"no local copy at {src}")
    sums = ensure_sums(src)
    target = final("vast", name)
    mounted = vast_mounted(name)
    compare(files(src), files(Path(target)) if mounted else unc_files(target), target)
    if verify_hash:
        if mounted:
            check_sums(Path(target), sums)
        else:
            got = unc_hashes(target)
            bad = [r for r, d in sums.items() if got.get(r) != d]
            if bad:
                raise SystemExit(f"{len(bad)} files at {target} do not match {SUMS}; the local copy was kept")
    shutil.rmtree(src)
    print(f"the VAST copy {target} checked out; removed the local copy {src}")


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("path", help="print the folder a run delivers to")
    p.add_argument("--dest", choices=("local", "vast"), required=True)
    p.add_argument("name")
    r = sub.add_parser("run", help="run a command that writes to $OUT / $WORK / {out}, then deliver its folder")
    r.add_argument("--dest", choices=("local", "vast"), required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--verify-hash", action="store_true")
    r.add_argument("--expand-hardlinks", action="store_true")
    r.add_argument("command", nargs=argparse.REMAINDER)
    d = sub.add_parser("deliver", help="copy a finished folder to its destination and check the copy")
    d.add_argument("--dest", choices=("local", "vast"), required=True)
    d.add_argument("--name", required=True)
    d.add_argument("--move", action="store_true", help="delete the source once the copy checked out")
    d.add_argument("--verify-hash", action="store_true")
    d.add_argument("--expand-hardlinks", action="store_true")
    d.add_argument("folder")
    rl = sub.add_parser("remove-local", help="delete a vast run's local copy after re-checking the VAST copy")
    rl.add_argument("--dest", choices=("vast",), required=True)
    rl.add_argument("--name", required=True)
    rl.add_argument("--verify-hash", action="store_true")
    a = ap.parse_args()

    if a.cmd == "path":
        print(final(a.dest, a.name))
        return 0
    if a.cmd == "deliver":
        deliver(Path(a.folder), a.dest, a.name, a.move, a.verify_hash, a.expand_hardlinks)
        return 0
    if a.cmd == "remove-local":
        remove_local(a.dest, a.name, a.verify_hash)
        return 0
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        raise SystemExit("run: give the command after --")
    out = staging(a.dest, a.name)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds files; choose another --name")
    if a.dest == "vast" and not vast_mounted(a.name) and unc_files(vast_unc(a.name)):
        raise SystemExit(f"{vast_unc(a.name)} already holds files; choose another --name")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OUT=str(out), WORK=str(out))
    rc = subprocess.run([c.replace("{out}", str(out)) for c in cmd], env=env).returncode
    if rc:
        print(f"the command exited {rc}; its output stays in {out} and nothing was delivered", file=sys.stderr)
        return rc
    deliver(out, a.dest, a.name, verify_hash=a.verify_hash, expand_hardlinks=a.expand_hardlinks)
    if a.dest == "vast":
        print(
            f"kept the local copy {out}; once agreed: "
            f"python {Path(__file__).name} remove-local --dest vast --name {a.name}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
