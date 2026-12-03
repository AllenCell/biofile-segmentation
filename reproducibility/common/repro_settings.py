"""The reproduction guide's settings, and where the paper's VAST archive holds a file the runs once read locally.

    python3 -I reproducibility/common/repro_settings.py show                # every setting, its value and source
    python3 -I reproducibility/common/repro_settings.py get NAME            # one value (exit 1 if it is not set)
    python3 -I reproducibility/common/repro_settings.py archive             # $BFS_REPRO_VAST_MOUNT/BFS_paper_2026
    python3 -I reproducibility/common/repro_settings.py vast PATH ...       # the archive path of a workstation path
    python3 -I reproducibility/common/repro_settings.py vast-rel PATH ...   # the same, relative to the archive
    python3 -I reproducibility/common/repro_settings.py build-map <00_index/path_map.tsv>   # rewrite vast_paths.tsv

Settings. repro_settings.env (beside this file) names every setting with its default; the file $BFS_REPRO_SETTINGS
names (the same NAME=value format) overrides it, and the environment overrides both. Shell scripts read the same
values through repro_settings.sh.

The archive. Every input of the guide that is not a public download lives under
$BFS_REPRO_VAST_MOUNT/BFS_paper_2026 (VAST_ARCHIVE here), in the per-figure-group layout of its README:
<group>/<category>/<the workstation folder's name>/<the rest of the workstation path>. The recorded tables (project
CSVs, file lists, receipts, case tables) still name the workstation paths the runs used (F:\\..., /mnt/d/...,
/home/derekt/...); vast_paths.tsv maps each workstation folder to its archive folder, so a recorded path is
resolved when it is read and the record itself stays as it was. It is built from the archive's own index,
00_index/path_map.tsv (one row per archived file: VAST path, original path), by `build-map`: one row per
workstation folder whose archived files all lie under one archive folder with the same layout. A path under no
mapped folder is not in the archive, and resolving it is an error.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULTS = HERE / "repro_settings.env"
VAST_MAP = HERE / "vast_paths.tsv"
ARCHIVE_NAME = "BFS_paper_2026"
# Since 2026-12-02 ARCHIVE_NAME holds only the files released with the paper; the rest of the archive is in
# NOT_RELEASED_NAME, at the same relative paths (the tracking workspace is complete there).
NOT_RELEASED_NAME = "BFS_paper_2026_not_released"
# Folders that are complete in NOT_RELEASED_NAME: their released files are in both roots (byte-identical copies), so a
# path inside one resolves to NOT_RELEASED_NAME, where the folder is whole.
COMPLETE_IN_NOT_RELEASED = (
    "CTC_Tracking_Data/BFS_tracking_figure",
    "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS2_perf_benchmark_20261022",
)
PLACEHOLDER = re.compile(r"^__[A-Z_]+__$")
# Workstation folders the author moved into the archive whole, which 00_index/path_map.tsv does not list file by
# file (BFS_paper_2026/README.md): build-map adds them; a folder path_map.tsv does list inside one takes precedence.
MOVED_WHOLE = {
    "D:\\BFS_tracking_figure": "CTC_Tracking_Data/BFS_tracking_figure",  # moved 2026-11-09..11, 3,976,312 files
}
# Workstation files whose bytes the archive holds under another path (sha256 against 00_index/SHA256SUMS, 2026-11-16).
SAME_BYTES = {
    # the H2B cpdino nuclear checkpoint (614022963be8...) the Figure 3/4 republish cases name
    "C:\\dev\\BFS2_2.30.1_3.13\\BFS\\models\\segmentation_models\\nuclei\\H2B_3D_compare_cpdino": (
        "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/models/Project_3.13_single tp_25%_488_40.6%_640/Training/"
        "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_FineTunedModel/training/"
        "H2B_3D_compare_models_200_epoch/model_cpdino/models/models/H2B_3D_compare_cpdino"
    ),
    # the published Figure 5 masks: all 200 files, same names, sha256-identical to the T3_4 republish copy (2026-11-17)
    "F:\\Lattice_20260626_AICS61_H2B_2.34_3.13\\testing\\ruleE_bridgefix_merged": (
        "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3/"
        "T3_4_original_pubmasks_main/segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/"
        "stitched_with_metadata_S0"
    ),
}
# Workstation folders the guide reads that the archive does not hold yet, at the archive folder its layout gives
# them, so that a reader names the archive file it misses. None on 2026-11-17: F:\BFS_CAAX_z_smoothing_20260919 (its 16
# result.json; the 8 cell.tif masks rescore_perimeter_human_masks.py reads are not archived) and
# D:\BFS_repro_main_20261027\fig3\main_trt11, listed here on 2026-11-16, are in 00_index now, so build-map maps them.
NOT_YET_ARCHIVED: dict[str, str] = {}
# Spellings of a path on a workstation disk, which a Beaker job (or another workstation) cannot read.
WORKSTATION_PATH = re.compile(r"^(/mnt/|/home/|/tmp/|/root/|[A-Za-z]:[\\/]|\\\\)")


def _read(path: Path) -> dict[str, str]:
    out = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SystemExit(f"{path}:{n}: not NAME=value: {line!r}")
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def settings() -> dict[str, tuple[str, str]]:
    """NAME -> (value, where it came from) for every setting repro_settings.env names."""
    out = {k: (v, DEFAULTS.name) for k, v in _read(DEFAULTS).items()}
    own = os.environ.get("BFS_REPRO_SETTINGS", "")
    if own:
        for k, v in _read(Path(own).expanduser()).items():
            if k not in out:
                raise SystemExit(f"{own}: {k} is not a setting (repro_settings.env lists them)")
            out[k] = (v, own)
    for k in out:
        if k in os.environ:
            out[k] = (os.environ[k], "environment")
    return out


def get(name: str, required: bool = True) -> str:
    """A setting's value. Required: stop with what to set when it is empty or still a placeholder."""
    all_ = settings()
    if name not in all_:
        raise SystemExit(f"{name} is not a setting (repro_settings.env lists them)")
    value = all_[name][0]
    if required and (not value or PLACEHOLDER.match(value)):
        raise SystemExit(
            f"{name} is not set{' (still the placeholder ' + value + ')' if value else ''}: export it, or put it in the "
            f"file $BFS_REPRO_SETTINGS names; reproducibility/common/repro_settings.env says what it is"
        )
    return value


def vast_mount() -> Path:
    mount = get("BFS_REPRO_VAST_MOUNT")
    if mount.startswith(("\\\\", "//")) and os.name != "nt":
        raise SystemExit(
            f"BFS_REPRO_VAST_MOUNT={mount} is a Windows share path, which this system cannot open: mount the share "
            "(WSL: sudo mkdir -p /allen/aics/bfs && sudo mount -t drvfs '\\\\allen\\aics\\bfs' /allen/aics/bfs) "
            "and set BFS_REPRO_VAST_MOUNT to the mount point"
        )
    return Path(mount)


def vast_archive() -> Path:
    """$BFS_REPRO_VAST_MOUNT/BFS_paper_2026 (it must be reachable)."""
    root = vast_mount() / ARCHIVE_NAME
    if not root.is_dir():
        raise SystemExit(
            f"{root} is not a folder: BFS_REPRO_VAST_MOUNT ({vast_mount()}) must be the mount point of "
            "\\\\allen\\aics\\bfs, the share that holds BFS_paper_2026"
        )
    return root


def vast(rel: str) -> Path:
    """An archive path given relative to the archive (forward or back slashes): in BFS_paper_2026, or, for a file that
    is not released, at the same relative path in BFS_paper_2026_not_released. Inside a COMPLETE_IN_NOT_RELEASED
    folder the path resolves to BFS_paper_2026_not_released, where that folder is whole. Any other folder may hold
    files in both roots: see split_folder()."""
    rel = rel.replace("\\", "/").strip("/")
    if not rel or ".." in rel.split("/"):
        raise SystemExit(f"not a path inside the archive: {rel!r}")
    released = vast_archive() / rel
    other = vast_mount() / NOT_RELEASED_NAME / rel
    if any(rel == c or rel.startswith(c + "/") for c in COMPLETE_IN_NOT_RELEASED) and other.exists():
        return other
    if not released.exists() and other.exists():
        return other
    return released


def split_folder(rel: str) -> bool:
    """True when an archive-relative folder holds files in both roots (so neither copy is the whole folder)."""
    rel = rel.replace("\\", "/").strip("/")
    if any(rel == c or rel.startswith(c + "/") for c in COMPLETE_IN_NOT_RELEASED):
        return False
    return (vast_archive() / rel).is_dir() and (vast_mount() / NOT_RELEASED_NAME / rel).is_dir()


def local_root() -> Path:
    return Path(get("BFS_REPRO_LOCAL_ROOT")).expanduser()


def env_python(env: str) -> str:
    """<the environment's folder>/bin/python for BFS_REPRO_ENV_<env> (env: BASE, BFS2, BFS2_T114, ...)."""
    return str(Path(get(f"BFS_REPRO_ENV_{env}")).expanduser() / "bin" / "python")


def figrepo() -> Path:
    """The local clone of the figures repository (FIGREPO), which must hold FIGREPO_COMMIT."""
    return Path(get("FIGREPO")).expanduser()


def figrepo_commit() -> str:
    return get("FIGREPO_COMMIT")


def under_vast_mount(value: str) -> bool:
    mount = settings()["BFS_REPRO_VAST_MOUNT"][0].rstrip("/\\")
    if not mount:
        return False
    v, m = value.replace("\\", "/").lower(), mount.replace("\\", "/").lower()
    return v == m or v.startswith(m + "/")


def names_unreachable_path(value: str) -> bool:
    """A value a Beaker job cannot read: a workstation path, or a path on the VAST mount (the job sees neither)."""
    return bool(WORKSTATION_PATH.match(value)) or under_vast_mount(value)


# ---------------------------------------------------------------------------------------------------- the map


def _split(path: str) -> tuple[str, list[str]]:
    """A workstation path as (root, components in their own case), whatever its spelling: F:\\a\\b, F:/a/b and
    /mnt/f/a/b are one path (root "F:"); \\\\wsl.localhost\\Ubuntu\\home\\x is /home/x (root "/");
    \\\\allen\\x and /allen/x are one path (root "//")."""
    p = path.strip().replace("\\", "/")
    m = re.match(r"^/mnt/([A-Za-z])(?=/|$)(.*)$", p)
    if m:
        p = f"{m.group(1)}:{m.group(2) or '/'}"
    for wsl in ("//wsl.localhost/Ubuntu/", "//wsl$/Ubuntu/"):
        if p.lower().startswith(wsl.lower()):
            p = "/" + p[len(wsl) :]
    if p.startswith("/allen/"):
        p = "/" + p
    m = re.match(r"^([A-Za-z]):/*(.*)$", p)
    if m:
        return m.group(1).upper() + ":", [c for c in m.group(2).split("/") if c]
    if p.startswith("//"):
        return "//", [c for c in p[2:].split("/") if c]
    if p.startswith("/"):
        return "/", [c for c in p[1:].split("/") if c]
    raise ValueError(f"not an absolute workstation path: {path!r}")


def _key(path: str) -> list[str]:
    """_split as comparable components: the root, then every component in lower case (Windows paths ignore case)."""
    root, parts = _split(path)
    return [root] + [c.lower() for c in parts]


_MAP: list[tuple[list[str], str]] | None = None


def vast_map() -> list[tuple[list[str], str]]:
    """[(workstation folder as _key components, archive folder relative to the archive)], longest first."""
    global _MAP
    if _MAP is None:
        rows = []
        with open(VAST_MAP, encoding="utf-8", newline="") as f:
            for r in csv.DictReader((x for x in f if not x.startswith("#")), delimiter="\t"):
                rows.append((_key(r["workstation_folder"]), r["archive_folder"]))
        _MAP = sorted(rows, key=lambda r: -len(r[0]))
    return _MAP


def vast_row(path: str) -> tuple[int, str] | None:
    """(how many components of the path the matching vast_paths.tsv row covers, its archive folder), or None."""
    key = _key(path)
    for folder, rel in vast_map():
        if key[: len(folder)] == folder:
            return len(folder), rel
    return None


def vast_rel(path: str) -> str:
    """The archive path (relative to the archive, / separators) of a workstation path, or SystemExit."""
    row = vast_row(path)
    if row:
        return "/".join([row[1], *_split(path)[1][row[0] - 1 :]])
    raise SystemExit(
        f"{path} is not in the VAST archive: no folder of reproducibility/common/vast_paths.tsv holds it (built from "
        "BFS_paper_2026/00_index/path_map.tsv; if the file was archived since, run `repro_settings.py build-map`)"
    )


def to_vast(path: str) -> Path:
    """The archive copy of a workstation path, on the VAST mount."""
    return vast(vast_rel(path))


def resolve(path: str | Path) -> Path:
    """A path as a reader on this machine opens it: a workstation path the map places becomes its archive copy; any
    other path (the VAST mount, a repository-relative path, a path this run wrote, or a workstation path the archive
    does not hold) is returned as given, so a reader elsewhere fails on the file it lacks rather than on a guess."""
    text = str(path)
    if WORKSTATION_PATH.match(text) and vast_row(text):
        return to_vast(text)
    return Path(text)


def build_map(path_map: Path) -> list[tuple[str, str, int]]:
    """From 00_index/path_map.tsv: the shallowest workstation folders (below a drive's or a root's first level) all of
    whose archived files have a copy under one archive folder with the same relative layout (a file archived twice,
    in two figure groups, needs only one of its copies there). A drive folder maps as a whole (a file archived later
    in the same layout resolves too); a folder under / or // (a home, a share) is pushed down to the deepest folder
    that holds all of its archived files. An archived file under no such folder gets a row of its own."""
    files = []
    with open(path_map, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            orig = r["original_path"]
            if not WORKSTATION_PATH.match(orig):  # a note in place of a path (a file written on VAST)
                continue
            if _key(orig)[:2] == ["/", "tmp"]:  # a staging scratchpad of the copy, not a workstation folder
                continue
            files.append((r["original_path"], r["vast_path"].replace("\\", "/")))
    # node -> {archived file -> the archive folders its copies imply for the node (None: a copy in another layout)}
    implied: dict[tuple, dict[tuple, set]] = {}
    spelled: dict[tuple, str] = {}
    for orig, vpath in files:
        key, parts, vparts = _key(orig), _split(orig)[1], vpath.split("/")
        common = 0  # components shared at the end of both paths, never the first one below the root
        while (
            common < min(len(parts) - 1, len(vparts) - 1) and parts[-1 - common].lower() == vparts[-1 - common].lower()
        ):
            common += 1
        for depth in range(2, len(key)):
            k = tuple(key[:depth])
            rest = len(key) - depth
            implied.setdefault(k, {}).setdefault(tuple(key), set()).add(
                "/".join(vparts[: len(vparts) - rest]) if rest <= common else None
            )
            spelled.setdefault(k, _spell(orig, depth))
    chosen = {}
    for k in sorted(implied, key=len):
        if any(k[:i] in chosen for i in range(2, len(k))):
            continue
        shared = set.intersection(*(c - {None} for c in implied[k].values()))
        if shared:
            chosen[k] = sorted(shared)[0]
    out = []
    for k, rel in chosen.items():
        keys = list(implied[k])
        if k[0] in ("/", "//"):  # a home or share root: only the folder the archived files are in, not its siblings
            lca = list(keys[0][: len(keys[0]) - 1])
            for other in keys[1:]:
                n = 0
                while n < min(len(lca), len(other) - 1) and lca[n] == other[n]:
                    n += 1
                lca = lca[:n]
            if len(lca) > len(k):
                sample = next(o for o, _ in files if tuple(_key(o)[: len(lca)]) == tuple(lca))
                rel = "/".join([rel, *_split(sample)[1][len(k) - 1 : len(lca) - 1]])
                k = tuple(lca)
                spelled[k] = _spell(sample, len(lca))
        out.append((spelled[k], rel, len(keys)))
    # an archived file under no such folder (its folder's files went to different archive folders) gets its own row
    covered = set(chosen)
    alone: dict[tuple, tuple[str, str]] = {}
    for orig, vpath in sorted(files, key=lambda f: f[1]):
        key = tuple(_key(orig))
        if not any(key[:i] in covered for i in range(2, len(key))):
            alone.setdefault(key, (_spell(orig, len(key)), vpath))
    out += [(local, vpath, 1) for local, vpath in alone.values()]
    listed = {tuple(_key(local)) for local, _rel, _n in out}
    for extra in (MOVED_WHOLE, SAME_BYTES, NOT_YET_ARCHIVED):
        out += [(local, rel, 0) for local, rel in extra.items() if tuple(_key(local)) not in listed]
    return sorted(out)


def _spell(path: str, depth: int) -> str:
    """The first `depth` components of _key(path) (root included), spelled as Windows does for a drive or share
    (F:\\a, \\\\allen\\a) and as POSIX for a root folder (/home/a)."""
    root, parts = _split(path)
    parts = parts[: depth - 1]
    if root == "//":
        return "\\\\" + "\\".join(parts)
    if root == "/":
        return "/" + "/".join(parts)
    return root + "\\" + "\\".join(parts)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    cmd, args = argv[0], argv[1:]
    if cmd == "show":
        for k, (v, src) in settings().items():
            print(f"{k}={v}\t# {src}" if v else f"{k}=\t# not set ({src})")
        return 0
    if cmd == "get" and len(args) == 1:
        print(get(args[0]))
        return 0
    if cmd == "archive" and not args:
        print(vast_archive())
        return 0
    if cmd in ("vast", "vast-rel") and args:
        for a in args:
            print(to_vast(a) if cmd == "vast" else vast_rel(a))
        return 0
    if cmd == "build-map" and len(args) == 1:
        rows = build_map(Path(args[0]))
        with open(VAST_MAP, "w", encoding="utf-8", newline="\n") as f:
            f.write(
                "# Workstation folder (or file) -> its archive folder (or file), relative to BFS_paper_2026, built by\n"
                "# `repro_settings.py build-map <BFS_paper_2026/00_index/path_map.tsv>`; read by repro_settings.vast_rel.\n"
                "workstation_folder\tarchive_folder\tarchived_files\n"
            )
            for local, rel, n in rows:
                f.write(f"{local}\t{rel}\t{n}\n")
        print(f"{VAST_MAP}: {len(rows)} rows from {args[0]}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
