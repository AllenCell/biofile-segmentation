"""Build ../datasets.csv and the per-dataset file lists from datasets_spec.py.

Read-only on every data drive. Sizes and file counts come from `find -printf` listings
(made by walk_all.sh), so no multi-terabyte folder is read twice.

Usage (from this folder):

    python3 build_datasets.py --walks <listing index.tsv> [--walks <more index.tsv> ...] \
        --hashes sha256/single_files.sha256 --network network_stat.tsv --out ../datasets.csv --filelists filelists

    python3 build_datasets.py --replay ../datasets.csv --out /tmp/datasets.csv && cmp ../datasets.csv /tmp/datasets.csv

--replay proves that the spec still builds the committed table without walking a drive: it takes the measured cells
of every local, network and s3 row (size_bytes, file_count, symlinks, unique_bytes, hardlinked_files, status,
sha256_or_manifest and the hard-link and symlink sentences the builder appends to notes) from the given CSV, builds
every other cell from the spec, and writes only --out. A spec that no longer matches the table (a changed note,
reason, figure list or path, a row added or dropped) makes the output differ. Rows of kind `vast` (copies made
straight to the VAST archive, sized from the copy) and `git` take every cell from the spec in both modes.

A listing index is a TSV of `<walked root>\t<listing file>`. Each listing line is
`type\tsize\tmtime_epoch\trelative_path\tlink_target[\tinode\tlink_count]` (find -printf
'%y\t%s\t%T@\t%P\t%l\t%i\t%n\n'). With the inode fields, unique_bytes counts each hard-linked file once.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import gzip
import importlib.util
import io
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL: dict[str, str] = {}
MULTI_BY_ROW: dict[str, tuple[int, dict[str, int]]] = {}
LINKS: dict[tuple[str, str, bool], int] = {}

COLUMNS = [
    "dataset_id",
    "figures",
    "role",
    "windows_path",
    "wsl_path",
    "host",
    "size_bytes",
    "file_count",
    "sha256_or_manifest",
    "source_of_record",
    "copy_needed",
    "notes",
    "parent_dataset_id",
    "copy_root",
    "copy_reason",
    "status",
    "symlinks",
    "unique_bytes",
    "hardlinked_files",
]

ROLES = {
    "raw_acquisition",
    "black_reference",
    "preprocessed",
    "bfs_run_output",
    "frozen_figure_input",
    "model_weights",
    "trt_engine",
    "human_annotation",
    "benchmark_output",
    "code_archive",
}
MEASURED = ("size_bytes", "file_count", "symlinks", "unique_bytes", "hardlinked_files", "status", "sha256_or_manifest")
HARD_RE = r"\d+ files have more than one hard link: a copy that does not keep hard links writes size_bytes, rsync -aH writes about unique_bytes\."
LINK_RE = r"Symlinks point into folders outside it: .*\."


def join(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def replay_auto(d: dict, csv_notes: str) -> str:
    """the hard-link and symlink sentences of a committed note, given the spec's own text around them"""
    head, tail = d.get("notes", ""), d.get("dated_notes", "")
    if not (csv_notes.startswith(head) and csv_notes.endswith(tail)):
        return "<<the spec's notes or dated_notes do not match this row>>"
    middle = csv_notes[len(head) : len(csv_notes) - len(tail)].strip(" ")
    if middle and not re.fullmatch(f"({HARD_RE})?( ?{LINK_RE})?", middle):
        return f"<<not a builder sentence: {middle[:60]}>>"
    return middle


def load_spec(path: Path) -> list[dict]:
    spec = importlib.util.spec_from_file_location("datasets_spec", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DATASETS


def windows_path(wsl: str, kind: str) -> str:
    if kind != "local":
        return wsl
    if wsl.startswith("/mnt/") and len(wsl) > 6 and wsl[6] in "/":
        return f"{wsl[5].upper()}:\\" + wsl[7:].replace("/", "\\")
    if wsl.startswith("/mnt/") and len(wsl) == 6:
        return f"{wsl[5].upper()}:\\"
    if wsl.startswith("/home/"):
        return "\\\\wsl.localhost\\Ubuntu" + wsl.replace("/", "\\")
    return wsl


def host_of(wsl: str, kind: str) -> str:
    if kind == "network":
        return "\\\\allen (network share)"
    if kind == "s3":
        return "S3 production.files.allencell.org (Allen cloud)"
    if kind == "git":
        return "GitHub (git repository)"
    if kind == "gitlocal":
        return "local git clone only"
    if wsl.startswith("/mnt/vast_models"):
        return "\\\\allen\\aics\\lumenoid (VAST, network)"
    if wsl.startswith("/mnt/") and len(wsl) > 5:
        return f"{wsl[5].upper()}: (local drive)"
    if wsl.startswith("/home/"):
        return "WSL /home (Ubuntu ext4 virtual disk)"
    return "unknown"


class Walks:
    """Prefix queries over find listings."""

    def __init__(self) -> None:
        self.roots: dict[str, Path] = {}
        self.cache: dict[str, list[tuple[str, int, float, str, str]]] = {}
        self.ino: dict[str, dict[str, str]] = {}
        self.has_ino: set[str] = set()

    def add_index(self, index: Path) -> None:
        for line in index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            root, listing = line.split("\t")
            lp = Path(listing)
            if not lp.is_absolute():
                lp = index.parent / lp
            if lp.exists():
                self.roots[root.rstrip("/")] = lp

    def root_for(self, path: str) -> str | None:
        best = None
        for r in self.roots:
            if path == r or path.startswith(r + "/"):
                if best is None or len(r) > len(best):
                    best = r
        return best

    def entries(self, root: str):
        if root not in self.cache:
            out = []
            with open(self.roots[root], encoding="utf-8", errors="surrogateescape") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 5:
                        continue
                    t, s, m, p = parts[0], parts[1], parts[2], parts[3]
                    if len(parts) >= 7:  # listing with inode and link count (walk_all.sh)
                        link = parts[4]
                        self.has_ino.add(root)
                        if t == "f" and parts[6] not in ("1", ""):
                            self.ino.setdefault(root, {})[p] = parts[5]
                    else:
                        link = "\t".join(parts[4:])
                    try:
                        out.append((t, int(s), float(m), p, link))
                    except ValueError:
                        continue
            self.cache[root] = out
        return self.cache[root]

    def multi_links(self, path: str):
        """{relative path: inode} of files with more than one hard link, or None without inode data."""
        root = self.root_for(path)
        if root is None:
            return None
        self.entries(root)
        if root not in self.has_ino:
            return None
        rel = path[len(root) :].lstrip("/")
        res = {}
        for p, ino in self.ino.get(root, {}).items():
            if rel == "":
                res[p] = ino
            elif p.startswith(rel + "/"):
                res[p[len(rel) + 1 :]] = ino
            elif p == rel:
                res[""] = ino
        return res

    def under(self, path: str):
        root = self.root_for(path)
        if root is None:
            return None
        rel = path[len(root) :].lstrip("/")
        res = []
        for t, s, m, p, link in self.entries(root):
            if rel == "":
                res.append((t, s, m, p, link))
            elif p == rel:
                res.append((t, s, m, "", link))
            elif p.startswith(rel + "/"):
                res.append((t, s, m, p[len(rel) + 1 :], link))
        return res


DIRECT_MULTI: dict[str, dict[str, str]] = {}


def direct_walk(path: str):
    """os.walk a small path that no listing covers (never follows links)."""
    res = []
    multi = DIRECT_MULTI.setdefault(path, {})
    if os.path.islink(path) or os.path.isfile(path):
        st = os.lstat(path)
        t = "l" if os.path.islink(path) else "f"
        res.append((t, st.st_size, st.st_mtime, "", os.readlink(path) if t == "l" else ""))
        return res
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        rel_dir = os.path.relpath(dirpath, path)
        for name in dirnames + filenames:
            full = os.path.join(dirpath, name)
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            if os.path.islink(full):
                st = os.lstat(full)
                res.append(("l", st.st_size, st.st_mtime, rel, os.readlink(full)))
            elif name in filenames:
                st = os.lstat(full)
                res.append(("f", st.st_size, st.st_mtime, rel, ""))
                if st.st_nlink > 1:
                    multi[rel] = str(st.st_ino)
    return res


def write_filelist(path: Path, entries) -> None:
    rows = sorted((e for e in entries if e[0] in ("f", "l")), key=lambda e: e[3])
    buf = io.StringIO()
    buf.write("path\ttype\tsize_bytes\tmtime_utc\tlink_target\n")
    for t, s, m, p, link in rows:
        mt = dt.datetime.fromtimestamp(m, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        buf.write(f"{p}\t{t}\t{s}\t{mt}\t{link}\n")
    data = buf.getvalue().encode("utf-8", errors="surrogateescape")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            gz.write(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(HERE / "datasets_spec.py"))
    ap.add_argument("--walks", action="append", default=[])
    ap.add_argument("--hashes", action="append", default=[])
    ap.add_argument("--network", default=str(HERE / "network_stat.tsv"))
    ap.add_argument("--out", default=str(HERE.parent / "datasets.csv"))
    ap.add_argument("--filelists", default=str(HERE / "filelists"))
    ap.add_argument("--replay", help="committed datasets.csv to take the measured cells from (see the docstring)")
    args = ap.parse_args()
    replay = {}
    if args.replay:
        with open(args.replay, newline="", encoding="utf-8") as fh:
            replay = {r["dataset_id"]: r for r in csv.DictReader(fh)}

    spec = load_spec(Path(args.spec))
    walks = Walks()
    for w in args.walks:
        walks.add_index(Path(w))
    sha = {}
    for h in args.hashes:
        for line in Path(h).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                digest, p = line.split(None, 1)
                sha[p.strip().lstrip("*")] = digest
    network = {}
    npath = Path(args.network)
    if npath.exists():
        with npath.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                network[r["path"]] = r

    ids = [d["dataset_id"] for d in spec]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"duplicate dataset_id: {sorted(dup)}")

    # parent = nearest row whose local path contains this row's path
    local = [d for d in spec if d.get("kind", "local") == "local"]
    for d in spec:
        d.setdefault("kind", "local")
        if d["role"] not in ROLES:
            sys.exit(f"{d['dataset_id']}: unknown role {d['role']}")
        if d["copy_needed"] not in ("yes", "no", "decide"):
            sys.exit(f"{d['dataset_id']}: copy_needed must be yes/no/decide")
        parent = d.get("parent")
        if parent is None and d["kind"] == "local":
            best = None
            for o in local:
                if o is d or o.get("glob"):
                    continue
                if d["path"].startswith(o["path"].rstrip("/") + "/"):
                    if best is None or len(o["path"]) > len(best["path"]):
                        best = o
            parent = best["dataset_id"] if best else ""
        d["_parent"] = parent or ""
    by_id = {d["dataset_id"]: d for d in spec}

    def ancestors(d):
        p = d["_parent"]
        while p:
            yield by_id[p]
            p = by_id[p]["_parent"]

    out_rows = []
    fl_dir = Path(args.filelists)
    has_list: dict[str, bool] = {}
    # parents before children, so a child can point into its ancestor's file list
    order = sorted(spec, key=lambda d: (d["kind"] != "local", d["path"].count("/")))
    computed: dict[str, dict] = {}
    for d in order:
        kind = d["kind"]
        path = d["path"]
        size = count = links = unique = hard = ""
        manifest = d.get("manifest", "")
        status = d.get("status", "present")
        link_targets: set[str] = set()
        if args.replay and kind in ("local", "network", "s3"):
            r = replay.get(d["dataset_id"])
            if r is None:
                sys.exit(f"--replay: {d['dataset_id']} is in the spec but not in {args.replay}")
            measured = dict(zip(("size", "count", "links", "unique", "hard", "status", "manifest"),
                                (r[c] for c in MEASURED), strict=True))
            computed[d["dataset_id"]] = dict(measured, link_targets=set(), auto=replay_auto(d, r["notes"]))
            continue
        if kind in ("network", "s3"):
            n = network.get(path)
            s3 = network.get(d.get("s3", ""))
            if n and n.get("state") == "file":
                size, count = n["size_bytes"], "1"
                status = "present" + ("; also in Allen FMS S3" if s3 and s3.get("state") == "file" else "")
            elif s3 and s3.get("state") == "file":
                size, count = s3["size_bytes"], "1"
                status = "not found at the \\\\allen path; present in Allen FMS S3"
            elif n:
                status = n.get("state", "unknown")
            else:
                status = "not checked"
        elif kind in ("git", "gitlocal", "vast"):
            size = str(d.get("size_bytes", ""))
            count = str(d.get("file_count", ""))
        else:
            fresh = str(d.get("status", "")).startswith("in progress")
            pattern = d.get("glob")
            if pattern:
                # files directly in the folder only: scan it, never walk it
                entries = []
                with os.scandir(path) as it:
                    for de in it:
                        if fnmatch.fnmatch(de.name, pattern) and (de.is_file(follow_symlinks=False) or de.is_symlink()):
                            st = de.stat(follow_symlinks=False)
                            t = "l" if de.is_symlink() else "f"
                            entries.append((t, st.st_size, st.st_mtime, de.name, os.readlink(de.path) if t == "l" else ""))
                multi = None
            else:
                entries = None if fresh else walks.under(path)
                multi = None if fresh else walks.multi_links(path)
            if pattern:
                pass
            elif entries is None and d.get("filelist", True) is False:
                entries = []
                status = "not sized: its listing was not complete when this table was built"
            elif entries is None or not entries:
                entries = direct_walk(path) if os.path.lexists(path) else []
                multi = DIRECT_MULTI.get(path)
            if not os.path.lexists(path):
                status = "missing" if not status.startswith("not yet created") else status
            files = [e for e in entries if e[0] == "f"]
            lk = [e for e in entries if e[0] == "l"]
            sized = not status.startswith("not sized") and os.path.lexists(path)
            size = str(sum(e[1] for e in files)) if sized else ""
            count = str(len(files)) if sized else ""
            links = str(len(lk)) if sized else ""
            unique = hard = ""
            if sized and multi is not None:
                seen: dict[str, int] = {}
                plain = 0
                for e in files:
                    ino = multi.get(e[3])
                    if ino is None:
                        plain += e[1]
                    else:
                        seen[ino] = e[1]
                unique = str(plain + sum(seen.values()))
                hard = str(sum(1 for e in files if e[3] in multi))
                MULTI_BY_ROW[d["dataset_id"]] = (plain, seen)
            link_targets = {e[4] for e in lk}
            is_file = os.path.isfile(path) and not os.path.islink(path) and not pattern
            listed_anc = next((a for a in ancestors(d) if has_list.get(a["dataset_id"])), None)
            if is_file:
                if not manifest:
                    manifest = sha.get(path, "not hashed")
            elif status != "missing":
                if listed_anc is None and d.get("filelist", True):
                    write_filelist(fl_dir / f"{d['dataset_id']}.tsv.gz", entries)
                    has_list[d["dataset_id"]] = True
                    own = f"datasets_verification/filelists/{d['dataset_id']}.tsv.gz (file list + sizes)"
                    manifest = f"{manifest}; {own}" if manifest else own
                elif not manifest and listed_anc is None:
                    manifest = "no file list: a development workspace; its cited subfolders are rows with their own lists"
                elif not manifest and listed_anc is not None:
                    rel = path[len(listed_anc["path"].rstrip("/")) + 1 :]
                    where = f"{rel}/{pattern}" if pattern else f"{rel}/"
                    manifest = (
                        f"datasets_verification/filelists/{listed_anc['dataset_id']}.tsv.gz, entries under {where}"
                    )
        if kind == "local" and status != "missing" and d.get("filelist", True):
            for e in entries:
                if e[0] != "l":
                    continue
                full = path if e[3] == "" else f"{path}/{e[3]}"
                if full not in REAL:
                    REAL[full] = os.path.realpath(full)
                tgt = REAL[full]
                key = (d["dataset_id"], os.path.dirname(tgt), os.path.exists(tgt))
                LINKS[key] = LINKS.get(key, 0) + 1
        computed[d["dataset_id"]] = dict(
            size=size,
            count=count,
            links=links,
            manifest=manifest,
            status=status,
            link_targets=link_targets,
            unique=unique,
            hard=hard,
        )
    for d in spec:
        kind = d["kind"]
        path = d["path"]
        c = computed[d["dataset_id"]]
        size, count, links, manifest, status, link_targets = (
            c["size"], c["count"], c["links"], c["manifest"], c["status"], c["link_targets"]
        )
        anc_yes = any(a["copy_needed"] == "yes" for a in ancestors(d))
        copy_root = "yes" if d["copy_needed"] == "yes" and not anc_yes and kind != "vast" else "no"
        notes = d.get("notes", "")
        if "auto" in c:
            notes = join(notes, c["auto"])
            link_targets = set()
        elif c["hard"] not in ("", "0"):
            notes = (notes + " " if notes else "") + (
                f"{c['hard']} files have more than one hard link: a copy that does not keep hard links writes "
                f"size_bytes, rsync -aH writes about unique_bytes."
            )
        if link_targets:
            external = sorted({os.path.dirname(t) for t in link_targets if t.startswith("/") and not t.startswith(path + "/")})
            if external:
                shown = "; ".join(external[:3]) + (f"; +{len(external) - 3} more" if len(external) > 3 else "")
                notes = (notes + " " if notes else "") + f"Symlinks point into folders outside it: {shown}."
        notes = join(notes, d.get("dated_notes", ""))
        out_rows.append(
            {
                "dataset_id": d["dataset_id"],
                "figures": d["figures"],
                "role": d["role"],
                "windows_path": d.get("windows_path")
                or windows_path(path, kind) + (("\\" + d["glob"]) if d.get("glob") else ""),
                "wsl_path": d["wsl_path"]
                if "wsl_path" in d
                else (path + ("/" + d["glob"] if d.get("glob") else "")) if kind == "local" else "",
                "host": d.get("host") or host_of(path, kind),
                "size_bytes": size,
                "file_count": count,
                "sha256_or_manifest": manifest,
                "source_of_record": d["source"],
                "copy_needed": d["copy_needed"],
                "notes": notes,
                "parent_dataset_id": d["_parent"],
                "copy_root": copy_root,
                "copy_reason": d["why"],
                "status": status,
                "symlinks": links,
                "unique_bytes": c["unique"],
                "hardlinked_files": c["hard"],
            }
        )

    if args.replay:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(out_rows)
        print(f"{len(out_rows)} rows -> {args.out} (replay of {args.replay}; no file lists, symlinks.tsv or totals.tsv)")
        return

    with open(Path(args.filelists).parent / "symlinks.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["dataset_id", "n_links", "target_dir", "target_exists"])
        for (did, tdir, ok), n in sorted(LINKS.items()):
            w.writerow([did, n, tdir, "yes" if ok else "no"])

    # bytes to copy per host: copy roots only; hard links counted once across all roots of a drive
    tot: dict[str, list] = {}
    for r in out_rows:
        if r["copy_root"] != "yes" or not r["size_bytes"]:
            continue
        t = tot.setdefault(r["host"], [0, 0, 0, {}, 0])
        t[0] += 1
        t[1] += int(r["size_bytes"])
        if r["dataset_id"] in MULTI_BY_ROW:
            plain, seen = MULTI_BY_ROW[r["dataset_id"]]
            t[2] += plain
            t[3].update(seen)
        else:
            t[2] += int(r["size_bytes"])
            t[4] += 1
    with open(Path(args.filelists).parent / "totals.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["host", "copy_roots", "bytes_plain_copy", "bytes_hardlinks_once", "roots_without_inode_data"])
        for h, (n, b, plain, seen, noino) in sorted(tot.items()):
            w.writerow([h, n, b, plain + sum(seen.values()), noino])

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    print(f"{len(out_rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
