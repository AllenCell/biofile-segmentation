"""List, check, download and cut file lists for the paper's raw sources (stdlib only).

Reads public_data_manifest.csv beside this file, the authoritative list of raw sources (one row per object,
keyed by source_id, with its public URL, size and S3 version), and raw_data_manifest.csv, which says how each
display item uses them (one row per display item, source and route). common/check_manifests.py keeps the two
in agreement.

usage:
  python3 -I fetch_raw.py list     [--figure F] [--source ID] [--role R] [--file NAME] [--in-figure] [--indirect]
  python3 -I fetch_raw.py check    [same selectors]
  python3 -I fetch_raw.py download DIR [same selectors]
  python3 -I fetch_raw.py filelist IN_CSV OUT_CSV [--file NAME] [--scenes 0,8] [--local DIR]

Each selector may repeat, and a source must match every kind of selector given.
- --figure names a display item exactly as the manuscript does ("Figure 2", "Figure S13", "Table S4",
  "Graphical abstract", "Video S1"; "Figure 2" does not match "Figure S2"), or a companion page named in
  raw_data_manifest.csv ("Membrane perimeter review"). It selects the sources whose used_by_figures names it.
  A source that serves the item only `(indirect)`ly (it trained a model the item shows) is left out unless
  --indirect is given.
- --in-figure leaves out Figure 7's `(plate container only)` scenes, which were never segmented.
- --source matches source_id; --role a role token (raw_acquisition, black_reference, external_public_dataset,
  ground_truth_annotation, training_data, evaluation_data, recipe_example); --file a file name exactly.

`check` sends an HTTP HEAD per public URL and compares Content-Length with `size_bytes`. `download` also fetches
the black reference of every selected file that raw_data_manifest.csv names one for, prints the total first,
resumes partial files (curl -C -) and never overwrites a complete one. A source with no public copy
(public_status not_public_yet) is listed and skipped, and so is a source whose URL is a web page rather than a
file (the published CTC scores). The Figure 5 lattice series is public as its 1,600 tile CZIs and the concatenated CZI (about 3 TB);
the stitched OME-TIFFs that BFS reads are not public yet.

`filelist` writes a copy of a BFS file list that keeps only the rows whose ND2 is one of --file and whose
scene_index is one of --scenes (either filter may be omitted), and rewrites `path`, `br_path` and `bead_path`
from \\\\allen paths to the public S3 URL BFS can read directly, or with --local to DIR/<file name>.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent
PUBLIC = HERE / "public_data_manifest.csv"
RAW = HERE / "raw_data_manifest.csv"


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def uses(source):
    """used_by_figures -> {item: qualifier}"""
    out = {}
    for part in (p.strip() for p in source["used_by_figures"].split(";")):
        if part:
            item, _, qual = part.partition(" (")
            out[item] = qual.rstrip(")")
    return out


def roles(source):
    return {t.split(" (")[0].strip() for t in source["role"].split(";")}


def url_name(url):
    return urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).name)


def select(sources, raw, args):
    pages = {}  # raw_data_manifest.csv `figure` (display item or companion page) -> source_ids
    for r in raw:
        pages.setdefault(r["figure"], set()).add(r["source_id"])
    out = []
    for s in sources:
        sid, used = s["source_id"], uses(s)
        if s["role"].startswith("figure_asset"):
            continue  # a processed asset on the VAST archive (no public URL yet), not a raw source
        if args.source and sid not in args.source:
            continue
        if args.role and not roles(s) & set(args.role):
            continue
        if (
            args.file
            and s["file_name"] not in args.file
            and not any(r["source_id"] == sid and r["raw_file_name"] in args.file for r in raw)
        ):
            continue
        if args.figure and not any(
            (f in used and (used[f] != "indirect" or args.indirect)) or sid in pages.get(f, ()) for f in args.figure
        ):
            continue
        if args.in_figure and "plate container only" in used.values():
            continue
        out.append(s)
    if not out:
        sys.exit("no source matches; try `list` without selectors")
    return out


def black_references(chosen, sources, raw):
    """the sources of the black references raw_data_manifest.csv names for the chosen files"""
    ids = {s["source_id"] for s in chosen}
    names = set()
    for r in raw:
        text = r["black_reference_file"].split(" (")[0].strip()
        if r["source_id"] in ids and text.lower().endswith(".nd2"):
            names.add(PureWindowsPath(text).name.lower())
    return [s for s in sources if s["file_name"].lower() in names and s["source_id"] not in ids]


def cmd_list(sources, raw, args):
    for s in select(sources, raw, args):
        where = s["public_url"] or f"NOT PUBLIC ({s['public_status']})"
        print(f"{s['source_id']} | {s['file_name'][:80]} | {s['size_bytes'] or '?'} B | {where}")


def cmd_check(sources, raw, args):
    bad = 0
    for url, size in sorted({(s["public_url"], s["size_bytes"]) for s in select(sources, raw, args)}):
        if not url.startswith("http"):
            continue
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as resp:
                got = resp.headers["Content-Length"]
            ok = not size or got == size
            print(f"{'ok  ' if ok else 'SIZE'} {got} {url}")
            bad += not ok
        except Exception as e:  # noqa: BLE001 - report every URL, fail at the end
            print(f"FAIL {e} {url}")
            bad += 1
    sys.exit(1 if bad else 0)


def cmd_download(sources, raw, args):
    if not shutil.which("curl"):
        sys.exit("curl is needed for download (resumable); install it or fetch the URLs from `list` yourself")
    chosen = select(sources, raw, args)
    chosen += black_references(chosen, sources, raw)
    files = {}
    for s in chosen:
        if not s["public_url"]:
            print(f"skipped, not public: {s['source_id']} ({s['public_status']})")
        elif "." in url_name(s["public_url"]):
            files[s["public_url"]] = s
        else:
            print(f"skipped, a web page, not a file: {s['source_id']}: {s['public_url']}")
    print(f"{len(files)} files, {sum(int(s['size_bytes'] or 0) for s in files.values()):,} B")
    dest = Path(args.dir)
    dest.mkdir(parents=True, exist_ok=True)
    for url in sorted(files):
        target = dest / url_name(url)
        print(f"-> {target}")
        subprocess.run(["curl", "-fL", "-C", "-", "-o", str(target), url], check=True)


def cmd_filelist(sources, raw, args):
    names = {url_name(s["public_url"]): s["public_url"] for s in sources if s["public_url"].startswith("https://s3.")}
    scenes = {s.strip() for s in args.scenes.split(",")} if args.scenes else None
    with open(args.in_csv, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, src = list(reader.fieldnames or []), list(reader)

    def relocate(value):
        name = PureWindowsPath(value).name if value.startswith("\\\\") else Path(value).name
        if not value or name not in names:
            return value
        return os.path.join(args.local, name) if args.local else names[name]

    kept = []
    for r in src:
        if args.file and PureWindowsPath(r["path"]).name not in args.file and Path(r["path"]).name not in args.file:
            continue
        if scenes is not None and r.get("scene_index", "").strip() not in scenes:
            continue
        for col in ("path", "br_path", "bead_path"):
            if col in r:
                r[col] = relocate(r[col])
        kept.append(r)
    if not kept:
        sys.exit(f"no row of {args.in_csv} matches --file/--scenes")
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(kept)
    print(f"wrote {args.out_csv}: {len(kept)} of {len(src)} rows")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "check", "download"):
        s = sub.add_parser(name)
        if name == "download":
            s.add_argument("dir")
        s.add_argument("--figure", action="append")
        s.add_argument("--source", action="append")
        s.add_argument("--role", action="append")
        s.add_argument("--file", action="append")
        s.add_argument("--in-figure", action="store_true")
        s.add_argument("--indirect", action="store_true")
    s = sub.add_parser("filelist")
    s.add_argument("in_csv")
    s.add_argument("out_csv")
    s.add_argument("--file", action="append")
    s.add_argument("--scenes")
    s.add_argument("--local")
    args = p.parse_args()
    {"list": cmd_list, "check": cmd_check, "download": cmd_download, "filelist": cmd_filelist}[args.cmd](
        read(PUBLIC), read(RAW), args
    )


if __name__ == "__main__":
    main()
