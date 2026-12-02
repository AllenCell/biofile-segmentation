"""Check that every path the provenance records and guides name maps to a row of ../datasets.csv.

Usage (from this folder, after build_datasets.py):

    python3 coverage.py --csv ../datasets.csv --occurrences path_occurrences.tsv \
        --symlinks symlinks.tsv --figrepo <bfs-paper-figures checkout at 958e372> --out coverage.md

Read-only. Writes coverage.md and coverage_map.tsv (one line per occurrence and the row it maps to).
"""

from __future__ import annotations

import argparse
import collections
import csv
import fnmatch
import os
import re
import subprocess
from pathlib import Path

GUIDE_KINDS = {"guide_md"}
RECORD_KINDS = {
    "fig_PROVENANCE.md",
    "fig_provenance_current",
    "fig_provenance_superseded",
    "fig_manifest_source_path",
    "fig_manifest_local_path",
    "fig_receipt",
}

# Paths deliberately left out of datasets.csv, with the reason (checked by hand; see EVIDENCE.md).
KNOWN = [
    (re.compile(r"Labelfree_8816_3D_BoundingBox"),
     "another project (1.2 TB) that a parameter snapshot's file_list_csv/raw points at by mistake (Fig 3 "
     "discrepancy); not an input of any figure"),
    (re.compile(r"single tp_25\.2%_488_20\.3%_640"),
     "stale file_list_csv value inside the Fig 4 pinned parameter CSVs; not an input of any figure"),
    (re.compile(r"3500008293_20260622_40X_Nikon0_Beads", re.I),
     "stale 'raw' value inside pinned parameter CSVs (a 20 GB bead acquisition on \\\\allen); not an input"),
    (re.compile(r"3500008816_20260624_(?!B2_1\.nd2)", re.I),
     "other wells of label-free plate 3500008816 in a file list recorded by performance/paper_params; only "
     "B2_1 feeds a figure (row raw_nd2_nikon_20260624_B2_1)"),
    (re.compile(r"/home/derekt/bfs_wt/reprodoc"), "this BFS worktree (the guides themselves, in git)"),
    (re.compile(r"<redacted>"),
     "a colleague's classifier path left in parameter CSVs (username redacted); it is not on this workstation, and Fig 1 C used "
     "model_caax_random_forest"),
    (re.compile(r"megaseg_checkpoint/epoch_650\.ckpt"),
     "an earlier MegaSeg checkpoint read only by S1's epoch check; S1 used last.ckpt (row model_megaseg_last)"),
    (re.compile(r"BFS_training[\\/]+Lattice_AICS61_full_cellpose"),
     "project_root value in the pinned Fig 5 training CSV; that folder does not exist"),
    (re.compile(r"proj0[\\/]*$"), "the FMS proj0 prefix as a constant in a script, not a dataset"),
    (re.compile(r"^(F: |Frozen figure tables)"),
     "prose source_path, not a path: the exact sources are in the files it delegates to (scanned as "
     "fig_manifest_delegated) or in the figures repository's data/"),
]

# Unmapped categories, tested in order on the resolved (or raw) path.
CATEGORIES = [
    (
        "figures repository checkout (files in git; covered by figures_repo_frozen_data)",
        re.compile(
            r"^/home/derekt/bfs_wt/(figrep|figures-review)|^/mnt/c/dev/bfs-paper-figures(/|$)|"
            r"^/mnt/c/Users/derekt/Documents/GitHub/bfs-paper-figures(/|$)|^(data|src|scripts|reviews|figures)/"
        ),
    ),
    (
        "BFS git checkout or worktree (code, identified by commit in the guides)",
        re.compile(
            r"^/home/derekt/bfs_wt(/|$)|^/mnt/c/dev/(BFS_[^/]+|bfs_main|regen_wt|BFS2_NoGPL3_BranchTest|"
            r"BFS2_main_source|bfs2_refactor-state-management-I4Dt5)(/|$)"
        ),
    ),
    (
        "software environment (conda env, venv or interpreter; recorded in env/*.pip.txt or the guides)",
        re.compile(
            r"^/home/derekt/miniforge3|/\.venv(-cp3)?(/|$)|python(\.exe)?$|^/mnt/c/Users/derekt/AppData|"
            r"^/mnt/c/dev/BFS2_[0-9][^/]*(/BFS)?$|/\.uv-"
        ),
    ),
    (
        "system font (hashes recorded in the guides; Microsoft Arial is not redistributable data)",
        re.compile(r"^/mnt/c/Windows/Fonts"),
    ),
    ("drive root or mount name in prose", re.compile(r"^(/mnt/[a-z]/?|/mnt/(allen|wsl|wslg)|[A-Z]:\\?|/mnt/c/Users)$")),
    ("pattern or placeholder, not a path", re.compile(r"[{}<>*]|\.\.\.|…")),
]


def norm_unc(raw: str) -> str:
    s = raw.replace("\\\\\\\\", "\\\\")  # JSON-escaped
    s = re.sub(r"\\\\+", r"\\", s)  # collapse
    s = "\\" + s if s.startswith("\\") and not s.startswith("\\\\") else s
    s = s.split(",")[0].strip()
    m = re.search(r"\.nd2", s, re.IGNORECASE)
    if m:
        s = s[: m.end()]
    if s.lower().startswith("//allen/"):
        s = "\\\\" + s[2:].replace("/", "\\")
    return s.rstrip(".`'\" ")


def load_rows(path: Path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../datasets.csv")
    ap.add_argument("--occurrences", default="path_occurrences.tsv")
    ap.add_argument("--symlinks", default="symlinks.tsv")
    ap.add_argument("--figrepo", required=True)
    ap.add_argument("--out", default="coverage.md")
    ap.add_argument("--map-out", default="coverage_map.tsv")
    args = ap.parse_args()

    rows = load_rows(Path(args.csv))
    local = []
    unc = []
    for r in rows:
        w = r["wsl_path"]
        if w.startswith("/"):
            if "*" in w:
                base, pat = w.rsplit("/", 1)
                local.append((base, pat, r))
            else:
                local.append((w.rstrip("/"), None, r))
        if r["windows_path"].startswith("\\\\allen"):
            unc.append((r["windows_path"].lower(), r))

    def map_local(p: str):
        best = None
        for base, pat, r in local:
            if pat is None:
                if p == base or p.startswith(base + "/"):
                    if best is None or len(base) > len(best[0]):
                        best = (base, r)
            else:
                if (
                    p.startswith(base + "/")
                    and "/" not in p[len(base) + 1 :]
                    and fnmatch.fnmatch(p[len(base) + 1 :], pat)
                ):
                    if best is None or len(base) + 1 > len(best[0]):
                        best = (base + "/", r)
        return best[1] if best else None

    def map_unc(raw: str):
        u = norm_unc(raw).lower()
        for p, r in unc:
            if u == p or u.startswith(p.rstrip("\\") + "\\"):
                return r
        if "…" in u or "..." in u:  # elided: match on the file name
            name = re.split(r"[\\/]", u)[-1]
            hits = [r for p, r in unc if p.endswith("\\" + name)]
            if len(hits) == 1:
                return hits[0]
        return None

    def to_wsl(p: str) -> str:
        m = re.match(r"^([A-Za-z]):[\\/]+(.*)$", p)
        if m:
            return f"/mnt/{m.group(1).lower()}/" + re.sub(r"[\\/]+", "/", m.group(2))
        return p

    def map_pattern(raw: str):
        """Brace patterns {a,b}, placeholders <...>, and elisions (... or the ellipsis character)."""
        p = to_wsl(raw.strip())
        if not p.startswith("/mnt/") and not p.startswith("/home/"):
            return None
        m = re.search(r"\{([^{}]*,[^{}]*)\}", p)
        if m:
            alts = [p[: m.start()] + alt + p[m.end() :] for alt in m.group(1).split(",")]
            hits = [map_pattern(a) if re.search(r"[{}<>*…]|\.\.\.", a) else map_local(a) for a in alts]
            hits = [h for h in hits if h is not None]
            return hits[0] if hits else None
        if "…" in p or "..." in p:
            drive = p.split("/")[2]
            comps = [c for c in re.split(r"/", p) if c and c not in ("…", "...", "mnt", drive) and "…" not in c]
            tail = re.split(r"…|\.\.\.", p)[-1].strip("/")
            best = None
            for base, pat, r in local:
                if pat is not None or not base.startswith(f"/mnt/{drive}/"):
                    continue
                hit = base.rsplit("/", 1)[-1] in comps
                if not hit and tail:
                    # an elided prefix: does the cited tail exist under this row?
                    hit = os.path.exists(f"{base}/{tail}")
                if hit and (best is None or len(base) > len(best[0])):
                    best = (base, r)
            if best is None:
                # the part before the elision is a folder holding exactly one row
                head = re.split(r"…|\.\.\.", p)[0].rstrip("/")
                under = [r for base, pat, r in local if pat is None and base.startswith(head + "/")]
                if head.count("/") >= 3 and len(under) == 1:
                    return under[0]
            return best[1] if best else None
        cut = re.split(r"[<{*]", p)[0].rstrip("/")
        if cut != p and cut.count("/") >= 3:
            return map_local(cut)
        return None

    with open(args.occurrences, encoding="utf-8") as fh:
        occ = list(csv.DictReader(fh, delimiter="\t"))

    tracked = set(
        subprocess.run(
            ["git", "-C", args.figrepo, "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True
        ).stdout.splitlines()
    )

    mapped = collections.Counter()
    per_row = collections.defaultdict(set)
    unmapped = collections.defaultdict(lambda: collections.defaultdict(set))
    out_map = []
    build_total = build_tracked = 0
    for o in occ:
        kind = o["source_kind"]
        raw, res = o["raw"], o["resolved_wsl"]
        where = f"{o['source_file']}:{o['line']}"
        if kind == "fig_BUILD_source":
            build_total += 1
            if raw in tracked:
                build_tracked += 1
                mapped[(kind, "figures_repo_frozen_data")] += 1
            else:
                unmapped[kind]["BUILD.json source not tracked in git"].add((raw, where))
            continue
        row = None
        if raw.startswith("\\\\") or raw.lower().startswith("//allen"):
            row = map_unc(raw)
        elif res:
            row = map_local(res)
            if row is None and raw.startswith("/"):
                row = map_local(raw.rstrip(".,:;"))  # a row for a path that no longer exists
        if row is None and not raw.startswith("\\\\"):
            row = map_pattern(raw)
        if row is None and kind == "fig_manifest_local_path":
            rel = raw.rstrip("/")
            if rel in tracked or any(t.startswith(rel + "/") for t in tracked):
                row = next(r for r in rows if r["dataset_id"] == "figures_repo_frozen_data")
        if row is not None:
            mapped[(kind, row["dataset_id"])] += 1
            per_row[row["dataset_id"]].add(kind)
            out_map.append((kind, where, raw, res, row["dataset_id"]))
            continue
        probe = res or raw
        cat = next((why for rx, why in KNOWN if rx.search(probe) or rx.search(raw)), None)
        for name, rx in CATEGORIES if cat is None else []:
            if rx.search(probe) or (res and rx.search(raw)):
                cat = name
                break
        if cat is None:
            if raw.startswith("\\\\") or raw.lower().startswith("//allen"):
                cat = "network path not in datasets.csv"
            elif not res:
                cat = "not found on disk"
            else:
                cat = "on disk but not in datasets.csv"
        unmapped[kind][cat].add((res or raw, where))
        out_map.append((kind, where, raw, res, "UNMAPPED: " + cat))

    with open(args.map_out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["source_kind", "where", "raw", "resolved_wsl", "dataset_id_or_reason"])
        w.writerows(out_map)

    # ---------------------------------------------------------------- report
    lines = ["# Coverage of datasets.csv", ""]
    lines.append(
        "Generated by `coverage.py` from `path_occurrences.tsv` (every path in the provenance records, manifests, "
        "receipts and guides, extracted by `extract_paths.py`) and `../datasets.csv`. "
        "An occurrence maps to the row with the longest matching path prefix."
    )
    lines.append("")
    by_kind = collections.Counter(o["source_kind"] for o in occ)
    lines.append("## Occurrences by source")
    lines.append("")
    lines.append("| Source kind | Occurrences | Mapped to a row | Not mapped |")
    lines.append("|---|---:|---:|---:|")
    for k in sorted(by_kind):
        m = sum(v for (kk, _), v in mapped.items() if kk == k)
        u = sum(len(s) for s in unmapped[k].values())
        lines.append(f"| `{k}` | {by_kind[k]} | {m} | {u} |")
    lines.append("")
    lines.append(
        f"`figures/BUILD.json` lists {build_total} sources; {build_tracked} are tracked in the figures repository at "
        f"its checked-out commit, so they map to `figures_repo_frozen_data`."
    )
    lines.append("")
    lines.append("## Unmapped paths in the provenance records and the guides' README/EVIDENCE")
    lines.append("")
    for kind in sorted(set(unmapped) & (RECORD_KINDS | GUIDE_KINDS)):
        lines.append(f"### `{kind}`")
        lines.append("")
        for cat in sorted(unmapped[kind]):
            items = sorted(unmapped[kind][cat])
            lines.append(f"- **{cat}** ({len(items)})")
            for p, where in items[:60]:
                lines.append(f"  - `{p}` ({where})")
            if len(items) > 60:
                lines.append(f"  - ... and {len(items) - 60} more (coverage_map.tsv)")
        lines.append("")
    lines.append("## Unmapped paths in other guide files (scripts, recorded outputs, parameter CSVs)")
    lines.append("")
    other = unmapped.get("guide_other", {})
    for cat in sorted(other):
        items = sorted(other[cat])
        distinct = sorted({p for p, _ in items})
        lines.append(f"- **{cat}**: {len(distinct)} distinct paths")
        for p in distinct[:40]:
            first = next(w for pp, w in items if pp == p)
            lines.append(f"  - `{p}` (first at {first})")
        if len(distinct) > 40:
            lines.append(f"  - ... and {len(distinct) - 40} more (coverage_map.tsv)")
    lines.append("")

    # rows nothing cites
    lines.append("## Rows and what cites them")
    lines.append("")
    lines.append("| dataset_id | cited by (source kinds) |")
    lines.append("|---|---|")
    for r in rows:
        kinds = sorted(per_row.get(r["dataset_id"], []))
        lines.append(
            f"| `{r['dataset_id']}` | {', '.join(kinds) if kinds else '(no extracted path maps here; see source_of_record)'} |"
        )
    lines.append("")

    # symlinks
    sp = Path(args.symlinks)
    if sp.exists():
        lines.append("## Symlink targets")
        lines.append("")
        lines.append(
            "Every symlink inside a row was resolved fully (`symlinks.tsv`, one line per row and target folder). "
            "Summary by the row that holds the target. A target in no copied row would dangle after the copy."
        )
        lines.append("")
        by_id = {r["dataset_id"]: r for r in rows}

        def copied(r):
            chain = [r]
            p = r["parent_dataset_id"]
            while p:
                chain.append(by_id[p])
                p = by_id[p]["parent_dataset_id"]
            return any(c["copy_needed"] == "yes" for c in chain)

        agg = collections.Counter()
        loose = []
        with sp.open(encoding="utf-8") as fh:
            for s_ in csv.DictReader(fh, delimiter="\t"):
                n = int(s_["n_links"])
                if s_["target_exists"] != "yes":
                    loose.append((s_["dataset_id"], n, s_["target_dir"], "target does not exist"))
                    continue
                tr = map_local(s_["target_dir"])
                if tr is None:
                    loose.append((s_["dataset_id"], n, s_["target_dir"], "target exists but is in no row"))
                    continue
                agg[(s_["dataset_id"], tr["dataset_id"], "yes" if copied(tr) else "NO")] += n
        lines.append("| row | target row | links | target copied? |")
        lines.append("|---|---|---:|---|")
        for (a, b, c), n in sorted(agg.items()):
            lines.append(f"| `{a}` | `{b}` | {n} | {c} |")
        lines.append("")
        lines.append("Links whose target is missing or in no row:")
        lines.append("")
        lines.append("| row | links | target folder | why |")
        lines.append("|---|---:|---|---|")
        for a, n, t, why in sorted(loose):
            lines.append(f"| `{a}` | {n} | `{t}` | {why} |")
        lines.append("")

    # totals
    lines.append("## Bytes to copy (rows with copy_root = yes)")
    lines.append("")
    lines.append(
        "`plain copy` is the sum of `size_bytes` (what a copy that does not keep hard links writes). "
        "`hard links once` counts every inode once across all copy roots of a drive, from the inode listings "
        "(`totals.tsv`, written by `build_datasets.py`); roots without an inode listing count at `size_bytes`."
    )
    lines.append("")
    lines.append("| Host | Copy roots | Plain copy (bytes) | TB | Hard links once (bytes) | TB | Roots without inode listing |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    tp = Path(args.out).parent / "totals.tsv"
    allp = allu = 0
    if tp.exists():
        with tp.open(encoding="utf-8") as fh:
            for t in csv.DictReader(fh, delimiter="\t"):
                pl, un = int(t["bytes_plain_copy"]), int(t["bytes_hardlinks_once"])
                allp += pl
                allu += un
                lines.append(
                    f"| {t['host']} | {t['copy_roots']} | {pl:,} | {pl / 1e12:.3f} | {un:,} | {un / 1e12:.3f} | "
                    f"{t['roots_without_inode_data']} |"
                )
    lines.append(f"| **all** | | {allp:,} | {allp / 1e12:.3f} | {allu:,} | {allu / 1e12:.3f} | |")
    lines.append("")
    lines.append("## Rows left to the authors (copy_needed = decide)")
    lines.append("")
    lines.append(
        "`extra` is what copying the whole row would add on top of the copy roots inside it (plain bytes)."
    )
    lines.append("")
    lines.append("| dataset_id | host | size_bytes | extra if copied | reason |")
    lines.append("|---|---|---:|---:|---|")
    by_id = {r["dataset_id"]: r for r in rows}
    for r in rows:
        if r["copy_needed"] != "decide":
            continue
        inner = 0
        for o in rows:
            if o["copy_root"] == "yes" and o["size_bytes"]:
                p = o["parent_dataset_id"]
                while p:
                    if p == r["dataset_id"]:
                        inner += int(o["size_bytes"])
                        break
                    p = by_id[p]["parent_dataset_id"]
        size = int(r["size_bytes"]) if r["size_bytes"] else None
        extra = f"{size - inner:,}" if size is not None else "n/a"
        lines.append(
            f"| `{r['dataset_id']}` | {r['host']} | {f'{size:,}' if size is not None else 'n/a'} | {extra} | "
            f"{r['copy_reason']} |"
        )
    lines.append("")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
