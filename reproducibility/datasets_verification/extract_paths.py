"""Collect every data path named by the paper's provenance records and reproduction guides.

Usage (from any directory; read-only):

    python3 extract_paths.py <reproducibility_dir> <figures_repo_dir> <out.tsv>

Writes one row per occurrence: source_kind, source_file, line, raw, resolved_wsl, exists.
`resolved_wsl` is the longest prefix of the raw text that exists on disk (Windows drive
letters are mapped to /mnt/<letter>); it is empty when nothing beyond the drive root exists.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

WIN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]):\\\\?([^`\"'\n|<>*?\]\[]*)")
UNC_RE = re.compile(r"(\\\\(?:\\\\)?allen\\\\?[^`\"'\n|<>*?]*|//allen/[^`\"'\s|<>*?]*)", re.IGNORECASE)
POSIX_RE = re.compile(r"(/mnt/[a-z](?:/[^`\"'\s|<>*?(),;\]\[]*)?|/home/derekt/[^`\"'\s|<>*?(),;\]\[]*)")


def _exists(p: str) -> bool:
    try:
        return os.path.lexists(p)
    except OSError:
        return False


def resolve(raw_posix: str) -> str:
    """Longest existing prefix of a POSIX path, trimming trailing prose in the last part."""
    parts = [p for p in raw_posix.split("/") if p != ""]
    if not parts:
        return ""
    cur = ""
    best = ""
    for comp in parts:
        cand = f"{cur}/{comp}"
        if _exists(cand):
            cur = cand
            best = cand
            continue
        # trim trailing prose / punctuation from this component
        trimmed = comp
        found = ""
        while True:
            m = re.match(r"^(.*?)[\s.,:;)]+[^\s.,:;)]*$", trimmed)
            if not m or m.group(1) == trimmed or m.group(1) == "":
                break
            trimmed = m.group(1)
            if _exists(f"{cur}/{trimmed}"):
                found = f"{cur}/{trimmed}"
                break
        if found:
            best = found
        break
    if best in ("/mnt", "/home", "/home/derekt") or re.fullmatch(r"/mnt/[a-z]", best or ""):
        return ""
    return best


def win_to_posix(drive: str, rest: str) -> str:
    rest = rest.replace("\\\\", "\\").replace("\\", "/")
    return f"/mnt/{drive.lower()}/{rest}"


# Top-level folder names that contain spaces; protected so the POSIX regex does not stop inside them.
SPACED = sorted(
    {n for root in ("/mnt/c", "/mnt/d", "/mnt/f") if os.path.isdir(root) for n in os.listdir(root) if " " in n},
    key=len,
    reverse=True,
)


def scan_text(text: str, source_kind: str, source_file: str, rows: list) -> None:
    for name in SPACED:
        text = text.replace("/" + name, "/" + name.replace(" ", "\x00"))
    # keep brace alternatives such as {2,3} inside one path
    text = re.sub(r"\{[^{}\s]*\}", lambda m: m.group(0).replace(",", "\x01"), text)
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in WIN_RE.finditer(line):
            drive, rest = m.group(1), m.group(2).replace("\x00", " ").replace("\x01", ",").rstrip()
            if drive.lower() not in "cdef":
                continue
            raw = f"{drive}:\\{rest}"
            res = resolve(win_to_posix(drive, rest))
            rows.append((source_kind, source_file, lineno, raw, res, int(bool(res))))
        for m in UNC_RE.finditer(line):
            rows.append((source_kind, source_file, lineno, m.group(1).rstrip(), "", 0))
        for m in POSIX_RE.finditer(line):
            raw = m.group(1).rstrip(".:").replace("\x00", " ").replace("\x01", ",")
            res = resolve(raw)
            rows.append((source_kind, source_file, lineno, raw, res, int(bool(res))))


def walk_json(obj, out: list) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            walk_json(v, out)
    elif isinstance(obj, list):
        for v in obj:
            walk_json(v, out)
    elif isinstance(obj, str):
        out.append(obj)


def main() -> None:
    repro = Path(sys.argv[1])
    figrepo = Path(sys.argv[2])
    out = Path(sys.argv[3])
    rows: list = []

    # 1. guides: every README/EVIDENCE/markdown/text record under reproducibility/
    #    (regen_main/ is excluded: another workflow was writing it on 2026-10-27, and no guide relies on it)
    for p in sorted(repro.rglob("*")):
        rel = p.relative_to(repro).as_posix()
        if not p.is_file():
            continue
        if rel.startswith("regen_main/") or rel.startswith("datasets_verification/"):
            continue
        if rel in ("datasets.csv", "DATASETS.md"):
            continue
        if "__pycache__" in rel:
            continue
        if p.suffix.lower() == ".md":
            kind = "guide_md"
        elif p.suffix.lower() in (".sh", ".py", ".txt", ".csv", ".json", ".yaml", ".yml", ".out", ".tsv", ".sha256"):
            if p.stat().st_size > 2_000_000:
                continue
            kind = "guide_other"
        else:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scan_text(text, kind, f"reproducibility/{rel}", rows)

    # 2. figures repo provenance records
    scan_text(
        (figrepo / "figures/PROVENANCE.md").read_text(encoding="utf-8"),
        "fig_PROVENANCE.md",
        "figures/PROVENANCE.md",
        rows,
    )
    for j in sorted((figrepo / "figures/provenance").glob("*.json")):
        data = json.loads(j.read_text(encoding="utf-8"))
        versions = data.get("versions", [])
        last = len(versions) - 1
        for i, ver in enumerate(versions):
            kind = "fig_provenance_current" if i == last else "fig_provenance_superseded"
            for pd in ver.get("primary_data", []) or []:
                strings: list = []
                walk_json(pd, strings)
                scan_text("\n".join(strings), kind, f"figures/provenance/{j.name}#v{ver.get('version')}", rows)
    build = json.loads((figrepo / "figures/BUILD.json").read_text(encoding="utf-8"))
    for key in build["sources"]:
        rows.append(
            (
                "fig_BUILD_source",
                "figures/BUILD.json",
                0,
                key,
                str(figrepo / key) if (figrepo / key).exists() else "",
                int((figrepo / key).exists()),
            )
        )
    import yaml  # PyYAML; manifests are parsed, not grepped

    for y in sorted((figrepo / "src/bfs_figures/manifests").glob("*.yaml")):
        doc = yaml.safe_load(y.read_text(encoding="utf-8")) or {}
        src = f"src/bfs_figures/manifests/{y.name}"
        sp = doc.get("source_path")
        if sp:
            before = len(rows)
            scan_text(str(sp), "fig_manifest_source_path", src, rows)
            if len(rows) == before:
                rows.append(("fig_manifest_source_path", src, 0, str(sp), "", 0))
        locs = []
        if doc.get("local_path"):
            locs.append(doc["local_path"])
        locs += list(doc.get("local_paths") or [])
        for val in locs:
            val = str(val)
            ok = (figrepo / val).exists()
            rows.append(("fig_manifest_local_path", src, 0, val, str(figrepo / val) if ok else "", int(ok)))
    # files the prose source_path values delegate to ("exact source paths ... in <file>")
    for rel in (
        "data/figure2_followup/audit.json",
        "data/figure2_followup/reference_and_calibration_evidence.json",
        "data/figure3_colonies/metadata.json",
        "data/review_views/metadata.json",
    ):
        f = figrepo / rel
        if f.exists():
            scan_text(f.read_text(encoding="utf-8"), "fig_manifest_delegated", rel, rows)
    for r in sorted((figrepo / "data").rglob("receipt*.json")):
        scan_text(r.read_text(encoding="utf-8"), "fig_receipt", r.relative_to(figrepo).as_posix(), rows)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["source_kind", "source_file", "line", "raw", "resolved_wsl", "exists"])
        w.writerows(rows)
    print(f"{len(rows)} occurrences -> {out}")


if __name__ == "__main__":
    main()
