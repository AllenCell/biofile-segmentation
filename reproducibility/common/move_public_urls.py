"""Point raw sources at their new public URLs in public_data_manifest.csv, keeping the old URLs resolvable.

usage: python3 -I reproducibility/common/move_public_urls.py <moves.tsv> [--recipes] [--dry-run]

<moves.tsv> has two tab-separated columns, `source_id` and `new_url` (one header row is allowed); write it with
moves_from_listing.py, which takes each new URL from the bucket listing rather than from metadata. For each source the
current `public_url` is appended to `previous_urls` (a column added at the end if the manifest has none) and
`new_url` becomes `public_url`. A header row may name further public_data_manifest.csv columns after those two
(`public_status`, `s3_etag`, `s3_last_modified`, `s3_version_id`, `public_url_check`, ...): a non-empty cell in one
sets that cell of the source's row, so the object's metadata describes its new copy. raw_data_manifest.csv's copy
of `public_url` and of any such column it also has (check_manifests.py requires them to agree) follows for every row
of a moved source. Nothing else changes: rows keep their order and every other cell is left as it is. A new_url
ending in `/` names a folder (an OME-Zarr store, a folder of TIFFs): every object under that prefix. A file list or route that still names a source's earlier URL then resolves to the new one through
raw_urls.py.

After a move, publish the manifest as a dated copy in the archive's 00_index (with its SHA256SUMS line) and update
check_manifests.py's PUBLIC_SHA256, as for any other manifest change; check_manifests.py fails until then. The new
URLs are not fetched here: run `fetch_raw.py check` afterwards to confirm each answers with its recorded size.

--recipes also rewrites the BFS training recipes (bfs2/recipe_library/<recipe>/), which the BFS app reads directly
rather than through beaker_run.py: in the file lists (file_list*.csv) every `path`, `br_path` and `bead_path` cell, in
the example settings (example_params*.csv) the Value of a `path`, `br_path` or `bead_path` row, and in recipe.json
every `dataset.uris` entry. Each that names a moved source (in any spelling raw_urls knows) gets its new URL, in its
own form (s3://bucket/key when it was s3:// and the new URL is on S3, else the URL as the manifest gives it), so
`dataset.uris` still names a cell of the recipe's full file list.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_urls  # noqa: E402

MANIFEST = Path(__file__).resolve().parents[1] / "public_data_manifest.csv"
RAW = Path(__file__).resolve().parents[1] / "raw_data_manifest.csv"
LIBRARY = Path(__file__).resolve().parents[2] / "bfs2" / "recipe_library"


def main() -> int:
    args = [a for a in sys.argv[1:] if a not in ("--dry-run", "--recipes")]
    if len(args) != 1:
        raise SystemExit(__doc__)
    moves: dict[str, str] = {}
    cells: dict[str, dict[str, str]] = {}  # source_id -> {further column: value}
    header: list[str] = []
    with open(args[0], encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            if row[0] == "source_id":
                if header:  # only the last header's columns are checked below; an earlier one would escape the check
                    raise SystemExit(f"{args[0]}: a second header row; a moves file has one header row")
                header = [c.strip() for c in row]
                continue
            sid, new = row[0].strip(), row[1].strip()
            if not new.startswith(("https://", "s3://")):
                raise SystemExit(f"{sid}: {new!r} is not an https:// or s3:// URL")
            moves[sid] = new
            cells[sid] = {c: v.strip() for c, v in zip(header[2:], row[2:], strict=False) if v.strip()}
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "previous_urls" not in fields:
        fields.append("previous_urls")
    bad = [c for c in header[2:] if c not in fields or c in ("source_id", "public_url", "previous_urls")]
    if bad:
        raise SystemExit(f"{args[0]}: {bad} are not columns this file may set in {MANIFEST.name}")
    known = {r["source_id"] for r in rows}
    unknown = sorted(set(moves) - known)
    if unknown:
        raise SystemExit(f"not in {MANIFEST.name}: {unknown}")
    changed = updated = 0
    for r in rows:
        new = moves.get(r["source_id"])
        if not new:
            continue
        for column, value in cells[r["source_id"]].items():
            if r[column] != value:
                r[column] = value
                updated += 1
        if new == r["public_url"]:
            continue
        old = [u for u in (r.get("previous_urls") or "").split(";") if u]
        if r["public_url"].startswith(("https://", "http://", "s3://")) and r["public_url"] not in old:
            old.append(r["public_url"])
        r["previous_urls"] = ";".join(old)
        r["public_url"] = new
        changed += 1
    print(f"{changed} of {len(moves)} sources moved; {updated} further cells set")
    current = {r["source_id"]: r for r in rows}
    with RAW.open(encoding="utf-8", newline="") as f:
        raw_reader = csv.DictReader(f)
        raw_fields = list(raw_reader.fieldnames or [])
        raw_rows = list(raw_reader)
    shared = ["public_url", *(c for c in header[2:] if c in raw_fields)]
    followed = 0
    for r in raw_rows:
        if r["source_id"] not in moves:
            continue
        source = current[r["source_id"]]
        if any(r[c] != source[c] for c in shared):
            r.update({c: source[c] for c in shared})
            followed += 1
    print(f"{RAW.name}: {followed} rows follow")
    dry = "--dry-run" in sys.argv
    with tempfile.TemporaryDirectory() as scratch:
        # the moved manifest goes to scratch first: every recipe edit is planned against it, and a refused recipe
        # stops the run before either manifest or any recipe file is written
        moved = Path(scratch) / MANIFEST.name
        with moved.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: r.get(k, "") for k in fields} for r in rows)
        raw_urls._rows.cache_clear()
        try:
            edits = plan_recipes(moved) if "--recipes" in sys.argv else None
        finally:
            raw_urls._rows.cache_clear()
        if not dry:
            MANIFEST.write_bytes(moved.read_bytes())
            with RAW.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=raw_fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(raw_rows)
        if edits is not None:
            write_recipes(edits, dry)
    return 0


def _cell_form(old: str, new: str) -> str:
    m = raw_urls._S3_HTTPS.match(new)
    return f"s3://{m.group(1)}/{urllib.parse.unquote(m.group(2))}" if old.startswith("s3://") and m else new


def _moved(value: str, manifest: Path) -> str:
    """`value` pointed at its source's current URL in its own form, or `value` itself."""
    if not value.strip():
        return value
    new = raw_urls.current(value.strip(), manifest)
    cell = _cell_form(value, new) if new != value.strip() else value
    return cell if raw_urls.current(cell, manifest) == new else value


_PATH_NAMES = ("path", "br_path", "bead_path")


def rewrite_recipes(manifest: Path, dry: bool) -> None:
    """Point the recipes' file lists, example settings and dataset.uris at their sources' current URLs (see the
    module docstring)."""
    write_recipes(plan_recipes(manifest), dry)


def write_recipes(edits: list[tuple[Path, str, int, str]], dry: bool) -> None:
    for path, text, n, what in edits:
        print(f"{path.relative_to(LIBRARY)}: {n} {what}")
        if not dry:
            path.write_text(text, encoding="utf-8", newline="")
    print(f"recipes: {sum(e[2] for e in edits)} cells {'would change' if dry else 'changed'}")


def plan_recipes(manifest: Path) -> list[tuple[Path, str, int, str]]:
    """(file, its new text, how many entries change, which) for each recipe file the moves change. Every file is
    checked before any is written, so a refused recipe.json leaves the whole library as it was."""
    edits: list[tuple[Path, str, int, str]] = []
    csvs = sorted(LIBRARY.glob("*/file_list*.csv")) + sorted(LIBRARY.glob("*/example_params*.csv"))
    for path in csvs:
        with path.open(encoding="utf-8-sig", newline="") as f:  # newline="" keeps a quoted cell's line breaks
            rows = list(csv.reader(f))
        if not rows:
            continue
        if path.name.startswith("example_params"):  # Parameter,Value,...: the Value of a path-named row
            value = rows[0].index("Value")
            cells = [(row, value) for row in rows[1:] if row and row[0] in _PATH_NAMES and value < len(row)]
        else:
            cols = [i for i, name in enumerate(rows[0]) if name in _PATH_NAMES]
            cells = [(row, i) for row in rows[1:] for i in cols if i < len(row)]
        n = 0
        for row, i in cells:
            if (cell := _moved(row[i], manifest)) != row[i]:
                row[i] = cell
                n += 1
        if n:
            out = io.StringIO()
            csv.writer(out, lineterminator="\n").writerows(rows)
            edits.append((path, out.getvalue(), n, "cells"))
    for path in sorted(LIBRARY.glob("*/recipe.json")):
        text = path.read_text(encoding="utf-8")
        expected = json.loads(text)
        uris = (expected.get("dataset") or {}).get("uris") or []
        # only dataset.uris is rewritten; a moved URL anywhere else (any spelling, as parsed) refuses the run
        elsewhere = [s for s in _strings(expected, skip=uris) if _moved(s, manifest) != s]
        if elsewhere:
            raise SystemExit(
                f"{path}: names a moved URL outside dataset.uris ({elsewhere[0]}); update the file by hand"
            )
        new = [_moved(u, manifest) for u in uris]
        n = sum(a != b for a, b in zip(uris, new, strict=True))
        if not n:
            continue
        for a, b in zip(uris, new, strict=True):  # in the text, so the rest of the file keeps its bytes
            text = text.replace(json.dumps(a), json.dumps(b))
        expected["dataset"]["uris"] = new
        if json.loads(text) != expected:  # the replace must have touched dataset.uris and nothing else
            raise SystemExit(
                f"{path}: a dataset.uris entry is not spelled as json.dumps writes it; update the file by hand"
            )
        edits.append((path, text, n, "dataset.uris"))
    return edits


def _strings(value: object, skip: object) -> list[str]:
    """Every string in a parsed JSON value, object keys included, leaving out the object `skip` (by identity)."""
    if value is skip:
        return []
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [k, *_strings(v, skip)]]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v, skip)]
    return [value] if isinstance(value, str) else []


if __name__ == "__main__":
    sys.exit(main())
