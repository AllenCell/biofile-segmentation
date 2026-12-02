"""Point raw sources at their new public URLs in public_data_manifest.csv, keeping the old URLs resolvable.

usage: python3 -I reproducibility/common/move_public_urls.py <moves.tsv> [--recipes] [--dry-run]

<moves.tsv> has two tab-separated columns, `source_id` and `new_url` (a header row is allowed). For each source the
current `public_url` is appended to `previous_urls` (a column added at the end if the manifest has none) and
`new_url` becomes `public_url`. Nothing else changes: rows keep their order and every other cell is left as it
is. A file list or route that still names a source's earlier URL then resolves to the new one through raw_urls.py.

After a move, publish the manifest as a dated copy in the archive's 00_index (with its SHA256SUMS line) and update
check_manifests.py's PUBLIC_SHA256, as for any other manifest change; check_manifests.py fails until then. The new
URLs are not fetched here: run `fetch_raw.py check` afterwards to confirm each answers with its recorded size.

--recipes also rewrites the BFS training recipes' file lists (bfs2/recipe_library/<recipe>/file_list*.csv), which
the BFS app reads directly rather than through beaker_run.py: every `path`, `br_path` and `bead_path` cell that names
a moved source (in any spelling raw_urls knows) gets its new URL, in the cell's own form (s3://bucket/key when the
cell was s3:// and the new URL is on S3, else the URL as the manifest gives it).
"""

from __future__ import annotations

import csv
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_urls  # noqa: E402

MANIFEST = Path(__file__).resolve().parents[1] / "public_data_manifest.csv"


def main() -> int:
    args = [a for a in sys.argv[1:] if a not in ("--dry-run", "--recipes")]
    if len(args) != 1:
        raise SystemExit(__doc__)
    moves = {}
    with open(args[0], encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row or row[0] == "source_id":
                continue
            sid, new = row[0].strip(), row[1].strip()
            if not new.startswith(("https://", "s3://")):
                raise SystemExit(f"{sid}: {new!r} is not an https:// or s3:// URL")
            moves[sid] = new
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "previous_urls" not in fields:
        fields.append("previous_urls")
    known = {r["source_id"] for r in rows}
    unknown = sorted(set(moves) - known)
    if unknown:
        raise SystemExit(f"not in {MANIFEST.name}: {unknown}")
    changed = 0
    for r in rows:
        new = moves.get(r["source_id"])
        if not new or new == r["public_url"]:
            continue
        old = [u for u in (r.get("previous_urls") or "").split(";") if u]
        if r["public_url"].startswith(("https://", "http://", "s3://")) and r["public_url"] not in old:
            old.append(r["public_url"])
        r["previous_urls"] = ";".join(old)
        r["public_url"] = new
        changed += 1
    print(f"{changed} of {len(moves)} sources moved")
    if "--dry-run" not in sys.argv:
        with MANIFEST.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: r.get(k, "") for k in fields} for r in rows)
        raw_urls._rows.cache_clear()
    if "--recipes" in sys.argv:
        rewrite_recipes(MANIFEST, dry="--dry-run" in sys.argv)
    return 0


def _cell_form(old: str, new: str) -> str:
    m = raw_urls._S3_HTTPS.match(new)
    return f"s3://{m.group(1)}/{urllib.parse.unquote(m.group(2))}" if old.startswith("s3://") and m else new


def rewrite_recipes(manifest: Path, dry: bool) -> None:
    """Point the recipe file lists' cells at their sources' current URLs (see the module docstring)."""
    library = Path(__file__).resolve().parents[2] / "bfs2" / "recipe_library"
    total = 0
    for path in sorted(library.glob("*/file_list*.csv")):
        text = path.read_text(encoding="utf-8-sig")
        rows = list(csv.reader(text.splitlines()))
        cols = [i for i, name in enumerate(rows[0]) if name in ("path", "br_path", "bead_path")] if rows else []
        n = 0
        for row in rows[1:]:
            for i in cols:
                if i < len(row) and row[i].strip():
                    new = raw_urls.current(row[i].strip(), manifest)
                    cell = _cell_form(row[i], new) if new != row[i].strip() else row[i]
                    if raw_urls.current(cell, manifest) == new and cell != row[i]:
                        row[i] = cell
                        n += 1
        if n:
            total += n
            print(f"{path.relative_to(library)}: {n} cells")
            if not dry:
                with open(path, "w", encoding="utf-8", newline="") as f:
                    csv.writer(f, lineterminator="\n").writerows(rows)
    print(f"recipe file lists: {total} cells {'would change' if dry else 'changed'}")


if __name__ == "__main__":
    sys.exit(main())
