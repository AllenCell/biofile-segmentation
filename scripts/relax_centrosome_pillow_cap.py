"""Rewrite a centrosome wheel's ``pillow<12`` bound out of its METADATA.

centrosome 1.3.3 declares ``pillow>=7.1.0,<12``. Pillow 11.x carries ~25 open
advisories fixed in 12.1.1 / 12.2.0 / 12.3.0, so the cap keeps every install on
vulnerable Pillow (#658, #659).

The cap has no basis in centrosome's own code. centrosome imports PIL in exactly
one place -- ``centrosome/bg_compensate.py::bg_compensate``, behind a
function-local ``from PIL import Image`` -- and the surface it uses
(``Image.open``, ``.mode``, ``.size``, ``.tag``) did not change in Pillow 12.
BFS2 never calls that function. The 16-bit branch of it is in fact already
broken on every Pillow the cap permits: it calls ``Image.tostring()``, removed
from Pillow years ago.

``[tool.uv] override-dependencies`` (#658) neutralises the cap for every
uv-resolved path, but conda's pip section has no override mechanism, so conda
environments still resolve Pillow 11.x. Rewriting the declared bound in the
wheel is the only lever that reaches pip.

This is a METADATA-only edit. Compiled extensions are copied through
byte-for-byte; nothing is recompiled, so the result cannot differ from upstream
in behaviour. Only the edited METADATA's RECORD hash and size change.

Usage:
    python scripts/relax_centrosome_pillow_cap.py IN.whl OUT.whl
    python scripts/relax_centrosome_pillow_cap.py --check WHEEL.whl
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

#: The bound to remove. Matched loosely on whitespace/order so a future
#: centrosome that reformats its metadata is reported rather than silently
#: passed through unchanged.
_PILLOW_LINE = re.compile(r"^Requires-Dist:\s*pillow(?P<spec>[^;\n]*)$", re.IGNORECASE | re.MULTILINE)
# `<=` as well as `<`: _drop_upper_bounds strips both (it tests startswith("<")),
# so a checker that only saw `<` would call a `pillow<=12` wheel clean while the
# rewriter was still changing it.
_UPPER_BOUND = re.compile(r",?\s*<=?\s*\d+(?:\.\d+)*")


def _record_hash(data: bytes) -> str:
    """RECORD-format hash: urlsafe base64 of the sha256 digest, no padding."""
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def _drop_upper_bounds(spec: str) -> str:
    """Remove ``<``/``<=`` clauses from a PEP 440 specifier, keeping the rest intact.

    Split on commas rather than deleting the clause in place: a regex substitution
    turns ``<12,>=7.1.0`` into ``,>=7.1.0``, and the stray leading comma is not
    something to hand to a resolver.
    """
    kept = [c.strip() for c in spec.split(",") if c.strip() and not c.strip().startswith("<")]
    return ",".join(kept)


def relax_metadata(metadata: str) -> tuple[str, str, str]:
    """Return ``(new_metadata, old_line, new_line)``; raises if there is nothing to do."""
    match = _PILLOW_LINE.search(metadata)
    if match is None:
        raise ValueError("no 'Requires-Dist: pillow' line found -- is this a centrosome wheel?")
    old_line = match.group(0)
    relaxed_spec = _drop_upper_bounds(match.group("spec"))
    new_line = f"Requires-Dist: pillow{relaxed_spec}" if relaxed_spec else "Requires-Dist: pillow"
    if new_line == old_line:
        raise ValueError(f"no upper bound to relax: {old_line!r}")
    return metadata.replace(old_line, new_line, 1), old_line, new_line


def repack(src: Path, dst: Path) -> tuple[str, str]:
    """Copy ``src`` to ``dst`` with the pillow upper bound removed from METADATA."""
    with zipfile.ZipFile(src) as zin:
        names = zin.namelist()
        meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        record_name = next(n for n in names if n.endswith(".dist-info/RECORD"))

        new_meta_text, old_line, new_line = relax_metadata(zin.read(meta_name).decode("utf-8"))
        new_meta = new_meta_text.encode("utf-8")

        # RECORD carries every file's hash and size; the edited METADATA changes both.
        rows = list(csv.reader(io.StringIO(zin.read(record_name).decode("utf-8"))))
        new_rows = [
            [meta_name, _record_hash(new_meta), str(len(new_meta))] if row and row[0] == meta_name else row
            for row in rows
        ]
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(new_rows)
        new_record = buf.getvalue().encode("utf-8")

        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == meta_name:
                    zout.writestr(item, new_meta)
                elif item.filename == record_name:
                    zout.writestr(item, new_record)
                else:
                    # read(item), not read(item.filename): a zip may legally hold two
                    # members with the same name, and reading by name returns the LAST
                    # of them for every one -- which would silently swap a duplicate's
                    # payload and break the byte-for-byte guarantee this rests on.
                    zout.writestr(item, zin.read(item))
    return old_line, new_line


def pillow_requirement(wheel: Path) -> str | None:
    """The wheel's declared pillow requirement, or None if it declares none."""
    with zipfile.ZipFile(wheel) as z:
        meta_name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        match = _PILLOW_LINE.search(z.read(meta_name).decode("utf-8"))
    return match.group(0) if match else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wheel", type=Path, help="input wheel")
    parser.add_argument("out", type=Path, nargs="?", help="output wheel (omit with --check)")
    parser.add_argument("--check", action="store_true", help="report the bound and exit non-zero if capped")
    args = parser.parse_args(argv)

    if args.check:
        requirement = pillow_requirement(args.wheel)
        print(f"{args.wheel.name}: {requirement or '(no pillow requirement)'}")
        if requirement and _UPPER_BOUND.search(requirement):
            print("  CAPPED -- pillow upper bound present", file=sys.stderr)
            return 1
        return 0

    if args.out is None:
        parser.error("OUT is required unless --check is given")
    old_line, new_line = repack(args.wheel, args.out)
    print(f"{args.wheel.name}\n  {old_line}\n  -> {new_line}\n  wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
