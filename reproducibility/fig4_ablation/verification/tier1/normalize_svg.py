"""Compare two matplotlib SVGs after removing the two known non-deterministic parts.

matplotlib writes (1) a <dc:date> build timestamp and (2) clip-path / element ids
derived from a random per-process salt (rcParams['svg.hashsalt'] unset). This script
drops the date and renumbers every id in order of first appearance, then reports whether
the remaining bytes are identical.

usage: python -I normalize_svg.py A.svg B.svg
"""

import hashlib
import re
import sys

DATE = re.compile(rb"<dc:date>[^<]*</dc:date>")
ID = re.compile(rb'\bid="([^"]+)"')


def normalize(data: bytes) -> bytes:
    data = DATE.sub(b"<dc:date/>", data)
    mapping = {}
    for m in ID.finditer(data):
        mapping.setdefault(m.group(1), b"id%06d" % len(mapping))
    if not mapping:
        return data
    pattern = re.compile(b"|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))
    return pattern.sub(lambda m: mapping[m.group(0)], data)


def main(a: str, b: str) -> int:
    na, nb = (normalize(open(p, "rb").read()) for p in (a, b))
    ha, hb = (hashlib.sha256(x).hexdigest() for x in (na, nb))
    same = na == nb
    print(f"normalized sha256 A={ha} B={hb} {'IDENTICAL' if same else 'DIFFER'}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
