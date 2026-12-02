"""Compare two matplotlib SVGs after removing the two per-run fields.

matplotlib writes a build timestamp (<dc:date>) and random element ids
(clip paths `p<10 hex>`, markers `m<10 hex>`, images `i<10 hex>`, ...) unless
`svg.hashsalt` is fixed. This script drops the timestamp, renames every id to
its order of first appearance, and reports whether the rest of the file is
byte-identical.

usage: python svg_canon.py A.svg B.svg   (exit 0 if equal after normalising)
"""

import hashlib
import re
import sys

ID = re.compile(r'id="([A-Za-z_][\w.-]*)"')


def canon(path):
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"<dc:date>[^<]*</dc:date>", "<dc:date/>", text)
    ids = {}
    for name in ID.findall(text):
        ids.setdefault(name, f"ID{len(ids):06d}")
    if not ids:
        return text, 0
    pattern = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, sorted(ids, key=len, reverse=True))) + r")(?![\w-])")
    return pattern.sub(lambda m: ids[m.group(1)], text), len(ids)


a, na = canon(sys.argv[1])
b, nb = canon(sys.argv[2])
ha, hb = (hashlib.sha256(x.encode()).hexdigest() for x in (a, b))
same = a == b
print(f"ids {na}/{nb} canonical sha256 {ha[:16]} {hb[:16]} {'IDENTICAL' if same else 'DIFFER'}")
if not same:
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())):
        if x != y:
            print("first differing line", i + 1)
            print(" A:", x[:200])
            print(" B:", y[:200])
            break
sys.exit(0 if same else 1)
