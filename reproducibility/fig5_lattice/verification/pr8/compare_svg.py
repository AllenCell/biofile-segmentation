"""Compare two matplotlib SVGs, ignoring only the build timestamp and generated element ids.

    python compare_svg.py <rebuilt.svg> <published.svg>

matplotlib writes `<dc:date>` with the wall-clock time and names clip paths, glyphs and markers
with random ids unless `svg.hashsalt` is set, so two builds of identical content differ in those
tokens only. This script drops `<dc:date>` and renames every `id="..."` (and its `#...`
references) to its order of first appearance, then compares the rest byte for byte.
Exit 0 if identical after normalization, 1 otherwise.
"""

import re
import sys
from pathlib import Path


def normalize(text):
    text = re.sub(r"<dc:date>[^<]*</dc:date>", "<dc:date/>", text)
    ids = []
    for m in re.finditer(r'\bid="([^"]+)"', text):
        if m.group(1) not in ids:
            ids.append(m.group(1))
    names = {old: f"ID{i}" for i, old in enumerate(ids)}
    pattern = re.compile(r'(\bid="|#)(' + "|".join(map(re.escape, sorted(ids, key=len, reverse=True))) + r")\b")
    return pattern.sub(lambda m: m.group(1) + names[m.group(2)], text), len(ids)


def main():
    a, b = (Path(p).read_text(encoding="utf-8") for p in sys.argv[1:3])
    na, ka = normalize(a)
    nb, kb = normalize(b)
    raw = sum(x != y for x, y in zip(a.splitlines(), b.splitlines(), strict=False))
    same = na == nb
    print(f"raw differing lines: {raw}; ids renamed: {ka} / {kb}; identical after normalization: {same}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
