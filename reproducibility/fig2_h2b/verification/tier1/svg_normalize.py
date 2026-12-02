"""Compare matplotlib SVGs after removing the two things that change on every save.

matplotlib writes the build time into <dc:date> and draws clip-path, marker and
image ids from a random salt unless rcParams["svg.hashsalt"] is set. Both are
replaced here: the date is dropped and every id is renamed to its order of first
definition. Everything else (paths, coordinates, colours, text, embedded images)
must then be byte-identical.

usage: python svg_normalize.py <rebuilt.svg> <published.svg> [...pairs]
"""

import hashlib
import re
import sys

DATE = re.compile(rb"<dc:date>[^<]*</dc:date>")
ID = re.compile(rb'\bid="([^"]+)"')


def normalize(data: bytes) -> bytes:
    data = DATE.sub(b"<dc:date/>", data)
    ids = []
    for m in ID.finditer(data):
        if m.group(1) not in ids:
            ids.append(m.group(1))
    mapping = {old: b"id%06d" % i for i, old in enumerate(ids)}
    if not mapping:
        return data
    pattern = re.compile(rb'(?<=[#"])(' + b"|".join(re.escape(k) for k in mapping) + rb')(?=["\)])')
    return pattern.sub(lambda m: mapping[m.group(1)], data)


def main(paths):
    ok = True
    for a, b in zip(paths[0::2], paths[1::2], strict=True):
        ra, rb_ = open(a, "rb").read(), open(b, "rb").read()
        na, nb = normalize(ra), normalize(rb_)
        same_raw = ra == rb_
        same = na == nb
        ok &= same
        print(
            f"{a.rsplit('/', 1)[-1]}: raw {'IDENTICAL' if same_raw else 'DIFFERENT'}, "
            f"normalized {'IDENTICAL' if same else 'DIFFERENT'} "
            f"(normalized sha256 {hashlib.sha256(na).hexdigest()[:16]} vs "
            f"{hashlib.sha256(nb).hexdigest()[:16]}; {len(set(ID.findall(ra)))} ids)"
        )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
