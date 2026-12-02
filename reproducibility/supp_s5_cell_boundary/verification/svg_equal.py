"""Compare matplotlib SVGs after removing what changes on every run.

matplotlib writes the build time into <dc:date> and draws clip-path, marker and
glyph ids from a random salt unless `svg.hashsalt` is set. This script drops the
date and renames every id in order of first appearance, then compares the text.

usage: python svg_equal.py <published.svg> <rebuilt.svg> [<published.svg> <rebuilt.svg> ...]
Exit status 1 if any pair differs after normalisation.
"""

import hashlib
import re
import sys

ID = re.compile(r'\bid="([^"]+)"')


def normalise(text):
    text = re.sub(r"<dc:date>[^<]*</dc:date>", "<dc:date/>", text)
    names = {}
    for name in ID.findall(text):
        names.setdefault(name, f"id{len(names)}")
    if not names:
        return text
    pattern = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, names)) + r")(?![\w-])")
    return pattern.sub(lambda m: names[m.group(1)], text)


def main(paths):
    failed = 0
    for published, rebuilt in zip(paths[::2], paths[1::2], strict=True):
        a = normalise(open(published, encoding="utf-8").read())
        b = normalise(open(rebuilt, encoding="utf-8").read())
        same = a == b
        failed += not same
        digest = hashlib.sha256(a.encode()).hexdigest()[:16]
        print(f"{'EQUAL' if same else 'DIFFERENT'} normalised_sha256={digest} {published}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
