"""Compare two matplotlib SVGs: text outside embedded images, then each embedded PNG by pixels.

Usage (from the figures repo, so its environment supplies Pillow and numpy):
    uv run --frozen python <this file> <rebuilt.svg> <published.svg>

Exit 0 only when every difference is (a) the <dc:date> line, (b) the random element ids that
matplotlib draws from uuid4 when rcParams["svg.hashsalt"] is unset (ids are renamed in order of
first appearance before comparing), or (c) an embedded PNG whose decoded pixels are identical.
"""

import base64
import io
import re
import sys

import numpy as np
from PIL import Image

IMG = re.compile(rb'xlink:href="data:image/png;base64,\s*([^"]+)"')
DATE = re.compile(rb"<dc:date>[^<]*</dc:date>")
IDS = re.compile(rb'id="([^"]+)"')


def canonical_ids(text):
    order = {}
    for name in IDS.findall(text):
        order.setdefault(name, b"id%d" % len(order))
    # Longest first so that no id is replaced inside a longer one.
    for name in sorted(order, key=len, reverse=True):
        text = text.replace(b'"' + name + b'"', b'"' + order[name] + b'"')
        text = text.replace(b"#" + name + b")", b"#" + order[name] + b")")
        text = text.replace(b'"#' + name + b'"', b'"#' + order[name] + b'"')
    return text


def split(path):
    raw = open(path, "rb").read()
    images = IMG.findall(raw)
    skeleton = canonical_ids(DATE.sub(b"<dc:date/>", IMG.sub(b'xlink:href="IMG"', raw)))
    return skeleton, images


def pixels(b64):
    im = Image.open(io.BytesIO(base64.b64decode(b"".join(b64.split()))))
    return im.mode, np.asarray(im)


a_skel, a_img = split(sys.argv[1])
b_skel, b_img = split(sys.argv[2])
ok = True
print(f"skeleton (date, image payloads and random ids masked) identical: {a_skel == b_skel}")
ok &= a_skel == b_skel
print(f"embedded PNG count: {len(a_img)} vs {len(b_img)}")
ok &= len(a_img) == len(b_img)
byte_equal = pixel_equal = 0
for i, (x, y) in enumerate(zip(a_img, b_img)):
    if x == y:
        byte_equal += 1
        pixel_equal += 1
        continue
    (mx, px), (my, py) = pixels(x), pixels(y)
    same = mx == my and px.shape == py.shape and np.array_equal(px, py)
    pixel_equal += same
    if not same:
        ok = False
        print(f"image {i}: PIXELS DIFFER mode {mx}/{my} shape {px.shape}/{py.shape}")
print(f"images byte-identical: {byte_equal}/{len(a_img)}; pixel-identical: {pixel_equal}/{len(a_img)}")
print("RESULT:", "drawn content identical" if ok else "CONTENT DIFFERS")
sys.exit(0 if ok else 1)
