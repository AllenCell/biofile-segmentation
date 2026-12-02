"""Is the ND2 a file list names also on the public Allen Cell S3 bucket? (stdlib, read-only, HTTP HEAD)

Files under \\\\allen\\programs\\allencell\\data\\proj0\\<path> are FMS files, and FMS also serves them at
https://s3.us-west-2.amazonaws.com/production.files.allencell.org/<path>. For each distinct `path` of the file
list this prints the HTTP status, size, ETag and Last-Modified of that URL (no body is read). With an output
path it also writes the file list with every reachable FMS path replaced by its URL, which BFS can read
directly (the Figure 3 high-power runs did).

usage: python3 -I nd2_s3.py <file list csv> [<output csv>]
"""

import csv
import sys
import urllib.request
from pathlib import Path

PREFIX = "\\\\allen\\programs\\allencell\\data\\proj0\\"
BUCKET = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/"
src = sys.argv[1]
with open(src, encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields, rows = reader.fieldnames, list(reader)
urls = {}
for p in dict.fromkeys(r["path"] for r in rows):
    if p.startswith(BUCKET):
        url = p
    elif p.startswith(PREFIX):
        url = BUCKET + p[len(PREFIX):].replace("\\", "/")
    else:
        print(f"not an FMS path: {p}")
        continue
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            h = r.headers
            print(f"HTTP {r.status} bytes {h['Content-Length']} etag {h['ETag']} modified {h['Last-Modified']} {url}")
            urls[p] = url
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"unreachable ({e}) {url}")
if len(sys.argv) > 2:
    for r in rows:
        r["path"] = urls.get(r["path"], r["path"])
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {sys.argv[2]}")
