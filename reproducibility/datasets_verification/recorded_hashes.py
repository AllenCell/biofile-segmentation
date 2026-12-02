"""For every single-file row of ../datasets.csv, find where the guides already record its sha256.

Usage (from this folder): python3 recorded_hashes.py ../datasets.csv .. > recorded_hashes.out

Searches every *.md, *.out, *.txt, *.json and *.sha256 file under the reproducibility folder (except this
folder) for the first 8 hex digits of the hash, and prints the files that contain them. A row whose hash no
guide records is listed as "not recorded in any guide" (it was hashed for the first time here).
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

csv_path, repro = Path(sys.argv[1]), Path(sys.argv[2])
texts = {}
for p in repro.rglob("*"):
    if not p.is_file() or "datasets_verification" in p.parts or "regen_main" in p.parts:
        continue
    if p.suffix.lower() in (".md", ".out", ".txt", ".json", ".sha256") and p.stat().st_size < 5_000_000:
        texts[p.relative_to(repro).as_posix()] = p.read_text(encoding="utf-8", errors="replace")

with csv_path.open(encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
print("dataset_id\tsha256\trecorded_in")
for r in rows:
    h = r["sha256_or_manifest"]
    if not re.fullmatch(r"[0-9a-f]{64}", h):
        continue
    pre = h[:8]
    hits = sorted(f for f, t in texts.items() if pre in t)
    print(
        f"{r['dataset_id']}\t{h}\t{'; '.join(hits[:6]) + (' ...' if len(hits) > 6 else '') if hits else 'not recorded in any guide'}"
    )
