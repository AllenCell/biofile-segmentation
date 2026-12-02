"""Check the Windows BFS 2.34.0 venv that produced the S1 inputs against its own RECORD and v2.34.0.

For every bfs2/*.py file in the venv's site-packages:
  - its sha256 must equal the entry in bfs2-2.34.0.dist-info/RECORD (no copy-into-venv patch);
  - its bytes must equal `git show v2.34.0:<path>` in the BFS repo given as argv[2].

Usage:  python -I <this file> /mnt/c/dev/BFS2_2.34.0_3.13/BFS/.venv/Lib/site-packages <BFS repo>
"""

import base64
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

site, repo = Path(sys.argv[1]), sys.argv[2]
record = site / "bfs2-2.34.0.dist-info" / "RECORD"
rows = {r[0]: r[1] for r in csv.reader(record.read_text().splitlines()) if len(r) >= 2}
py = sorted(k for k in rows if k.startswith("bfs2/") and k.endswith(".py"))
record_bad, tag_bad, tag_missing = [], [], []
for rel in py:
    data = (site / rel).read_bytes()
    digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    if digest != rows[rel]:
        record_bad.append(rel)
    shown = subprocess.run(["git", "-C", repo, "show", f"v2.34.0:{rel}"], capture_output=True, check=False)
    if shown.returncode != 0:
        tag_missing.append(rel)
    elif shown.stdout != data:
        tag_bad.append(rel)
print(f"bfs2 .py files in RECORD: {len(py)}")
print(f"differ from RECORD: {len(record_bad)} {record_bad[:10]}")
print(f"absent at v2.34.0: {len(tag_missing)} {tag_missing[:10]}")
print(f"differ from v2.34.0: {len(tag_bad)} {tag_bad[:10]}")
sys.exit(1 if record_bad or tag_bad or tag_missing else 0)
