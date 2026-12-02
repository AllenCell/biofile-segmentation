"""Pull the log lines S1's guide cites out of F:/Tom20_str/logs/bfs2_20260922_150456.jsonl.

The JSONL covers 2026-09-22 15:04 to 2026-09-24 13:48 (preprocessing, label-free prediction and
the label-free segmentation). Usage:  python3 -I <this file>
"""

import json
import re

LOG = "/mnt/f/Tom20_str/logs/bfs2_20260922_150456.jsonl"
WINDOWS = [
    ("preprocess run 1", "2026-09-22T15:15:50", "2026-09-22T15:31:30",
     r"Crop coordinates|Using manual BR paths|Z-model|selfcal ch1|denoise_cyto3 model|TensorRT unavailable|Ch1 float stats|Label-free prediction using"),
    ("preprocess run 3", "2026-09-22T15:59:09", "2026-09-22T16:05:01",
     r"Skip-if-exists triggered|Skipping (z-attenuation|denoise)|Discovered model|Loading cached LF TRT|Label-free (constant rescaling|prediction using|inference args)|C[23]_T0001"),
    ("label-free segmentation", "2026-09-24T13:26:37", "2026-09-24T13:27:25",
     r"loading model|Loading cached TRT engine|Nuclei Cellpose parameters|Cell Cellpose parameters|Configuration:|T0001|Harmonization nuclei accounting|Relabeled masks|matched cell objects"),
]
rows = []
with open(LOG, encoding="utf-8", errors="replace") as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
for name, start, end, pattern in WINDOWS:
    print(f"== {name} ({start} .. {end})")
    seen = set()
    for r in rows:
        t, event = r.get("timestamp", ""), str(r.get("event"))
        if start <= t <= end and re.search(pattern, event) and event not in seen:
            seen.add(event)
            print(t[11:23], event[:240])
