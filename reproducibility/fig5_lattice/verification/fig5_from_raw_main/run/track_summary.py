"""One summary row per BFS tracking_data.json: tracks, detections, divisions, frames, objects in the first and last frame.

usage: python -I track_summary.py name=path/to/tracking_data.json [...]
"""

import json
import sys
from collections import Counter

print("run,tracks,detections,frames,divisions(parents with >=2 children),tracks_with_parent,objects_first,objects_last")
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    tracks = json.load(open(path))["tracks"]
    per_frame: Counter = Counter()
    parent_of: dict = {}
    for tid, dets in tracks.items():
        for d in dets:
            per_frame[int(d["timepoint"])] += 1
        parents = {str(d.get("parent_id")) for d in dets} - {"None", "", "-1"}
        if parents:
            parent_of[tid] = parents.pop()
    children = Counter(parent_of.values())
    divisions = sum(1 for n in children.values() if n >= 2)
    frames = sorted(per_frame)
    print(
        f"{name},{len(tracks)},{sum(per_frame.values())},{len(frames)},{divisions},{len(parent_of)},"
        f"{per_frame[frames[0]]},{per_frame[frames[-1]]}"
    )
