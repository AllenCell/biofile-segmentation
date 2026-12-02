"""Registry changes between two BFS commits, and which of them a Figure 4 parameter CSV would pick up (stdlib).

A key a pin leaves out takes the registry default of the BFS that runs it, so a default changed between two
commits changes a route without any change to the pin. This loads DEFAULT_PARAMS from two copies of
bfs2/config/_default_params.py (a leaf module) and reports the keys removed, added and with a changed default, and
for each CSV the changed-default keys it does not set.

usage (the two copies from `git show <commit>:bfs2/config/_default_params.py > <file>`):
    python3 -I registry_diff.py <old _default_params.py> <new _default_params.py> <csv> [<csv> ...]
"""

import csv
import importlib.util
import sys
from pathlib import Path


def load(path):
    spec = importlib.util.spec_from_file_location("registry", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {p["Parameter"]: p for p in mod.DEFAULT_PARAMS}


old, new = load(sys.argv[1]), load(sys.argv[2])
changed = sorted(k for k in set(old) & set(new) if old[k].get("Value") != new[k].get("Value"))
added = sorted(set(new) - set(old))
print(
    f"registry: {len(old)} -> {len(new)} keys; removed {sorted(set(old) - set(new))}; "
    f"default changed {[(k, old[k].get('Value'), new[k].get('Value')) for k in changed]}"
)
print(f"added ({len(added)}): {added}")
for path in sys.argv[3:]:
    keys = {r[0] for r in csv.reader(open(path, encoding="utf-8-sig", newline="")) if r}
    print(
        f"{Path(path).name}: changed-default keys it leaves out {[k for k in changed if k not in keys]}; "
        f"added keys it leaves out {len([k for k in added if k not in keys])}"
    )
