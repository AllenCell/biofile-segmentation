"""Check every row of parameter CSVs against one BFS tree's registry, without importing bfs2.

    python -I -B registry_keys.py <bfs_tree> <csv> [<csv> ...]

Loads <bfs_tree>/bfs2/config/_default_params.py by path (it imports nothing from bfs2) and reads the
two removal sets of migrate_params_csv in bfs2/config/params_io.py. Each CSV must have the four columns
Parameter, Value, Stage, Description. A row is then one of:
  registered          in DEFAULT_PARAMS
  plugin              plugin_<id>_<key>, written by a plugin's widgets (bfs2/plugins/base.py), never registered
  migrate duplicate   a legacy name migrate_params_csv removes in favour of its replacement
  migrate obsolete    a key migrate_params_csv removes because nothing reads it
  NOT REGISTERED      none of these: ignored by every stage and dropped by the next GUI save
"""

import csv
import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

tree = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("_dp", tree / "bfs2/config/_default_params.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
registered = {p["Parameter"] for p in mod.DEFAULT_PARAMS}
src = (tree / "bfs2/config/params_io.py").read_text(encoding="utf-8")


def removal_set(name: str) -> set[str]:
    m = re.search(name + r"\s*=\s*\{(.*?)\n    \}", src, re.S)
    if not m:
        raise SystemExit(f"{name} not found in params_io.py")
    return set(re.findall(r'"([^"]+)"', m.group(1)))


duplicates, obsolete = removal_set("duplicates_to_remove"), removal_set("obsolete_to_remove")
print(
    f"{tree}: {len(registered)} registered keys; migrate removes {len(duplicates)} duplicates, {len(obsolete)} obsolete"
)


def kind(key: str) -> str:
    if key in registered:
        return "registered"
    if key.startswith("plugin_"):
        return "plugin"
    if key in duplicates:
        return "migrate duplicate"
    if key in obsolete:
        return "migrate obsolete"
    return "NOT REGISTERED"


for path in sys.argv[2:]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    widths = Counter(len(r) for r in rows)
    header_ok = rows[0] == ["Parameter", "Value", "Stage", "Description"]
    keys = [r[0] for r in rows[1:]]
    kinds = Counter(kind(k) for k in keys)
    print(
        f"== {Path(path).name}: header {'ok' if header_ok else rows[0]}, row widths {dict(widths)}, "
        f"{len(keys)} rows ({len(set(keys))} distinct): {dict(sorted(kinds.items()))}"
    )
    for r in rows[1:]:
        k = kind(r[0])
        if k not in ("registered", "plugin"):
            print(f"   {k}: {r[0]} = {r[1][:50]!r}")
