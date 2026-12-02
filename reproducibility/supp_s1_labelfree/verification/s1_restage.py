"""Tier-2 check for Figure S1: re-stage every S1 asset from the archived TOM20 project and compare.

The figures repo's own staging code (scripts/stage_tom20_label_free.py and
scripts/stage_figure1_examples.py::stage_structures) is run with its output folder redirected
to OUT, so nothing in the figures repo or in the archive is written. Then:

  1. every source file recorded in tom20_label_free.json / metadata.json is re-hashed;
  2. every frozen asset S1 reads is re-hashed against the hash its JSON records;
  3. every re-staged .npz is compared with the frozen one, byte for byte and array by array;
  4. the re-staged tom20_label_free.json and the three structure entries are compared with
     the frozen JSON.

Run from the figures repo root (so `uv` resolves its locked environment, with the images extra):
    CUDA_VISIBLE_DEVICES="" uv run --frozen --extra images python <this file> <OUT dir>
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402

FIGREPO = Path.cwd()
FROZEN = FIGREPO / "data/platform_examples"
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
assert not any(OUT.iterdir()), f"{OUT} must be empty"
sys.path.insert(0, str(FIGREPO / "scripts"))

import stage_figure1_examples as sfe  # noqa: E402
import stage_tom20_label_free as stl  # noqa: E402

sfe.DEST = OUT
stl.DEST = OUT

failures = []


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, message):
    print(("ok   " if ok else "FAIL ") + message)
    if not ok:
        failures.append(message)


label_free = json.loads((FROZEN / "tom20_label_free.json").read_text())
examples = {e["id"]: e for e in json.loads((FROZEN / "metadata.json").read_text())["examples"]}
structure_ids = ("tom20_denoised", "megaseg", "nellie")

# 1. Sources.
sources = {s["path"]: s for s in label_free["sources"]}
for row in label_free["rows"]:
    sources.update({s["path"]: s for s in row["sources"]})
for key in structure_ids:
    sources.update({s["path"]: s for s in examples[key]["sources"]})
for path, record in sorted(sources.items()):
    p = Path(path)
    check(
        p.stat().st_size == record["bytes"] and sha(p) == record["sha256"],
        f"source {path} bytes={record['bytes']} sha256={record['sha256'][:16]}",
    )

# 2. Frozen assets against their recorded hashes.
recorded = {}
for row in label_free["rows"]:
    for k, v in row["asset_hashes"].items():
        recorded[row[k]] = v
for key in structure_ids:
    e = examples[key]
    recorded[e["asset"]] = e["asset_sha256"]
    if "surface_asset" in e:
        recorded[e["surface_asset"]] = e["surface_asset_sha256"]
    for region in ("overview", "detail"):
        sub = e[region]
        if "asset" in sub:
            recorded[sub["asset"]] = sub["asset_sha256"]
        if "surface_asset" in sub:
            recorded[sub["surface_asset"]] = sub["surface_asset_sha256"]
for name, digest in sorted(recorded.items()):
    check(sha(FROZEN / name) == digest, f"frozen asset {name} == recorded {digest[:16]}")

# 3./4. Re-stage into OUT and compare.
shutil.copy2(FROZEN / "metadata.json", OUT / "metadata.json")  # stage_tom20 reads cameras from it
stl.main()
restaged = sfe.stage_structures(repro_settings.to_vast("F:\\Tom20_str"))
(OUT / "metadata.json").unlink()

for path in sorted(OUT.glob("*.npz")):
    frozen = FROZEN / path.name
    byte_same = sha(path) == sha(frozen)
    with np.load(path) as a, np.load(frozen) as b:
        arrays_same = sorted(a.files) == sorted(b.files) and all(
            a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a.files
        )
    check(arrays_same, f"re-staged {path.name}: arrays identical (bytes identical: {byte_same})")

check(
    (OUT / "tom20_label_free.json").read_bytes() == (FROZEN / "tom20_label_free.json").read_bytes(),
    "re-staged tom20_label_free.json byte-identical",
)
for entry in restaged:
    entry = json.loads(json.dumps(entry))
    frozen = dict(examples[entry["id"]])
    # stage_figure1_examples.main() adds asset_sha256 after staging; compare it separately.
    frozen_asset_sha = frozen.pop("asset_sha256")
    check(entry == frozen, f"re-staged metadata entry '{entry['id']}' equals frozen entry")
    check(sha(OUT / entry["asset"]) == frozen_asset_sha, f"{entry['asset']} hash == asset_sha256")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
