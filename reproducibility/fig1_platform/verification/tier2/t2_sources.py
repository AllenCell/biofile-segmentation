"""Tier-2 identity checks for Figure 1 and the graphical abstract (read-only, CPU only).

    python t2_sources.py <FIGREPO>      (any Python >= 3.11; standard library only)

1. Every file the figure build read (the `inputs` of the newest record in
   figures/provenance/<name>.json) is hashed in FIGREPO and compared with the recorded sha256 prefix
   and with BUILD.json's git-blob sha1.
2. Every asset hash recorded in the staging metadata (metadata.json `restoration_*` entries,
   nikon_platform.json, nikon_classifier.json, figure3_matched_review/metadata.json) is compared
   with the committed asset.
3. Every acquisition-drive source those metadata files name, with a recorded sha256, is checked for
   existence, size (where recorded) and full sha256.
Prints one line per check and a final tally; exit status 1 on any mismatch.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
FAILS: list[str] = []
SEEN: set[str] = set()


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check(label: str, ok: bool, detail: str) -> None:
    print(("OK   " if ok else "FAIL ") + label + " " + detail, flush=True)
    if not ok:
        FAILS.append(label)


def check_source(entry: dict, owner: str) -> None:
    path = Path(entry["path"])
    if not path.is_absolute():
        path = ROOT / path
    key = str(path)
    if key in SEEN or "sha256" not in entry:
        return
    SEEN.add(key)
    if not path.exists():
        check(f"source[{owner}]", False, f"missing {path}")
        return
    size = path.stat().st_size
    if "bytes" in entry:
        check(f"source-size[{owner}]", size == entry["bytes"], f"{size} {path}")
    digest = sha256(path)
    check(f"source-sha256[{owner}]", digest == entry["sha256"], f"{digest[:16]} {path}")


def walk_sources(obj, owner: str) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "sources" and isinstance(v, list):
                for s in v:
                    if isinstance(s, dict) and "path" in s:
                        check_source(s, owner)
            elif k == "sources" and isinstance(v, dict):  # figure3_matched_review layout
                for s in v.values():
                    check_source(s, owner)
            else:
                walk_sources(v, owner)
    elif isinstance(obj, list):
        for v in obj:
            walk_sources(v, owner)


build = json.loads((ROOT / "figures/BUILD.json").read_text())["sources"]
for name in ("figure_1", "graphical_abstract"):
    latest = json.loads((ROOT / f"figures/provenance/{name}.json").read_text())["versions"][-1]
    print(f"== {name}: provenance v{latest['version']} built {latest['built_at']} at {latest['figure_repo']['commit']}")
    for entry in latest["inputs"]:
        path = ROOT / entry["path"]
        digest = sha256(path)
        check(
            f"input[{name}]",
            digest.startswith(entry["sha256"]) and path.stat().st_size == entry["bytes"],
            f"{digest} {entry['path']}",
        )
        if entry["path"] in build:
            check(f"BUILD.json[{name}]", blob_sha1(path) == build[entry["path"]], entry["path"])

pe = ROOT / "data/platform_examples"
meta = json.loads((pe / "metadata.json").read_text())
recipe = meta["restoration_recipe"]
check("recipe", sha256(ROOT / recipe["path"]) == recipe["sha256"], recipe["path"])
assets = {}
for e in meta["examples"]:
    if e["id"].startswith("restoration_"):
        assets[e["asset"]] = e["asset_sha256"]
        walk_sources(e, e["id"])
for jname in ("nikon_platform.json", "nikon_classifier.json"):
    info = json.loads((pe / jname).read_text())
    for layer in info["layers"].values():
        if "asset" in layer:
            assets[layer["asset"]] = layer["asset_sha256"]
        if "surface_asset" in layer:
            assets[layer["surface_asset"]] = layer["surface_asset_sha256"]
    xy = "nikon_platform_xy.npz" if jname == "nikon_platform.json" else "nikon_classifier_xy.npz"
    assets[xy] = info["xy_asset_sha256"]
    walk_sources(info, jname)
walk_sources(json.loads((pe / "platform_division.json").read_text()), "platform_division.json")
for asset, digest in sorted(assets.items()):
    check("asset", sha256(pe / asset) == digest, asset)

f3 = json.loads((ROOT / "data/figure3_matched_review/metadata.json").read_text())
low = f3["powers"]["low"]
check(
    "asset[abstract]", sha256(ROOT / "data/figure3_matched_review" / low["asset"]) == low["asset_sha256"], low["asset"]
)
walk_sources(low["metadata"], "figure3_low_S00")
for key, s in low["metadata"]["sources"].items():
    if "scoring_receipt" in s:
        check_source(
            {"path": s["scoring_receipt"], "sha256": s["scoring_receipt_sha256"]}, f"figure3_low_S00:{key}:receipt"
        )

print(f"\n{len(FAILS)} failures; {len(SEEN)} acquisition/archive sources hashed")
sys.exit(1 if FAILS else 0)
