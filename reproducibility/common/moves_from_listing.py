"""Write the moves.tsv that move_public_urls.py reads, from what a public bucket actually holds.

usage: python3 -I reproducibility/common/moves_from_listing.py <bucket> <prefix> [<prefix> ...]
           [--region us-west-2] [--listing <tsv>] [--out moves.tsv] [--allow-missing]

A raw source's new key is never built from its metadata. The FMS records of four plate-3500008054 ND2s name plate
3500008044 (an acquisition-time labelling error that FMS keeps), and a copy keyed by that barcode put them under
raw_nd2/3500008044/ until they were moved by hand. Here each manifest row whose `public_url` is in the FMS bucket
is found in the listing of `<bucket>` under the given prefixes by its file name and size, and its new URL is the
key it was found at. Exactly one object must match:
- none (not copied yet, or a different size): listed as missing, and the run fails unless --allow-missing;
- more than one: listed as ambiguous, and the run fails (narrow the prefixes, e.g. to raw_nd2/ and raw_czi/).
A match under a folder named for a plate barcode its file name does not contain is reported, not refused:
the key is where the object is, and the name and size say it is the same file.

The bucket is listed anonymously with S3 ListObjectsV2 over https, or read from --listing (a tab-separated
`key<TAB>size` file with a header row). The URLs written are https://s3.<region>.amazonaws.com/<bucket>/<key>, the
form raw_urls.py resolves, spelled as the manifest spells keys (a space as %20, parentheses as they are). Standard
library only. Then run move_public_urls.py <moves.tsv> and fetch_raw.py check.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "public_data_manifest.csv"
FMS_BUCKET = "production.files.allencell.org"
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_BARCODE = re.compile(r"(?<!\d)35\d{8}(?!\d)")
# the bucket of a path-style https URL (the manifest's form) or an s3:// URL
_BUCKET = re.compile(r"^(?:https://s3[.-][a-z0-9-]+\.amazonaws\.com/|s3://)([^/]+)/")


def list_bucket(bucket: str, region: str, prefix: str) -> list[tuple[str, int]]:
    """(key, size) of every object under prefix, by anonymous ListObjectsV2."""
    # path-style: a virtual-hosted name with dots in the bucket (x.allencell.org) fails the TLS hostname check
    base = f"https://s3.{region}.amazonaws.com/{bucket}/"
    out: list[tuple[str, int]] = []
    token = None
    while True:
        query = {"list-type": "2", "max-keys": "1000", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(base + "?" + urllib.parse.urlencode(query), timeout=120) as r:
            root = ET.fromstring(r.read())
        for c in root.iter(_NS + "Contents"):
            out.append((c.findtext(_NS + "Key") or "", int(c.findtext(_NS + "Size") or 0)))
        if root.findtext(_NS + "IsTruncated") != "true":
            return out
        token = root.findtext(_NS + "NextContinuationToken")
        if not token:
            raise RuntimeError(f"{base}: a truncated listing of {prefix!r} gave no continuation token")


def read_listing(path: Path, prefixes: list[str]) -> list[tuple[str, int]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = [(r["key"], int(r["size"])) for r in csv.DictReader(f, delimiter="\t")]
    return [(k, s) for k, s in rows if k.startswith(tuple(prefixes))]


def plan(manifest: Path, objects: list[tuple[str, int]], bucket: str, region: str) -> dict[str, list]:
    """moves [(source_id, new_url)], missing [source_id], ambiguous [(source_id, keys)], misfiled [(id, key)]."""
    by_name: dict[tuple[str, int], list[str]] = defaultdict(list)
    for key, size in objects:
        by_name[(key.rsplit("/", 1)[-1], size)].append(key)
    result: dict[str, list] = {"moves": [], "missing": [], "ambiguous": [], "misfiled": []}
    with manifest.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            source = _BUCKET.match(row["public_url"])
            if not source or source.group(1) != FMS_BUCKET:
                continue
            size = int(row["size_bytes"]) if row["size_bytes"].strip().isdigit() else -1
            keys = by_name.get((row["file_name"], size), [])
            if not keys:
                result["missing"].append(row["source_id"])
            elif len(keys) > 1:
                result["ambiguous"].append((row["source_id"], keys))
            else:
                key = keys[0]
                # the manifest's spelling: a space is %20, '(' and ')' stay as they are (beaker_run.py hands the
                # key to `aws s3 cp` as written, so %28/%29 would name an object that does not exist)
                url = f"https://s3.{region}.amazonaws.com/{bucket}/{urllib.parse.quote(key, safe='/()')}"
                result["moves"].append((row["source_id"], url))
                named = set(_BARCODE.findall(row["file_name"]))
                if any(_BARCODE.fullmatch(part) and part not in named for part in key.split("/")[:-1]):
                    result["misfiled"].append((row["source_id"], key))
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("bucket")
    p.add_argument("prefixes", nargs="+", help="key prefixes to search, e.g. <release>/raw_nd2/ <release>/raw_czi/")
    p.add_argument("--region", default="us-west-2")
    p.add_argument("--listing", type=Path, help="read key<TAB>size from this file instead of listing the bucket")
    p.add_argument("--out", type=Path, default=Path("moves.tsv"))
    p.add_argument("--allow-missing", action="store_true", help="write the moves found even if some are missing")
    p.add_argument("--manifest", type=Path, default=MANIFEST, help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    if a.listing:
        listed = read_listing(a.listing, a.prefixes)
    else:
        listed = [o for prefix in a.prefixes for o in list_bucket(a.bucket, a.region, prefix)]
    # overlapping prefixes, or a listing file with a repeated line, name an object more than once; it is one object
    objects = list(dict.fromkeys(listed))
    r = plan(a.manifest, objects, a.bucket, a.region)
    print(f"{len(objects)} objects under {', '.join(a.prefixes)}; {len(r['moves'])} sources found")
    for sid, key in r["misfiled"]:
        print(f"note: {sid} is at {key}, a folder named for another plate (the key is used as found)")
    for sid in r["missing"]:
        print(f"missing: {sid}")
    for sid, keys in r["ambiguous"]:
        print(f"ambiguous: {sid}: {'; '.join(keys)}")
    if r["ambiguous"] or (r["missing"] and not a.allow_missing):
        stale = f"; {a.out} is from an earlier run, not this one" if a.out.exists() else ""
        print(f"no moves written ({len(r['missing'])} missing, {len(r['ambiguous'])} ambiguous){stale}")
        return 1
    with a.out.open("w", encoding="utf-8", newline="") as f:
        f.write("source_id\tnew_url\n")
        f.writelines(f"{sid}\t{url}\n" for sid, url in r["moves"])
    print(f"wrote {a.out} ({len(r['moves'])} moves)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
