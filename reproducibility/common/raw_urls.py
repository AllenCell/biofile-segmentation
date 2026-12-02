"""Where each raw source is public now: public_data_manifest.csv is the only place a raw URL lives.

The guides, route files and file lists name raw acquisitions by the public URL they had when they were written
(today the Allen file management system's bucket, production.files.allencell.org). When a source moves to a new
public bucket, its row of public_data_manifest.csv gets the new `public_url` and keeps the old one in
`previous_urls` (`;`-separated; move_public_urls.py does both). Every tool then follows the move without editing
a route or a file list:

- beaker_run.py plan maps each URL in --upload-url, --alias, the parameter CSV and the file list through current()
  and records the change in rewrites.tsv;
- regen.py fills ${RAW:<source_id>} in a route file with url_for(<source_id>);
- fetch_raw.py reads `public_url` directly.

A URL the manifest does not know is returned unchanged. Standard library only.
"""

from __future__ import annotations

import csv
import re
import urllib.parse
from functools import cache
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "public_data_manifest.csv"
# https://s3.<region>.amazonaws.com/<bucket>/<key> and s3://<bucket>/<key> name the same object (the BFS recipes'
# file lists write the s3:// form); both resolve.
_S3_HTTPS = re.compile(r"^https://s3[.-][a-z0-9-]+\.amazonaws\.com/([^/]+)/(.+)$")


def _spellings(url: str) -> list[str]:
    m = _S3_HTTPS.match(url)
    if not m:
        return [url]
    bucket, key = m.group(1), m.group(2)
    # the URL percent-encodes the key (a space is %20); an s3:// path may spell it as is
    return list(dict.fromkeys([url, f"s3://{bucket}/{key}", f"s3://{bucket}/{urllib.parse.unquote(key)}"]))


@cache
def _rows(path: Path = MANIFEST) -> tuple[dict[str, str], dict[str, str]]:
    """(source_id -> current public_url, any URL the manifest has given a source -> its current public_url)."""
    by_id: dict[str, str] = {}
    by_url: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            current = (row.get("public_url") or "").strip()
            by_id[row["source_id"]] = current
            if not current.startswith(("https://", "http://", "s3://")):
                continue
            for spelled in _spellings(current):
                by_url[spelled] = current
            for old in (row.get("previous_urls") or "").split(";"):
                for spelled in _spellings(old.strip()) if old.strip() else []:
                    if spelled == current:
                        continue
                    if by_url.get(spelled, current) != current:
                        raise ValueError(f"{path}: {spelled} is a previous URL of two sources")
                    by_url[spelled] = current
    return by_id, by_url


def current(url: str, path: Path = MANIFEST) -> str:
    """The public URL a recorded raw-source URL resolves to now (the URL itself if the manifest does not know it)."""
    if not isinstance(url, str) or not url.startswith(("https://", "http://", "s3://")):
        return url
    return _rows(path)[1].get(url, url)


def url_for(source_id: str, path: Path = MANIFEST) -> str:
    """The current public URL of one source; an error if it has none (not public yet) or is unknown."""
    by_id = _rows(path)[0]
    if source_id not in by_id:
        raise KeyError(f"{path.name} has no source_id {source_id!r}")
    url = by_id[source_id]
    if not url.startswith(("https://", "http://", "s3://")):
        raise KeyError(f"{source_id} has no public URL yet ({path.name} public_url = {url!r})")
    return url
