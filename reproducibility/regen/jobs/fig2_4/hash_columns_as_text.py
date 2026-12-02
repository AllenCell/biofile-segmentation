"""Read checksum columns as text in every pandas.read_csv of this process (regen only, 2026-11-13).

pandas 2.3.3's C float parser segfaults on a token with a 10+ digit exponent, and type inference
hands it any value that starts like a number: the regenerated F3-H-S11 cpsam raw mask's
prediction_sha256 is 7800e3583510374dd304..., read as 7800 x 10^3583510374, and the Figure 3
assembly died with exit 139 inside read_csv. A checksum is never a number, so a column whose name
says it holds one is read as str. Every other column is parsed exactly as before, and a checksum
column already came back as text (object), so no output changes. Importing this module installs it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

CHECKSUM = re.compile(r"sha\d*|md5|checksum|digest|hash", re.IGNORECASE)
HEADER_KW = ("sep", "delimiter", "compression", "encoding", "header", "skiprows", "comment")
_read_csv = pd.read_csv


def read_csv(filepath_or_buffer, *args, **kwargs):
    if isinstance(filepath_or_buffer, (str, Path)) and not args and not isinstance(kwargs.get("dtype"), (str, type)):
        head = {k: kwargs[k] for k in HEADER_KW if k in kwargs}
        cols = [c for c in _read_csv(filepath_or_buffer, nrows=0, **head).columns if CHECKSUM.search(str(c))]
        if cols:
            kwargs["dtype"] = {**{c: str for c in cols}, **(kwargs.get("dtype") or {})}
    return _read_csv(filepath_or_buffer, *args, **kwargs)


if getattr(pd.read_csv, "__module__", "") != __name__:
    pd.read_csv = read_csv
