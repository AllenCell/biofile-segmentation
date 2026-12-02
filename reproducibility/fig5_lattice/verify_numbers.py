"""Compare a fig5_numbers.csv against the published Figure 5 v33 values (truth/published_fig5_numbers.csv).

    python verify_numbers.py <out-dir>/fig5_numbers.csv [--mode figure|frozen|common]

Each published row is looked up in the given mode (rows of panel `original`, `summary` and
`C-legend` are mode-independent and read from mode `common`). Exit status 1 on any difference.
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("numbers", type=Path)
    ap.add_argument("--mode", default="figure", choices=["figure", "frozen"])
    ap.add_argument("--expected", type=Path, default=HERE / "truth" / "published_fig5_numbers.csv")
    a = ap.parse_args()
    got = pd.read_csv(a.numbers)
    expected = pd.read_csv(a.expected)
    bad = 0
    for r in expected.itertuples():
        mode = "common" if r.panel in {"original", "summary", "C-legend"} else a.mode
        hit = got[
            got["mode"].eq(mode) & got.panel.eq(r.panel) & got.tracker.eq(r.tracker) & got.quantity.eq(r.quantity)
        ]
        value = float(hit.value.iloc[0]) if len(hit) else float("nan")
        ok = len(hit) == 1 and math.isclose(value, float(r.value), rel_tol=0, abs_tol=1e-12)
        bad += not ok
        print(
            f"{'OK  ' if ok else 'DIFF'} {r.panel:9} {r.tracker:8} {r.quantity:52} published={r.value:<22} computed={value}"
        )
    print(f"{len(expected) - bad}/{len(expected)} published numbers reproduced ({a.numbers}, mode {a.mode})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
