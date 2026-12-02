"""Stage a lattice series for HOCT: symlink images and masks as t000.tif ... in two folders.

HOCT reads `<images>/tNNN.tif` and `<masks>/tNNN.tif` (frame 000 = first timepoint). Nothing is
copied; the sources stay read-only.

    python score/stage_hoct.py --images <Denoised_Crop>/stitched_with_metadata_S0 \
        --masks <segmented masks dir> --out <stage> [--first-tp 100 --n 200]

Published run: images = F:/.../preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop/
stitched_with_metadata_S0 (stitched_with_metadata_S0_C1_T0100.tif ...), masks =
F:/.../testing/ruleE_bridgefix_merged (stitched_with_metadata_S0_C1_T0100_cp_masks.tif ...).
"""

import argparse
import re
from pathlib import Path


def frames(folder, first, n):
    out = {}
    for p in Path(folder).glob("*.tif"):
        m = re.search(r"_T(\d{4})(?:_|\.)", p.name)
        if m and first <= int(m.group(1)) < first + n:
            out[int(m.group(1)) - first] = p
    if len(out) != n:
        raise SystemExit(f"{folder}: found {len(out)} of {n} timepoints")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first-tp", type=int, default=100)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    for kind, src in (("images", a.images), ("masks", a.masks)):
        d = a.out / kind
        d.mkdir(parents=True, exist_ok=True)
        for f, p in sorted(frames(src, a.first_tp, a.n).items()):
            link = d / f"t{f:03d}.tif"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(p.resolve())
    print(f"staged {a.n} frames in {a.out}")


if __name__ == "__main__":
    main()
