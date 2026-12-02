"""Compare two folders of stage images pair by pair: byte identity, voxel identity and difference statistics.

    python -I img_stats.py <A> <B>

Every *.tif under A is paired with B by relative path. Per pair: byte-identical (file contents), voxel-identical
(pixel arrays), differing voxels, max |diff|, mean |diff|, p99.99 |diff| (exact, from a histogram of |diff|) and the
Pearson r of the two arrays. Totals per channel (`_C<n>_` in the file name) and overall. Integer images only.
Arrays are compared in z slabs, so memory stays at a few slabs.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile


def same_bytes(a, b, block=16 << 20) -> bool:
    """Byte comparison in 16 MiB reads (filecmp reads 8 KiB at a time, which is very slow on the WSL /mnt drives)."""
    if Path(a).stat().st_size != Path(b).stat().st_size:
        return False
    with open(a, "rb", buffering=0) as fa, open(b, "rb", buffering=0) as fb:
        while True:
            x, y = fa.read(block), fb.read(block)
            if x != y:
                return False
            if not x:
                return True

SLAB = 16


def stats(pa: Path, pb: Path) -> dict:
    if same_bytes(pa, pb):  # byte-identical: no need to decode the pixels
        with tifffile.TiffFile(pa) as t:
            shape = t.series[0].shape
        n = int(np.prod(shape))
        return {
            "byte": True,
            "shape_a": shape,
            "shape_b": shape,
            "shape": True,
            "n": n,
            "ndiff": 0,
            "max": 0,
            "sabs": 0.0,
            "mean": 0.0,
            "p9999": 0,
            "r": 1.0,
            "voxel": True,
        }
    x, y = tifffile.imread(pa), tifffile.imread(pb)
    d = {"byte": False, "shape_a": x.shape, "shape_b": y.shape}
    if x.shape != y.shape:
        d["shape"] = False
        return d
    d["shape"] = True
    if d["byte"] or np.array_equal(x, y):  # fast path: identical pixels need no statistics
        d.update(n=x.size, ndiff=0, max=0, sabs=0.0, mean=0.0, p9999=0, r=1.0, voxel=True)
        return d
    hist = np.zeros(1, dtype=np.int64)
    n = ndiff = 0
    mx = 0
    sx = sy = sxx = syy = sxy = sabs = 0.0
    x2 = x.reshape(-1, *x.shape[-2:]) if x.ndim >= 2 else x.reshape(1, 1, -1)
    y2 = y.reshape(x2.shape)
    for z in range(0, x2.shape[0], SLAB):
        a = x2[z : z + SLAB].astype(np.int64).ravel()
        b = y2[z : z + SLAB].astype(np.int64).ravel()
        ad = np.abs(a - b)
        n += a.size
        ndiff += int(np.count_nonzero(ad))
        mx = max(mx, int(ad.max()) if ad.size else 0)
        sabs += float(ad.sum())
        h = np.bincount(ad)
        if h.size > hist.size:
            h[: hist.size] += hist
            hist = h
        else:
            hist[: h.size] += h
        af, bf = a.astype(np.float64), b.astype(np.float64)
        sx += af.sum()
        sy += bf.sum()
        sxx += (af * af).sum()
        syy += (bf * bf).sum()
        sxy += (af * bf).sum()
    cov = sxy / n - (sx / n) * (sy / n)
    va, vb = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
    r = cov / np.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")
    c = np.cumsum(hist)
    p9999 = int(np.searchsorted(c, 0.9999 * n))
    d.update(n=n, ndiff=ndiff, max=mx, sabs=sabs, mean=sabs / n, p9999=p9999, r=float(r), voxel=ndiff == 0)
    return d


def main() -> int:
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    fa = {str(p.relative_to(a)) for p in a.rglob("*.tif")}
    fb = {str(p.relative_to(b)) for p in b.rglob("*.tif")}
    common = sorted(fa & fb)
    print(f"# A={a}\n# B={b}\n# {len(common)} pairs, {len(fa - fb)} only in A, {len(fb - fa)} only in B")
    for k in sorted(fa - fb)[:10]:
        print("  only A:", k)
    for k in sorted(fb - fa)[:10]:
        print("  only B:", k)
    tot = defaultdict(
        lambda: {
            "files": 0,
            "byte": 0,
            "voxel": 0,
            "shape_diff": 0,
            "n": 0,
            "ndiff": 0,
            "max": 0,
            "sabs": 0.0,
            "p9999": 0,
            "rmin": 1.0,
        }
    )
    for k in common:
        s = stats(a / k, b / k)
        m = re.search(r"_C(\d+)_", Path(k).name)
        for key in (f"C{m.group(1)}" if m else "C?", "ALL"):
            t = tot[key]
            t["files"] += 1
            t["byte"] += s["byte"]
            if not s["shape"]:
                t["shape_diff"] += 1
                continue
            t["voxel"] += s["voxel"]
            t["n"] += s["n"]
            t["ndiff"] += s["ndiff"]
            t["max"] = max(t["max"], s["max"])
            t["sabs"] += s["sabs"]
            t["p9999"] = max(t["p9999"], s["p9999"])
            if not np.isnan(s["r"]):
                t["rmin"] = min(t["rmin"], s["r"])
        if not s["shape"]:
            print(f"  {k}: SHAPE {s['shape_a']} vs {s['shape_b']} (byte-identical {s['byte']})")
            continue
        print(
            f"  {k}: byte-identical {s['byte']}, voxel-identical {s['voxel']}, differing {s['ndiff']} of {s['n']} "
            f"({s['ndiff'] / s['n']:.4f}), max |diff| {s['max']}, mean |diff| {s['mean']:.4f}, "
            f"p99.99 {s['p9999']}, r {s['r']:.7f}"
        )
    for key in sorted(tot):
        t = tot[key]
        frac = t["ndiff"] / t["n"] if t["n"] else 0.0
        mean = t["sabs"] / t["n"] if t["n"] else 0.0
        print(
            f"TOTAL {key}: {t['files']} files, byte-identical {t['byte']}/{t['files']}, voxel-identical "
            f"{t['voxel']}/{t['files']}, shape differs {t['shape_diff']}, differing voxels {t['ndiff']:,} of "
            f"{t['n']:,} ({frac:.4f}), max |diff| {t['max']}, mean |diff| {mean:.4f}, worst p99.99 {t['p9999']}, "
            f"min r {t['rmin']:.7f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
