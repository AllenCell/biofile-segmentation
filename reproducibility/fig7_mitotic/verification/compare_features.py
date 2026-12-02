"""Compare a rerun feature table with the original, and check the new shape columns against skimage.

python compare_features.py <new_csv> <old_csv> [skimage_scene]
"""

import os
import sys

import numpy as np
import pandas as pd

K = ["scene_id", "timepoint", "object_id"]
SHAPE = ("cp_ConvexArea", "cp_Solidity", "cp_FilledArea")


def main() -> None:
    new_path, old_path = sys.argv[1], sys.argv[2]
    new = pd.read_csv(new_path)
    if os.environ.get("COMPARE_EXCLUDE"):  # scene_diffs csv: drop scenes whose inputs changed
        g = pd.read_csv(os.environ["COMPARE_EXCLUDE"])
        new = new[~new.scene_id.isin(g.loc[g.state != "same", "scene_id"])]
    scenes = set(new.scene_id.astype(str))
    old = pd.concat(c[c.scene_id.astype(str).isin(scenes)] for c in pd.read_csv(old_path, chunksize=50_000))
    print(f"rows new {len(new)} old {len(old)}; columns new {new.shape[1]} old {old.shape[1]}")
    only_new = sorted(set(new.columns) - set(old.columns))
    only_old = sorted(set(old.columns) - set(new.columns))
    print("columns only in new:", only_new)
    print("columns only in old:", only_old)
    m = old.merge(new, on=K, how="outer", suffixes=("_old", "_new"), indicator=True)
    print("row match:", m._merge.value_counts().to_dict())
    m = m[m._merge == "both"]
    changed = []
    for c in sorted(set(new.columns) & set(old.columns) - set(K)):
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
            if not (a.astype(str) == b.astype(str)).all():
                changed.append((c, "non-numeric differs", int((a.astype(str) != b.astype(str)).sum())))
            continue
        a, b = a.to_numpy(float), b.to_numpy(float)
        nan_diff = int((np.isnan(a) != np.isnan(b)).sum())
        ok = ~np.isnan(a) & ~np.isnan(b)
        rel = np.abs(a[ok] - b[ok]) / np.maximum(np.abs(a[ok]), 1e-12)
        n_bad = int((rel > 1e-4).sum())
        if nan_diff or n_bad:
            changed.append((c, f"max rel {rel.max() if rel.size else 0:.3g}", n_bad + nan_diff))
    print(f"\ncolumns that changed (rel > 1e-4 or NaN pattern), {len(changed)}:")
    for c, how, n in changed:
        print(f"  {c}: {n} rows, {how}")
    unexpected = [c for c, _, _ in changed if not c.startswith(SHAPE)]
    print("\nunexpected changes:", unexpected or "none")
    for c in [c for c in new.columns if c.startswith("cp_Solidity")]:
        ext = c.replace("Solidity", "Extent")
        print(
            f"{c}: old == Extent in {(m[c + '_old'] == m[ext + '_old']).mean():.1%} of rows, "
            f"new == Extent in {(m[c + '_new'] == m[ext + '_new']).mean():.1%}; new median {m[c + '_new'].median():.3f}"
        )

    if len(sys.argv) > 3:
        import tifffile
        from skimage.measure import regionprops

        s = sys.argv[3]
        mask = tifffile.imread(
            rf"E:\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows\{s}\{s}_C1_T0001_cp_masks.tif"
        )
        ref = pd.DataFrame(
            [
                (p.label, p.area_convex, p.area / p.area_convex if p.area_convex else np.inf, p.area_filled)
                for p in regionprops(mask)
            ],
            columns=["object_id", "convex", "solidity", "filled"],
        )
        got = new[new.scene_id == s].merge(ref, on="object_id")
        for col, r in (
            ("cp_ConvexArea_C0_nuclei", "convex"),
            ("cp_Solidity_C0_nuclei", "solidity"),
            ("cp_FilledArea_C0_nuclei", "filled"),
        ):
            if col in got:
                g, e = got[col].to_numpy(float), got[r].to_numpy(float)
                e = np.where(np.isinf(e), np.nan, e)  # the CSV writer stores inf as NaN
                same = np.isclose(g, e, rtol=1e-9, equal_nan=True)
                print(f"skimage {s} {col}: {int(same.sum())} of {len(got)} equal")


if __name__ == "__main__":
    main()
