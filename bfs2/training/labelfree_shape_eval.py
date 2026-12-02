"""Size-unbiased SHAPE metrics for label-free predictions, per phenotype class.

WHY THIS EXISTS. IoU cannot rank models on the failure that matters for mitotic cells, because it
is strongly size-biased: within interphase alone, recall at IoU 0.75 doubles from the smallest size
quintile (0.372) to the largest (0.745). Mitotic nuclei are roughly half interphase volume, so a
naive mitotic-vs-interphase recall gap of 0.52 collapses to 0.02 once objects are size-matched --
about 95% of the apparent "mitotic problem" was object size, not phenotype.

The real, remaining phenotype effect is SHAPE, and these descriptors do not scale with volume:

  elongation  sqrt(largest / smallest inertia eigenvalue), computed in micrometres so anisotropic
              voxels cannot fake it. A round interphase nucleus sits near 1; an anaphase pair or a
              telophase dumbbell is clearly higher.
  solidity    voxel count over its inertia-equivalent ellipsoid. Convex blobs approach 1; a
              two-lobed or gapped chromatin mass drops below.
  MSD         mean symmetric surface distance in micrometres -- unlike IoU it does not punish a
              small object for the same absolute boundary error.

The headline number is ELONGATION RECOVERY: where the prediction's elongation sits between
gold-interphase (0%) and gold-mitotic (100%). A model drawing an interphase nucleus in a mitotic
cell's place scores ~0% or below; one rendering condensed chromatin approaches 100%. Measured on
this dataset it moved from -62.7% to -26.6% when crops were centred on mitotic objects, while
twenty arms that reweighted the loss instead all sat between -47% and -63%.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Mitotic phases as the phenotype classifier names them.
MITOTIC_CLASSES = frozenset({"telophase", "anaphase", "prophase", "prometaphase", "metaphase"})


def descriptors(mask: np.ndarray, voxel_um: tuple[float, float, float]) -> tuple[float, float]:
    """``(elongation, solidity)`` for one binary object. Scale-free; NaN for tiny objects."""
    idx = np.argwhere(mask)
    if len(idx) < 8:
        return float("nan"), float("nan")
    pts = idx * np.asarray(voxel_um, dtype=np.float64)
    ev = np.linalg.eigvalsh(np.cov(pts - pts.mean(axis=0), rowvar=False))
    ev = np.clip(ev, 1e-9, None)
    # A uniform solid ellipsoid with semi-axis A has variance A^2 / 5 along that axis, so
    # sqrt(5 * ev) recovers its semi-axes and a convex blob scores solidity ~1 (2*sigma would
    # undersize the ellipsoid by ~30% and put every solid object near 1.4).
    a, b, c = np.sqrt(5.0 * ev)
    ell = (4.0 / 3.0) * np.pi * a * b * c / float(np.prod(voxel_um))
    return float(np.sqrt(ev.max() / ev.min())), (float(len(idx) / ell) if ell > 0 else float("nan"))


def mean_surface_distance(a: np.ndarray, b: np.ndarray, voxel_um: tuple[float, float, float]) -> float:
    """Mean symmetric surface distance between two binary objects, in micrometres."""
    from scipy import ndimage as ndi

    if not a.any() or not b.any():
        return float("nan")
    sa = a & ~ndi.binary_erosion(a, iterations=1, border_value=0)
    sb = b & ~ndi.binary_erosion(b, iterations=1, border_value=0)
    if not sa.any() or not sb.any():
        return float("nan")
    da = ndi.distance_transform_edt(~sb, sampling=voxel_um)
    db = ndi.distance_transform_edt(~sa, sampling=voxel_um)
    return float((da[sa].mean() + db[sb].mean()) / 2.0)


def shape_rows(
    gold: np.ndarray,
    pred: np.ndarray,
    label_classes: dict[int, str],
    voxel_um: tuple[float, float, float],
    *,
    volume: str = "",
) -> list[dict]:
    """Per-object shape rows: gold and matched-prediction descriptors, plus their surface distance.

    Matching is by best overlap -- the same rule AP uses -- so "matched" here means the object the
    accuracy curves also counted.
    """
    from scipy import ndimage as ndi

    rows: list[dict] = []
    objs = ndi.find_objects(gold)
    pred_objs = ndi.find_objects(pred)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        cls = str(label_classes.get(i, "")).lower()
        if not cls:
            continue
        assert sl is not None
        gm = gold[sl] == i
        g_e, g_s = descriptors(gm, voxel_um)
        sub = pred[sl][gm]
        cand, cnt = np.unique(sub, return_counts=True)
        keep = cand > 0
        p_e = p_s = msd = float("nan")
        if keep.any():
            # Measure the matched prediction over ITS OWN extent, not the gold bounding box: an
            # over-segmented or shifted prediction clipped to the gold box would inherit the gold
            # shape, biasing pred_elongation / MSD -- and the recovery headline -- toward gold.
            p_lab = int(cand[keep][np.argmax(cnt[keep])])
            p_sl = pred_objs[p_lab - 1]
            assert p_sl is not None
            union = tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(sl, p_sl, strict=True))
            pm = pred[union] == p_lab
            p_e, p_s = descriptors(pm, voxel_um)
            msd = mean_surface_distance(gold[union] == i, pm, voxel_um)
        rows.append(
            {
                "volume": volume,
                "gt_label": i,
                "gt_class": cls,
                "is_mitotic": cls in MITOTIC_CLASSES,
                "gold_elongation": g_e,
                "pred_elongation": p_e,
                "gold_solidity": g_s,
                "pred_solidity": p_s,
                "surface_distance_um": msd,
            }
        )
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Per-class medians plus the elongation-recovery headline."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out = []
    sels: list[tuple[str, pd.Series]] = [("mitotic", df["is_mitotic"]), ("interphase", df["gt_class"] == "interphase")]
    for name, sel in sels:
        sub: pd.DataFrame = df[sel]
        if sub.empty:
            continue
        out.append(
            {
                "population": name,
                "n": len(sub),
                "gold_elongation": float(sub["gold_elongation"].median()),
                "pred_elongation": float(sub["pred_elongation"].median()),
                "gold_solidity": float(sub["gold_solidity"].median()),
                "pred_solidity": float(sub["pred_solidity"].median()),
                "surface_distance_um": float(sub["surface_distance_um"].median()),
            }
        )
    res = pd.DataFrame(out)
    if res.empty:  # neither population present (e.g. only apoptotic labels)
        return res
    try:
        gm = res.loc[res.population == "mitotic", "gold_elongation"].iloc[0]
        pm = res.loc[res.population == "mitotic", "pred_elongation"].iloc[0]
        gi = res.loc[res.population == "interphase", "gold_elongation"].iloc[0]
        if abs(gm - gi) > 1e-6:
            res["elongation_recovery_pct"] = [100.0 * (pm - gi) / (gm - gi)] * len(res)
    except (IndexError, KeyError):
        pass
    return res


def plot_shape(summary: pd.DataFrame, path: Path) -> Path | None:  # pragma: no cover - plotting
    """Bar chart: gold vs predicted elongation per population, annotated with recovery."""
    if summary is None or summary.empty:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        x = np.arange(len(summary))
        ax.bar(x - 0.19, summary["gold_elongation"], 0.38, label="gold", color="#4a5568")
        ax.bar(x + 0.19, summary["pred_elongation"], 0.38, label="predicted", color="#0f766e")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p}\n(n={n})" for p, n in zip(summary.population, summary.n, strict=False)])
        ax.set_ylabel("elongation (size-unbiased)")
        rec = summary.get("elongation_recovery_pct")
        title = "Predicted vs gold shape"
        if rec is not None and len(rec):
            title += f"  —  elongation recovery {rec.iloc[0]:.0f}%"
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path
    except Exception as e:  # noqa: BLE001 - a plot failure must never lose the metrics CSV
        logger.warning("Shape plot failed (%s); metrics CSV is still written.", e)
        return None
