"""
Compare label-free vs H2B fluorescent nuclei segmentation.

Generates figures comparing object counts, volume distributions,
and 3D shape metrics between the two segmentation approaches.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parent
LF_CSV = PROJECT / "features_labelfreenuclei" / "FixedOffsetCorrected_Denoised_features.csv"
H2B_CSV = PROJECT / "features_H2B" / "FixedOffsetCorrected_Denoised_features.csv"
OUT_DIR = PROJECT / "analysis_lf_vs_h2b"
OUT_DIR.mkdir(exist_ok=True)

# ── Column names ───────────────────────────────────────────────────────
VOL = "gpu_volume_um3_C1_nuclei"
CP_VOL = "cp_Volume_C1_nuclei"
EQ_DIAM = "cp_EquivalentDiameter_C1_nuclei"
MAJOR = "cp_MajorAxisLength_C1_nuclei"
MINOR = "cp_MinorAxisLength_C1_nuclei"
EXTENT = "cp_Extent_C1_nuclei"
CONVEX = "cp_ConvexArea_C1_nuclei"
FILLED = "cp_FilledArea_C1_nuclei"
BB_VOL = "cp_BoundingBoxVolume_C1_nuclei"

# Short scene labels for plotting
SCENE_LABELS = {
    "3500008393_20260203_20X_Timelapse-01(66)_S0": "Scene 66",
    "3500008393_20260203_20X_Timelapse-01(73)_S0": "Scene 73",
}

# ── Load data ──────────────────────────────────────────────────────────
print("Loading feature tables...")
lf = pd.read_csv(LF_CSV)
h2b = pd.read_csv(H2B_CSV)
print(f"  Label-free: {len(lf):,} objects")
print(f"  H2B:        {len(h2b):,} objects")


# ── Helper: scene label ────────────────────────────────────────────────
def scene_label(scene_id: str) -> str:
    return SCENE_LABELS.get(scene_id, scene_id)


# ── 1. Object counts per scene & timepoint ─────────────────────────────
lf_counts = lf.groupby(["scene_id", "timepoint"])["object_id"].nunique().reset_index(name="count_lf")
h2b_counts = h2b.groupby(["scene_id", "timepoint"])["object_id"].nunique().reset_index(name="count_h2b")
counts = lf_counts.merge(h2b_counts, on=["scene_id", "timepoint"], how="inner")
counts["scene_label"] = counts["scene_id"].map(scene_label)

scenes = counts["scene_id"].unique()
scene_colors = {scenes[0]: "#2196F3", scenes[1]: "#FF9800"}

# ── Figure 1: Count linear regression (pooled + per-scene) ─────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Panel A: Pooled
ax = axes[0]
x_all, y_all = counts["count_h2b"].values, counts["count_lf"].values
slope, intercept, r, p, se = stats.linregress(x_all, y_all)
ax.scatter(
    x_all, y_all, c=[scene_colors[s] for s in counts["scene_id"]], alpha=0.6, edgecolors="k", linewidths=0.3, s=40
)
xlim = [min(x_all) * 0.9, max(x_all) * 1.1]
ax.plot(xlim, [slope * x + intercept for x in xlim], "k--", linewidth=1.5)
ax.plot(xlim, xlim, ":", color="gray", linewidth=1, label="y = x")
ax.set_xlabel("H2B Nuclei Count")
ax.set_ylabel("Label-Free Nuclei Count")
ax.set_title(f"All Scenes\nR\u00b2={r**2:.3f}, slope={slope:.2f}, p={p:.1e}")
ax.legend(fontsize=9)

# Panels B-C: Per scene
for i, scene_id in enumerate(scenes):
    ax = axes[i + 1]
    sc = counts[counts["scene_id"] == scene_id]
    x, y = sc["count_h2b"].values, sc["count_lf"].values
    slope_s, intercept_s, r_s, p_s, _ = stats.linregress(x, y)
    ax.scatter(x, y, c=scene_colors[scene_id], alpha=0.7, edgecolors="k", linewidths=0.3, s=40)
    xl = [min(x) * 0.9, max(x) * 1.1]
    ax.plot(xl, [slope_s * v + intercept_s for v in xl], "k--", linewidth=1.5)
    ax.plot(xl, xl, ":", color="gray", linewidth=1, label="y = x")
    ax.set_xlabel("H2B Nuclei Count")
    ax.set_ylabel("Label-Free Nuclei Count")
    ax.set_title(f"{scene_label(scene_id)}\nR\u00b2={r_s**2:.3f}, slope={slope_s:.2f}, p={p_s:.1e}")
    ax.legend(fontsize=9)

fig.suptitle("Nuclei Count: Label-Free vs H2B Fluorescence", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "01_count_linear_regression.png", dpi=200, bbox_inches="tight")
print("Saved 01_count_linear_regression.png")
plt.close(fig)

# ── Figure 2: Bland-Altman plot ────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for i, scene_id in enumerate(scenes):
    ax = axes[i]
    sc = counts[counts["scene_id"] == scene_id]
    mean_count = (sc["count_h2b"] + sc["count_lf"]) / 2
    diff_count = sc["count_lf"] - sc["count_h2b"]
    mean_diff = diff_count.mean()
    std_diff = diff_count.std()

    ax.scatter(mean_count, diff_count, c=scene_colors[scene_id], alpha=0.7, edgecolors="k", linewidths=0.3, s=40)
    ax.axhline(mean_diff, color="k", linestyle="-", linewidth=1, label=f"Mean diff: {mean_diff:.1f}")
    ax.axhline(
        mean_diff + 1.96 * std_diff,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"+1.96 SD: {mean_diff + 1.96 * std_diff:.1f}",
    )
    ax.axhline(
        mean_diff - 1.96 * std_diff,
        color="r",
        linestyle="--",
        linewidth=1,
        label=f"-1.96 SD: {mean_diff - 1.96 * std_diff:.1f}",
    )
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Mean Count (H2B + LF) / 2")
    ax.set_ylabel("Difference (LF - H2B)")
    ax.set_title(f"{scene_label(scene_id)}")
    ax.legend(fontsize=8, loc="upper left")

fig.suptitle("Bland-Altman: Nuclei Count Agreement", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "02_bland_altman_counts.png", dpi=200, bbox_inches="tight")
print("Saved 02_bland_altman_counts.png")
plt.close(fig)

# ── Figure 3: Count time series ────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, scene_id in enumerate(scenes):
    ax = axes[i]
    sc = counts[counts["scene_id"] == scene_id].sort_values("timepoint")
    ax.plot(
        sc["timepoint"], sc["count_h2b"], "o-", color="#E91E63", markersize=4, linewidth=1.5, label="H2B (fluorescent)"
    )
    ax.plot(sc["timepoint"], sc["count_lf"], "s-", color="#4CAF50", markersize=4, linewidth=1.5, label="Label-free")
    ax.fill_between(sc["timepoint"], sc["count_h2b"], sc["count_lf"], alpha=0.15, color="gray")
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Nuclei Count")
    ax.set_title(scene_label(scene_id))
    ax.legend(fontsize=9)

fig.suptitle("Nuclei Count Over Time", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "03_count_timeseries.png", dpi=200, bbox_inches="tight")
print("Saved 03_count_timeseries.png")
plt.close(fig)

# ── Figure 4: Percent difference time series ───────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

for scene_id in scenes:
    sc = counts[counts["scene_id"] == scene_id].sort_values("timepoint")
    pct_diff = (sc["count_lf"] - sc["count_h2b"]) / sc["count_h2b"] * 100
    ax.plot(
        sc["timepoint"],
        pct_diff,
        "o-",
        color=scene_colors[scene_id],
        markersize=4,
        linewidth=1.5,
        label=scene_label(scene_id),
    )

ax.axhline(0, color="gray", linestyle=":", linewidth=1)
ax.set_xlabel("Timepoint")
ax.set_ylabel("Count Difference (LF - H2B) / H2B  [%]")
ax.set_title("Relative Count Difference Over Time", fontsize=13, fontweight="bold")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "04_pct_diff_timeseries.png", dpi=200, bbox_inches="tight")
print("Saved 04_pct_diff_timeseries.png")
plt.close(fig)

# ── Figure 5: Volume distributions ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, scene_id in enumerate(scenes):
    ax = axes[i]
    lf_vols = lf[lf["scene_id"] == scene_id][VOL].dropna()
    h2b_vols = h2b[h2b["scene_id"] == scene_id][VOL].dropna()
    # Clip to 99th percentile for visualization
    vmax = max(lf_vols.quantile(0.99), h2b_vols.quantile(0.99))
    bins = np.linspace(0, vmax, 80)
    ax.hist(
        h2b_vols.clip(upper=vmax),
        bins=bins,
        alpha=0.55,
        color="#E91E63",
        label=f"H2B (n={len(h2b_vols):,}, med={h2b_vols.median():.0f})",
        density=True,
    )
    ax.hist(
        lf_vols.clip(upper=vmax),
        bins=bins,
        alpha=0.55,
        color="#4CAF50",
        label=f"LF (n={len(lf_vols):,}, med={lf_vols.median():.0f})",
        density=True,
    )
    ax.set_xlabel("Volume (\u00b5m\u00b3)")
    ax.set_ylabel("Density")
    ax.set_title(scene_label(scene_id))
    ax.legend(fontsize=8)

fig.suptitle("Nuclei Volume Distribution", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "05_volume_distributions.png", dpi=200, bbox_inches="tight")
print("Saved 05_volume_distributions.png")
plt.close(fig)

# ── Figure 6: Median volume over time ─────────────────────────────────
lf_med_vol = lf.groupby(["scene_id", "timepoint"])[VOL].median().reset_index(name="med_vol_lf")
h2b_med_vol = h2b.groupby(["scene_id", "timepoint"])[VOL].median().reset_index(name="med_vol_h2b")
vol_ts = lf_med_vol.merge(h2b_med_vol, on=["scene_id", "timepoint"])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, scene_id in enumerate(scenes):
    ax = axes[i]
    sc = vol_ts[vol_ts["scene_id"] == scene_id].sort_values("timepoint")
    ax.plot(sc["timepoint"], sc["med_vol_h2b"], "o-", color="#E91E63", markersize=4, linewidth=1.5, label="H2B")
    ax.plot(sc["timepoint"], sc["med_vol_lf"], "s-", color="#4CAF50", markersize=4, linewidth=1.5, label="Label-free")
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Median Volume (\u00b5m\u00b3)")
    ax.set_title(scene_label(scene_id))
    ax.legend(fontsize=9)

fig.suptitle("Median Nuclei Volume Over Time", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "06_median_volume_timeseries.png", dpi=200, bbox_inches="tight")
print("Saved 06_median_volume_timeseries.png")
plt.close(fig)

# ── Figure 7: 3D shape metric comparison (box plots) ──────────────────
shape_metrics = {
    "Equivalent\nDiameter": EQ_DIAM,
    "Major Axis\nLength": MAJOR,
    "Minor Axis\nLength": MINOR,
    "Extent": EXTENT,
}

fig, axes = plt.subplots(1, len(shape_metrics), figsize=(16, 5))

for ax, (label, col) in zip(axes, shape_metrics.items()):
    lf_vals = lf[col].dropna()
    h2b_vals = h2b[col].dropna()
    # Clip outliers at 1st and 99th percentile for box plot
    lo = min(lf_vals.quantile(0.01), h2b_vals.quantile(0.01))
    hi = max(lf_vals.quantile(0.99), h2b_vals.quantile(0.99))
    lf_clip = lf_vals.clip(lo, hi)
    h2b_clip = h2b_vals.clip(lo, hi)

    bp = ax.boxplot(
        [h2b_clip, lf_clip],
        labels=["H2B", "LF"],
        patch_artist=True,
        widths=0.5,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    bp["boxes"][0].set_facecolor("#E91E63")
    bp["boxes"][0].set_alpha(0.5)
    bp["boxes"][1].set_facecolor("#4CAF50")
    bp["boxes"][1].set_alpha(0.5)
    ax.set_title(label, fontsize=11)

    # Mann-Whitney U test
    stat, mw_p = stats.mannwhitneyu(h2b_vals, lf_vals, alternative="two-sided")
    sig = "***" if mw_p < 0.001 else "**" if mw_p < 0.01 else "*" if mw_p < 0.05 else "ns"
    ax.annotate(sig, xy=(0.5, 0.97), xycoords="axes fraction", ha="center", fontsize=12, fontweight="bold")

fig.suptitle("3D Shape Metrics: H2B vs Label-Free (All Scenes Pooled)", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "07_shape_metric_boxplots.png", dpi=200, bbox_inches="tight")
print("Saved 07_shape_metric_boxplots.png")
plt.close(fig)

# ── Figure 8: Solidity/Convexity comparison ───────────────────────────
# Solidity = volume / convex volume
lf["solidity"] = lf[CP_VOL] / lf[CONVEX].replace(0, np.nan)
h2b["solidity"] = h2b[CP_VOL] / h2b[CONVEX].replace(0, np.nan)
# Elongation = major / minor axis
lf["elongation"] = lf[MAJOR] / lf[MINOR].replace(0, np.nan)
h2b["elongation"] = h2b[MAJOR] / h2b[MINOR].replace(0, np.nan)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (metric, title) in zip(
    axes, [("solidity", "Solidity (Volume / Convex Volume)"), ("elongation", "Elongation (Major / Minor Axis)")]
):
    lf_vals = lf[metric].dropna()
    h2b_vals = h2b[metric].dropna()
    lo = min(lf_vals.quantile(0.01), h2b_vals.quantile(0.01))
    hi = max(lf_vals.quantile(0.99), h2b_vals.quantile(0.99))
    bins = np.linspace(lo, hi, 60)
    ax.hist(
        h2b_vals.clip(lo, hi),
        bins=bins,
        alpha=0.55,
        color="#E91E63",
        label=f"H2B (med={h2b_vals.median():.3f})",
        density=True,
    )
    ax.hist(
        lf_vals.clip(lo, hi),
        bins=bins,
        alpha=0.55,
        color="#4CAF50",
        label=f"LF (med={lf_vals.median():.3f})",
        density=True,
    )
    ax.set_xlabel(title)
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

fig.suptitle("Nuclear Shape Comparison", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "08_solidity_elongation.png", dpi=200, bbox_inches="tight")
print("Saved 08_solidity_elongation.png")
plt.close(fig)

# ── Summary statistics table ──────────────────────────────────────────
summary_rows = []
for scene_id in scenes:
    sc = counts[counts["scene_id"] == scene_id]
    slope_s, _, r_s, p_s, _ = stats.linregress(sc["count_h2b"], sc["count_lf"])
    diff = sc["count_lf"] - sc["count_h2b"]
    pct = diff / sc["count_h2b"] * 100

    lf_v = lf[lf["scene_id"] == scene_id][VOL].dropna()
    h2b_v = h2b[h2b["scene_id"] == scene_id][VOL].dropna()

    summary_rows.append(
        {
            "Scene": scene_label(scene_id),
            "Timepoints": len(sc),
            "H2B Total Objects": h2b[h2b["scene_id"] == scene_id]["object_id"].nunique() * len(sc),
            "LF Total Objects": lf[lf["scene_id"] == scene_id]["object_id"].nunique() * len(sc),
            "Mean Count H2B": f"{sc['count_h2b'].mean():.0f}",
            "Mean Count LF": f"{sc['count_lf'].mean():.0f}",
            "Mean Diff (LF-H2B)": f"{diff.mean():.1f}",
            "Mean % Diff": f"{pct.mean():.1f}%",
            "R\u00b2": f"{r_s**2:.4f}",
            "Slope": f"{slope_s:.3f}",
            "p-value": f"{p_s:.2e}",
            "H2B Med Vol (\u00b5m\u00b3)": f"{h2b_v.median():.0f}",
            "LF Med Vol (\u00b5m\u00b3)": f"{lf_v.median():.0f}",
        }
    )

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_DIR / "summary_statistics.csv", index=False)
print("\nSaved summary_statistics.csv")
print("\n" + summary_df.to_string(index=False))

# ── Merged count table for downstream use ─────────────────────────────
counts.to_csv(OUT_DIR / "nuclei_counts_per_timepoint.csv", index=False)
print(f"\nSaved nuclei_counts_per_timepoint.csv ({len(counts)} rows)")

print(f"\nAll outputs saved to: {OUT_DIR}")
