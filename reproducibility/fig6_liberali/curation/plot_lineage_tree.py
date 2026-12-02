"""Lineage tree from the single T1 progenitor to T_FIG, coloured by T7 founder.

    python plot_lineage_tree.py [run] [T_FIG]     (default sweeps/seg/B2_bfs_mitotic_group 600)

Reads <run>/lineage_edits/final/lineage.csv (build_final_lineage.py) and writes
<root>/analysis/figures/lineage_T1-<T_FIG>.{png,pdf,svg} plus a small stats table. Only the progenitor's tree is drawn;
tracks that do not trace to it are counted in the caption, not drawn. A branch that ends before T_FIG without
dividing is marked with a small bar (the nucleus left the field, died, or its track could not be continued).
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "sweeps/seg/B2_bfs_mitotic_group")
T_FIG = int(sys.argv[2]) if len(sys.argv) > 2 else 600
OUT = ROOT / "analysis/figures"  # = analysis/figures beside the original script
COLORS = {0: "#222222", 1: "#1f77b4", 2: "#2ca02c", 3: "#d62728", 4: "#ff7f0e"}
MIN_PER_FRAME = 5.0  # frame_interval_min from the project CSV; T1-T6 are a separate block of unknown spacing

lin = pd.read_csv(RUN / "lineage_edits/final/lineage.csv")
lin = lin[lin["first"] <= T_FIG]
kids: dict[int, list[int]] = {}
for r in lin.itertuples():
    if r.parent_id == r.parent_id:
        kids.setdefault(int(r.parent_id), []).append(int(r.track_id))
info = lin.set_index("track_id")
prog = int(lin.loc[lin["first"] == 1, "track_id"].iloc[0])

# leaf order: depth-first, earlier-born daughter first; a track's y is the mean of its daughters' y
y: dict[int, float] = {}
order: list[int] = []


def place(k: int) -> float:
    ch = sorted(kids.get(k, []), key=lambda c: (info.loc[c, "first"], c))
    if not ch:
        y[k] = float(len(order))
        order.append(k)
    else:
        y[k] = sum(place(c) for c in ch) / len(ch)
    return y[k]


place(prog)
fig, ax = plt.subplots(figsize=(14, max(8, 0.12 * len(order))))
ended_early = 0
for k, yk in y.items():
    r = info.loc[k]
    end = min(int(r["last"]), T_FIG)
    c = COLORS.get(int(r.founder), "#888888")
    ax.plot([r["first"], end], [yk, yk], color=c, lw=1.1, solid_capstyle="butt")
    ch = kids.get(k, [])
    if ch:
        ys = [y[x] for x in ch]
        ax.plot([end, end], [min(ys), max(ys)], color=c, lw=0.8)
        for x in ch:  # a daughter born a frame or more after the mother's last frame: draw the join
            fx = info.loc[x, "first"]
            if fx > end:
                ax.plot([end, fx], [y[x], y[x]], color=COLORS.get(int(info.loc[x, "founder"]), "#888"), lw=1.1)
    elif end < T_FIG:
        ended_early += 1
        ax.plot([end, end], [yk - 0.3, yk + 0.3], color=c, lw=0.8)
# a nucleus cannot have more than two daughters: mark every place the curated lineage still says so
open_points = [k for k in y if len(kids.get(k, [])) > 2]
for k in open_points:
    ax.plot([min(int(info.loc[k, "last"]), T_FIG)], [y[k]], "o", ms=9, mfc="none", mec="#cc00cc", mew=1.5)
ax.set_xlim(0, T_FIG + 5)
ax.set_ylim(-1, len(order))
ax.invert_yaxis()
ax.set_yticks([])
ax.set_xlabel("frame (T1-T6: earlier acquisition block, spacing unknown; T7 on: 5 min per frame)")
sec = ax.secondary_xaxis(
    "top", functions=(lambda f: (f - 7) * MIN_PER_FRAME / 60.0, lambda h: h * 60.0 / MIN_PER_FRAME + 7)
)
sec.set_xlabel("hours from T7")
for f, c in COLORS.items():
    ax.plot([], [], color=c, lw=3, label="progenitor and its daughters" if f == 0 else f"founder {f} (T7)")
ax.legend(loc="lower left", fontsize=9, frameon=False)

alive = lin[(lin["last"] >= T_FIG) & (lin["first"] <= T_FIG)]
in_tree = alive[alive["root"] == prog]
n_div = int(sum(1 for k in y if kids.get(k)))
ax.set_title(
    f"Liberali organoid W1-P11 roi00: lineage from one progenitor, T1-T{T_FIG}\n"
    f"{len(in_tree)} of {len(alive)} nuclei at T{T_FIG} trace to the progenitor; {n_div} divisions; "
    f"max generation {int(info.loc[list(y), 'generation'].max())}; {ended_early} branches end before T{T_FIG}"
    + (f"; {len(open_points)} open points (magenta: >2 daughters)" if open_points else ""),
    fontsize=11,
)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"lineage_T1-{T_FIG}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
stats = pd.DataFrame(
    [
        dict(frame=t, nuclei=int(((lin["first"] <= t) & (lin["last"] >= t) & (lin["root"] == prog)).sum()))
        for t in range(1, T_FIG + 1, 25)
    ]
)
stats.to_csv(OUT / f"lineage_T1-{T_FIG}_counts.csv", index=False)
print(f"{len(y)} tracks drawn, {n_div} divisions, {len(in_tree)}/{len(alive)} at T{T_FIG} in the tree -> {OUT}")
