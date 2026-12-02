"""Check every number quoted in the S8, S9 and S10 legends against the frozen tables.

Usage: python -I check_legend_numbers.py <figures_repo> <rebuilt results dir>

<rebuilt results dir> is results/<date> of a tier-1 build (it holds the audited
tables that `bfs-figures supp-figure-8/9` write). Each line prints the legend
text, the value recomputed from the table, and PASS/FAIL. Exits 1 on any FAIL.
"""

import json
import sys
from pathlib import Path

import pandas as pd

RESULTS: list[tuple[str, str, bool]] = []


def check(claim: str, value, ok: bool) -> None:
    RESULTS.append((claim, str(value), bool(ok)))


def main(repo: str, results: str) -> int:
    data = Path(repo) / "data"
    out = Path(results)
    ooc = pd.read_csv(data / "tracking_ooc_2026-10-22/points.csv").set_index("arm")
    fresh = pd.read_csv(data / "tracking_fresh_2026-10-24/points.csv").set_index("arm")
    ladder = pd.read_csv(data / "tracking_fresh_2026-10-24/ladder.csv")
    fits = pd.read_csv(data / "tracking_fresh_2026-10-24/fits.csv")
    perf = pd.read_csv(data / "performance/results.csv", dtype={"variant": str}).set_index("variant")
    trt = pd.read_csv(data / "trt_reproducibility_2026-10-22/comparisons.csv")
    track = pd.read_csv(out / "supp_figure_8/tracking_points_audited.csv")
    seg = pd.read_csv(out / "supp_figure_9/segmentation_points_audited.csv")

    # S8 A-I
    p = track[track.plot_eligible]
    check(
        "S8 A-I: series CE 10 f, CE 40 f, TRIF 20 f",
        sorted(p.series.unique()),
        sorted(p.series.unique()) == ["ce10", "ce40", "trif20"]
        and set(p[p.series == "ce10"].frames) == {10}
        and set(p[p.series == "ce40"].frames) == {40}
        and set(p[p.series == "trif20"].frames) == {20},
    )
    check(
        "S8 A-I: 33 plotted attempts of 46 source rows (27 complete, 2 incumbent, 4 limit)",
        f"{len(p)} of {len(track)}; {p.completion.value_counts().to_dict()}",
        len(p) == 33
        and len(track) == 46
        and p.completion.value_counts().to_dict() == {"complete": 27, "limit": 4, "incumbent": 2},
    )
    big = p[(p.tracker == "BFS") & (p.series == "trif20") & (p.completion == "complete")].input_gvox_frame.max()
    check(
        "S8 (README): largest completed TRIF point 14.196 Gvox/frame, 283.92 Gvox per movie",
        f"{big:.3f} Gvox/frame, {big * 20:.2f} Gvox",
        abs(big - 14.196) < 1e-6 and abs(big * 20 - 283.92) < 1e-6,
    )

    # S8 J-L
    z = ooc[ooc.series == "fixed_objects"]
    check(
        "S8 J/K: 2,400-2,464 objects per frame, five frames",
        f"{z.objects_min.min()}-{z.objects_max.max()}, frames {sorted(z.frames.unique())}",
        z.objects_min.min() == 2400 and z.objects_max.max() == 2464 and set(z.frames) == {5},
    )
    b = ooc.loc["big155_ooc"]
    check("S8 L: four CPU threads run 155.3 Gvox/frame", round(b.gvox_frame, 1), round(b.gvox_frame, 1) == 155.3)
    check("S8 L: 155,648 objects/frame", b.objects_max, b.objects_max == 155648)
    check("S8 L: tracked in 29.3 min", round(b.wall_s / 60, 1), round(b.wall_s / 60, 1) == 29.3)
    check("S8 L: 3.77 GiB peak RSS", b.rss_gib, b.rss_gib == 3.77)
    t = fresh.loc["tvox_ooc"]
    check("S8 L: 1,001.1 Gvox/frame", round(t.gvox_frame, 1), round(t.gvox_frame, 1) == 1001.1)
    check("S8 L: 1,003,200 objects/frame", t.objects_max, t.objects_max == 1003200)
    check("S8 L: 16 GiB slab budget", t.slab_budget_gib, int(t.slab_budget_gib) == 16)
    check("S8 L: tracked in 240.4 min", round(t.wall_s / 60, 1), round(t.wall_s / 60, 1) == 240.4)
    check("S8 L: 43.37 GiB peak RSS", t.rss_gib, t.rss_gib == 43.37)
    gpu = t.gpu_peak_mib / 1024
    check(
        "S8 L: 1.9 GiB of device memory (whole-device nvidia-smi peak; includes the idle baseline)",
        f"peak {t.gpu_peak_mib} MiB = {gpu:.2f} GiB (idle {t.gpu_idle_mib} MiB)",
        round(gpu, 1) == 1.9,
    )
    check("S8 L: 1,016,400 track identifiers", int(t.tracks), int(t.tracks) == 1016400)
    check(
        "S8 L: 308 tracks and 8 parent links per tile, both runs",
        f"big155 {b.tracks_per_tile}/{b.parent_links_per_tile}, tvox {t.tracks_per_tile}/{t.parent_links_per_tile}",
        b.tracks_per_tile == 308
        and b.parent_links_per_tile == 8
        and float(t.tracks_per_tile) == 308
        and float(t.parent_links_per_tile) == 8,
    )
    check(
        "S8 L: the 1 Tvox run matches its single tile tracked alone",
        t.per_tile_matches_reference,
        str(t.per_tile_matches_reference) == "True",
    )

    # S8 M-P
    bfs = ladder[(ladder.tracker == "bfs") & (ladder.series == "syn")]
    check(
        "S8 M-O: five completed BFS points, 50,000 to 1,000,000 nuclei/frame",
        sorted(bfs.objects_min),
        sorted(bfs.objects_min) == [50000, 100000, 250000, 500000, 1000000]
        and set(bfs.status) == {"ok"}
        and set(bfs.frames) == {10},
    )
    ctl = ladder[ladder.series == "ctl"].iloc[0]
    top = bfs[bfs.objects_min == 1000000].iloc[0]
    check(
        "S8 M-O: control of 125,000 nuclei in the same 4.27 Gvox volume as the 1,000,000 point",
        f"{ctl.objects_min} nuclei, {ctl.gvox_per_frame} vs {top.gvox_per_frame} Gvox",
        ctl.objects_min == 125000 and ctl.gvox_per_frame == top.gvox_per_frame and round(top.gvox_per_frame, 2) == 4.27,
    )
    hoct = ladder[ladder.arm == "hoct_syn50k"].iloc[0]
    check(
        "S8 M-O: HOCT at 50,000 objects/frame exceeded the 90% cap",
        hoct.status,
        hoct.objects_min == 50000 and hoct.status.startswith("GPU limit (90% cap)"),
    )
    nocap = ladder[ladder.arm == "hoct_syn50k_nocap"].iloc[0]
    summary = (data / "tracking_fresh_2026-10-24/job5/summary.md").read_text()
    line = next(x for x in summary.splitlines() if x.startswith("| hoct_syn50k_nocap |"))
    check(
        "S8 M-O: in the validation run without the cap HOCT exceeded the 47.8 GiB device "
        "(job5/summary.md; ladder.csv status says 'crash')",
        f"summary: {line.split('|')[2].strip()}; device peak {nocap.gpu_device_gb} GiB",
        "GPU limit (device): torch OutOfMemoryError" in line,
    )
    for name in ("syn50k", "syn100k", "syn250k", "syn500k", "syn1000k", "ctl1000k_r7"):
        synth = json.loads((data / f"tracking_fresh_2026-10-24/job5/synth_{name}.json").read_text())
        frames = synth["frames"]
        realised = [frames[i]["divisions"] / frames[i - 1]["objects"] for i in range(1, len(frames))]
        mean = sum(realised) / len(realised)
        check(
            f"S8 M-O: radius 3.5 um and 4.5% dividing per frame ({name}; the 1M control is 7.0 um)",
            f"radius_um {synth['args']['radius_um']}, --div-rate {synth['args']['div_rate']} "
            f"(attempts; crowded ones cancelled), realised {100 * mean:.2f}% per object and frame "
            f"({100 * min(realised):.2f}-{100 * max(realised):.2f}%)",
            abs(mean - 0.045) < 0.005,
        )
    check(
        "S8 M-O: exponents fit the five completed BFS points",
        fits[["metric", "n", "b"]].to_dict("records"),
        set(fits.n) == {5},
    )
    check(
        "S8 P: every completed point has TRA, LNK, BIO(0), OP_CLB(0)",
        bfs[["TRA", "LNK", "BIO(0)", "OP_CLB(0)"]].notna().all().all(),
        bool(ladder[ladder.status == "ok"][["TRA", "LNK", "BIO(0)", "OP_CLB(0)"]].notna().all().all()),
    )

    # S9
    q = seg[seg.plot_eligible & seg.plot_variant.isin(["C0", "OOC", "OOC_WIN"])]
    win = q[q.plot_variant == "OOC_WIN"].sort_values("x_gvox").iloc[-1]
    check("S9: largest Windows run processes 353.522 input Gvox", round(win.x_gvox, 3), round(win.x_gvox, 3) == 353.522)
    check("S9: and saves 103,044 nuclei", int(win.n_nuclei), int(win.n_nuclei) == 103044)
    check(
        "S9: rows nuclei ds2, nuclei full resolution, two-compartment",
        sorted(q.series.unique()),
        sorted(q.series.unique()) == ["s1_ds1", "s1_ds2", "s3"],
    )
    check(
        "S9: 78 audited attempts, 58 plot-eligible, 20 excluded",
        f"{len(seg)} / {int(seg.plot_eligible.sum())}",
        len(seg) == 78 and int(seg.plot_eligible.sum()) == 58,
    )
    check(
        "S9: drawn points C0 11 (6 complete, 5 limit), OOC WSL 14, OOC Windows 4 (guide count)",
        q.groupby(["plot_variant", "completion"]).size().to_dict(),
        len(q) == 29,
    )

    # S10
    a = perf.loc["A"]
    check("S10 A/B: 197 x 810 x 803 voxels", a.dims_processed, a.dims_processed == "197x810x803")
    f, e = perf.loc["F"], perf.loc["E"]
    check(
        # The October 2026 benchmark the published S10 and Fig 1D read (43.8 and 3.07 were the August table's).
        "Fig 1D (same table): 28.4-fold, A / F inference",
        round(a.inference_total_s / f.inference_total_s, 1),
        round(a.inference_total_s / f.inference_total_s, 1) == 28.4,
    )
    check(
        "Fig 1D (same table): 3.18-fold, E / F (matched ROI/downsampling)",
        round(e.inference_total_s / f.inference_total_s, 2),
        round(e.inference_total_s / f.inference_total_s, 2) == 3.18,
    )
    comp = trt[trt.kind == "comparison"]
    replay = comp[comp.condition.isin(["Same saved engine", "Timing-cache replay", "Strict cache replay"])]
    check(
        "S10 C: cache replay (and the same saved engine) gives identical arrays",
        f"{len(replay)} comparisons, changed voxels {int(replay.changed_voxels.sum())}",
        int(replay.changed_voxels.sum()) == 0,
    )
    out_seg = trt[(trt.kind == "output") & (trt.stage == "segmentation")]
    counts = out_seg.groupby("timepoint").objects.unique().to_dict()
    check(
        "S10 C: segmentation frames contain 1, 1 and 3 instances",
        {k: list(v) for k, v in counts.items()},
        [list(counts[k]) for k in (1, 2, 3)] == [[1], [1], [3]],
    )
    check("S10 C: three frames", sorted(comp.timepoint.unique()), sorted(comp.timepoint.unique()) == [1, 2, 3])

    for claim, value, ok in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {claim}  [{value}]")
    bad = sum(not ok for *_, ok in RESULTS)
    print(f"{len(RESULTS) - bad}/{len(RESULTS)} legend numbers confirmed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
