"""Build the learned division scorer (bfs2/tracking/learned_scorer.py) from Cell Tracking Challenge ground truth.

Every division candidate the tracking gates admit is scored by the model; this script harvests
those candidates (and every candidate link of the assignment step) from real tracking runs,
labels each one against the GT lineage, and fits one small HistGradientBoosting model per
held-out dataset plus the one shipped with BFS2.

    # 1. harvest: one benchmark run per sequence, recording every admitted candidate
    python scripts/train_tracking_scorer.py harvest --candidates <dir> -- \\
        run --ctc-root <root> --out <bench out> --methods bfs --datasets <ds> --sequences <seq>
    # 2. label the candidates against <root>/<ds>/<seq>_GT/TRA and the finished run
    python scripts/train_tracking_scorer.py label --candidates <dir> --bench-out <bench out> \\
        --ctc-root <root> [--ctc-root <root2> ...] --table div.parquet --link-table links.parquet
    # 3. leave-one-dataset-out models + metrics, and the shipped model (all datasets)
    python scripts/train_tracking_scorer.py train --table div.parquet [--link-table links.parquet] \\
        --out-dir <dir> --ship bfs2/tracking/models/tracking_scorer.json

A candidate is TRUE when its mother and both daughters are, by largest overlap with the GT TRA
markers, a GT mother and her two daughters in the frame after her last; it is ACCEPTED when the
finished run divided that mother into those two daughters. The model is trained on accepted
candidates (the only ones a veto changes). Its veto threshold is the one, among THRESHOLDS, with
the largest leave-one-dataset-out gain (false divisions removed minus true ones removed) that
loses on no dataset -- chosen, for each held-out model, without the held-out dataset. The
features are learned_scorer.DIVISION_FEATURES; no dataset or modality information enters them.

``--link-table`` also evaluates a near-tie link model the same way; it is reported, not shipped.

The shipped model was built from the 37 CTC development sequences (every dataset in the
benchmark's training, dev and held-out CTC folders plus Fluo-N3DL-TRIC; never Fluo-N3DL-TRIF)
tracked with track_link_model=none (``harvest`` adds it unless told otherwise).
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Model capacity: small enough to ship (<100 KB of JSON) and to evaluate per candidate in microseconds.
MODEL_PARAMS = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
}


def cmd_harvest(args, bench_argv: list[str]) -> None:
    import bfs2
    from bfs2.tracking import learned_scorer

    print("bfs2:", bfs2.__file__, file=sys.stderr)
    ds = bench_argv[bench_argv.index("--datasets") + 1]
    seq = bench_argv[bench_argv.index("--sequences") + 1]
    path = Path(args.candidates) / ds / f"{seq}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = path.open("w", encoding="utf-8")

    def record(row):
        out.write(json.dumps(row) + "\n")

    links: list = []

    def record_links(t, prev_labels, curr_labels, x):
        links.append((np.full(len(x), t), prev_labels, curr_labels, x))

    if not any(a.startswith("track_link_model=") for a in bench_argv):
        # Harvest what the gates alone admit, so a model is never trained on its own vetoes.
        bench_argv = [*bench_argv, "--bfs-param", "track_link_model=none"]
    learned_scorer.CANDIDATE_RECORDER = record
    learned_scorer.LINK_RECORDER = record_links
    sys.argv = ["benchmark_ctc_tracking.py", *bench_argv]
    try:
        runpy.run_path(str(Path(__file__).with_name("benchmark_ctc_tracking.py")), run_name="__main__")
    finally:
        out.close()
        if links:
            import pandas as pd

            df = pd.DataFrame(np.concatenate([x for *_, x in links]), columns=list(learned_scorer.LINK_FEATURES))
            df.insert(0, "curr", np.concatenate([c for _, _, c, _ in links]))
            df.insert(0, "prev", np.concatenate([p for _, p, _, _ in links]))
            df.insert(0, "t", np.concatenate([t for t, *_ in links]))
            df.astype(dict.fromkeys(learned_scorer.LINK_FEATURES, "float32")).to_parquet(
                path.with_suffix(".links.parquet")
            )


def _read_tracks(path: Path) -> dict[int, tuple[int, int, int]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            label, b, e, p = map(int, line.split())
            rows[label] = (b, e, p)
    return rows


def _det_to_gt(det_file: Path, gt_file: Path) -> dict[int, set[int]]:
    """Detection label -> the GT labels whose marker it holds most of."""
    import tifffile

    d, g = np.squeeze(tifffile.imread(det_file)), np.squeeze(tifffile.imread(gt_file))
    d = d.reshape(g.shape)
    sel = (g > 0) & (d > 0)
    pairs, counts = np.unique(np.stack([g[sel], d[sel]]).astype(np.int64), axis=1, return_counts=True)
    best: dict[int, tuple[int, int]] = {}
    for (gl, dl), c in zip(pairs.T, counts, strict=True):
        if c > best.get(int(gl), (0, 0))[0]:
            best[int(gl)] = (int(c), int(dl))
    out: dict[int, set[int]] = defaultdict(set)
    for gl, (_, dl) in best.items():
        out[dl].add(gl)
    return out


def _accepted(div, dets, res_dir: Path) -> list[int]:
    """1 where the finished run divided the candidate's mother into exactly its two daughters."""
    import tifffile

    res = _read_tracks(res_dir / "res_track.txt")
    masks = sorted(res_dir.glob("mask*.tif"))
    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def frame(t):
        if t not in cache:
            d = np.squeeze(tifffile.imread(dets[t]))
            cache[t] = (d, np.squeeze(tifffile.imread(masks[t])).reshape(d.shape))
        return cache[t]

    def res_label(t, det_label):
        d, r = frame(t)
        v = r[d == det_label]
        v = v[v > 0]
        return int(np.bincount(v).argmax()) if len(v) else 0

    out = []
    for t, parent, d1, d2 in zip(div.t, div.parent, div.d1, div.d2, strict=True):
        rp, r1, r2 = res_label(t - 1, parent), res_label(t, d1), res_label(t, d2)
        out.append(
            int(bool(rp and r1 and r2 and r1 != r2 and res.get(r1, (0, 0, 0))[2] == rp == res.get(r2, (0, 0, 0))[2]))
        )
    return out


def _label_sequence(job):
    """``(division candidates, candidate links)`` of one sequence, labelled against its GT lineage."""
    import pandas as pd

    cand_file, det_dir, gt_dir, ds, seq = job
    rows = [json.loads(line) for line in Path(cand_file).read_text(encoding="utf-8").split("\n") if line.strip()]
    link_file = Path(cand_file).with_suffix(".links.parquet")
    links = pd.read_parquet(link_file) if link_file.exists() else pd.DataFrame()
    gt = _read_tracks(gt_dir / "man_track.txt")
    kids = defaultdict(set)
    for label, (_, _, p) in gt.items():
        if p:
            kids[p].add(label)
    dets = sorted(det_dir.glob("*.tif"))
    gts = sorted(gt_dir.glob("man_track*.tif"))
    maps: dict[int, dict[int, set[int]]] = {}

    def m(t):
        if t not in maps:
            maps[t] = _det_to_gt(dets[t], gts[t])
        return maps[t]

    for r in rows:
        t = r["t"]
        gp, g1, g2 = m(t - 1).get(r["parent"], set()), m(t).get(r["d1"], set()), m(t).get(r["d2"], set())
        true = any(
            len(kids[p]) == 2
            and gt[p][1] == t - 1
            and all(gt[k][0] == t for k in kids[p])
            and any(a in kids[p] and b in kids[p] and a != b for a in g1 for b in g2)
            for p in gp
        )
        r.update(ds=ds, seq=seq, label=int(true))
    div = pd.DataFrame(rows)
    res_dir = det_dir.parents[2] / "bfs" / ds / f"{seq}_RES"
    if len(div) and (res_dir / "res_track.txt").exists():
        div["accepted"] = _accepted(div, dets, res_dir)
    if len(div):
        # A candidate refused at one call site is re-tested at the other: keep one row per triple.
        div["pair"] = [tuple(sorted(x)) for x in zip(div.d1, div.d2, strict=True)]
        div = div.drop_duplicates(["t", "parent", "pair"], keep="last").drop(columns="pair")
    if len(links):
        # A link is TRUE when both ends carry the same GT cell, or the current one is a daughter
        # born of the previous one's cell; -1 when either end holds no GT marker (not labelled).
        label = np.full(len(links), -1, dtype=np.int8)
        for k, (t, a, b) in enumerate(
            zip(links.t.to_numpy(), links.prev.to_numpy(), links.curr.to_numpy(), strict=True)
        ):
            ga, gb = m(int(t) - 1).get(int(a), set()), m(int(t)).get(int(b), set())
            if ga and gb:
                ok = any(g in gb or any(c in gb and gt[c][0] == t for c in kids[g]) for g in ga)
                label[k] = int(ok)
        links = links.assign(ds=ds, seq=seq, label=label)
    return div, links


def cmd_label(args) -> None:
    import pandas as pd

    jobs = []
    for f in sorted(Path(args.candidates).glob("*/*.jsonl")):
        ds, seq = f.parent.name, f.stem
        if not (Path(args.bench_out) / "bfs" / ds / f"{seq}_RES" / "run_config.json").exists():
            print(f"skip {ds}/{seq}: its run has not finished", file=sys.stderr)
            continue
        root = next((Path(r) for r in args.ctc_root if (Path(r) / ds / f"{seq}_GT").is_dir()), None)
        if root is None:
            print(f"skip {ds}/{seq}: no GT under {args.ctc_root}", file=sys.stderr)
            continue
        jobs.append((f, Path(args.bench_out) / "detections" / ds / seq, root / ds / f"{seq}_GT" / "TRA", ds, seq))
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(_label_sequence, jobs))
    for table, frames in ((args.table, [d for d, _ in parts]), (args.link_table, [lk for _, lk in parts])):
        frames = [f for f in frames if len(f)]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ds", "label"])
        df.to_parquet(table)
        print(df.groupby(["ds", "label"]).size().unstack(fill_value=0).to_string())


def _fit(x, y):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(random_state=0, **MODEL_PARAMS).fit(x, y)


#: Veto thresholds the selection chooses from.
THRESHOLDS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def _fit_division(div):
    """The division model, trained on the candidates the run accepted: the only ones a veto changes."""
    from bfs2.tracking.learned_scorer import DIVISION_FEATURES

    acc = div[div.accepted == 1]
    return _fit(acc[list(DIVISION_FEATURES)].to_numpy(float), acc.label.to_numpy())


def _net_gain(div, p) -> np.ndarray:
    """Per THRESHOLDS: false divisions the veto removes minus true ones it removes, over accepted candidates."""
    acc = (div.accepted == 1).to_numpy()
    y = div.label.to_numpy()[acc]
    vetoed = p[acc, None] < np.array(THRESHOLDS)[None]
    return (vetoed & (y[:, None] == 0)).sum(0) - (vetoed & (y[:, None] == 1)).sum(0)


def _lodo_probabilities(div) -> np.ndarray:
    from bfs2.tracking.learned_scorer import DIVISION_FEATURES

    p = np.full(len(div), np.nan)
    for ds in div.ds.unique():
        test = (div.ds == ds).to_numpy()
        p[test] = _fit_division(div[~test]).predict_proba(div[test][list(DIVISION_FEATURES)].to_numpy(float))[:, 1]
    return p


def _safe_threshold(div) -> float:
    """The threshold with the largest total gain, over leave-one-dataset-out predictions within ``div``,
    among those that lose on no dataset; 0 (never veto) when every threshold loses somewhere."""
    p = _lodo_probabilities(div)
    gains = np.array(
        [_net_gain(div[(div.ds == ds).to_numpy()], p[(div.ds == ds).to_numpy()]) for ds in div.ds.unique()]
    )
    safe = gains.min(axis=0) >= 0
    return float(THRESHOLDS[int(np.argmax(np.where(safe, gains.sum(axis=0), -np.inf)))]) if safe.any() else 0.0


def competitive(links):
    """Candidate links that share their row or column with another candidate: the only ones a cost change can flip."""
    return links[(links.row_n >= 2) | (links.col_n >= 2)]


#: Largest change the evaluated link model makes to a link cost (``cost + ADJUST * (1 - 2p)``).
LINK_ADJUST = 0.1


def _wrong_links(links, p, adjust: float) -> int:
    """Wrong links of the assignment re-solved per frame (cost_functions.assign_with_no_link_option) on
    the recorded candidate costs, each moved by ``adjust * (1 - 2p)`` without crossing the threshold."""
    from bfs2.tracking.cost_functions import assign_with_no_link_option

    wrong = 0
    for _, f in links.assign(p=p).groupby(["seq", "t"], sort=False):
        _, pi = np.unique(f.prev.to_numpy(), return_inverse=True)
        _, ci = np.unique(f.curr.to_numpy(), return_inverse=True)
        cost = np.full((pi.max() + 1, ci.max() + 1), 2.0)
        cost[pi, ci] = np.clip(f.cost.to_numpy() + adjust * (1 - 2 * f.p.to_numpy()), 0, np.nextafter(1.0, 0))
        lab = np.full(cost.shape, -1)
        lab[pi, ci] = f.label.to_numpy()
        r, c = assign_with_no_link_option(cost, 1.0)
        wrong += int((lab[r, c] == 0).sum())
    return wrong


def cmd_train(args) -> None:
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    from bfs2.tracking.learned_scorer import DIVISION_FEATURES, LINK_FEATURES, export_hist_gradient_boosting

    div = pd.read_parquet(args.table)
    dfeat = list(DIVISION_FEATURES)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for ds in sorted(div.ds.unique()):
        rest, test = div[div.ds != ds], div[div.ds == ds]
        # Both the model and its threshold are chosen without this dataset.
        threshold = _safe_threshold(rest)
        model = _fit_division(rest)
        spec = {"division": export_hist_gradient_boosting(model, dfeat, threshold)}
        (out / f"lodo_{ds}.json").write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8")
        p = model.predict_proba(test[dfeat].to_numpy(float))[:, 1]
        y, acc = test.label.to_numpy(), (test.accepted == 1).to_numpy()
        veto = p < threshold
        rec = {
            "ds": ds,
            "threshold": threshold,
            "candidates": len(y),
            "accepted_true": int((y[acc] == 1).sum()),
            "accepted_false": int((y[acc] == 0).sum()),
            "auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
            "auc_accepted": roc_auc_score(y[acc], p[acc]) if 0 < y[acc].sum() < acc.sum() else np.nan,
            "vetoed_false": int((veto & acc & (y == 0)).sum()),
            "vetoed_true": int((veto & acc & (y == 1)).sum()),
            "precision_before": float(y[acc].mean()) if acc.any() else np.nan,
            "precision_after": float(y[acc & ~veto].mean()) if (acc & ~veto).any() else np.nan,
        }
        report.append(rec)
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
    pd.DataFrame(report).to_csv(out / "lodo_division.csv", index=False)

    if args.link_table:
        # Near-tie links: evaluated leave-one-dataset-out, not shipped (see learned_scorer.link_candidate_observer).
        links = pd.read_parquet(args.link_table)
        links = competitive(links[links.label >= 0])
        lfeat = list(LINK_FEATURES)
        near = (links.row_gap.abs() < 3 * LINK_ADJUST) | (links.col_gap.abs() < 3 * LINK_ADJUST)
        rows = []
        for ds in sorted(links.ds.unique()):
            train = links[near & (links.ds != ds)]
            test, tnear = links[links.ds == ds], near[links.ds == ds].to_numpy()
            p = _fit(train[lfeat].to_numpy(float), train.label.to_numpy()).predict_proba(test[lfeat].to_numpy(float))[
                :, 1
            ]
            y = test.label.to_numpy()[tnear]
            two = 0 < y.sum() < len(y)
            rec = {
                "ds": ds,
                "near_tie_candidates": int(tnear.sum()),
                "auc": roc_auc_score(y, p[tnear]) if two else np.nan,
                "cost_auc": roc_auc_score(y, -test.cost.to_numpy()[tnear]) if two else np.nan,
                "wrong_links_cost": _wrong_links(test, p, 0.0),
                "wrong_links_model": _wrong_links(test, p, LINK_ADJUST),
            }
            rows.append(rec)
            print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        pd.DataFrame(rows).to_csv(out / "lodo_links.csv", index=False)

    if args.ship:
        threshold = _safe_threshold(div)
        spec = {"division": export_hist_gradient_boosting(_fit_division(div), dfeat, threshold)}
        Path(args.ship).parent.mkdir(parents=True, exist_ok=True)
        Path(args.ship).write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8")
        print(f"shipped model (threshold {threshold}) -> {args.ship} ({Path(args.ship).stat().st_size / 1024:.0f} KB)")


def main() -> None:
    argv = sys.argv[1:]
    bench_argv: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, bench_argv = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest")
    h.add_argument("--candidates", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("--candidates", required=True)
    lab.add_argument("--bench-out", required=True)
    lab.add_argument("--ctc-root", action="append", required=True)
    lab.add_argument("--table", required=True)
    lab.add_argument("--link-table", required=True)
    lab.add_argument("--workers", type=int, default=6)
    t = sub.add_parser("train")
    t.add_argument("--table", required=True)
    t.add_argument("--link-table", help="also evaluate a near-tie link model (not shipped)")
    t.add_argument("--out-dir", required=True)
    t.add_argument("--ship")
    args = ap.parse_args(argv)
    if args.cmd == "harvest":
        cmd_harvest(args, bench_argv)
    elif args.cmd == "label":
        cmd_label(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()
