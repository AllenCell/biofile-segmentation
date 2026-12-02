"""Curated-truth scorer for the lattice series (port of work/combined/g_score.py).

Identical logic to the original; the only change is where the truth comes from: the REAL / FALSE /
BEADS / SAME_ID rows and the 17 follow-up positions are read from truth/curated_checks.json
(written by freeze_truth.py) instead of literals plus two historical runs on F:. Truth rows are
matched by position (um) and time, never by track id, so any tracking output can be scored.

    python score/g_score.py [--truth truth/curated_checks.json] --out score.json name=<run> [name=<run> ...]

<run> is a run directory (searched for tracking_data.json and fiducials.csv) or a tracking_data.json.
Run it from the BFS repo root: the summary block uses bfs2.analytics.lineage_qc.
The output JSON has the original layout: {name: {summary, truth, followup, n_fiducial_rows, events}}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Import bfs2 from the BFS checkout that contains this package (not whatever the editable install points at).
_REPO = Path(__file__).resolve().parents[3]
if (_REPO / "bfs2").is_dir():
    sys.path.insert(0, str(_REPO))

HERE = Path(__file__).resolve().parent.parent
V = 0.14499219272808386
RADIUS_UM, JUMP, ZSTEP_UM = 9.5, 1.8, 10.0


def find(run, name):
    run = Path(run)
    if run.is_file():
        return run if run.name == name else next(run.parent.rglob(name), None)
    return next(run.rglob(name), None)


def load(run):
    raw = json.loads(find(run, "tracking_data.json").read_text())["tracks"]
    return {int(t): sorted(v, key=lambda d: int(d["timepoint"])) for t, v in raw.items() if v}


def load_truth(path=None):
    t = json.loads(Path(path or HERE / "truth" / "curated_checks.json").read_text())

    def vox(c):
        return np.asarray(c, float) * V

    return dict(
        REAL=[(n, lo, hi, vox(c)) for n, lo, hi, c in t["real"]],
        FALSE=[(n, lo, hi, vox(c)) for n, lo, hi, c in t["false"]],
        BEADS=[(n, tp, vox(c)) for n, tp, c in t["beads"]],
        SAME_ID=[(n, a, b, vox(c)) for n, a, b, c in t["same_id"]],
        FOLLOWUP=t["followup"],
    )


def kids(tr, t):
    return sorted({int(k) for d in tr[t] for k in (d.get("children_ids") or []) if k})


def c_um(d):
    return np.asarray(d["centroid"], float) * V


def index_by_tp(tr):
    by = {}
    for t, v in tr.items():
        for d in v:
            by.setdefault(int(d["timepoint"]), []).append((t, c_um(d), d))
    return by


def near(by, tp, c, r):
    best = (1e9, None)
    for t, cc, _d in by.get(tp, []):
        dd = float(np.linalg.norm(cc - c))
        if dd < best[0]:
            best = (dd, t)
    return best[1] if best[0] <= r else None


def div_events(tr):
    out = []
    for t in tr:
        ks = [k for k in kids(tr, t) if k in tr]
        if len(ks) < 2:
            continue
        b = min(int(tr[k][0]["timepoint"]) for k in ks)
        prev = [d for d in tr[t] if int(d["timepoint"]) < b]
        pd_ = prev[-1] if prev else tr[t][-1]
        pv = float(pd_.get("volume_um3") or 0)
        dsum = sum(float(tr[k][0].get("volume_um3") or 0) for k in ks)
        out.append(
            dict(
                b=b,
                parent=t,
                pc=c_um(pd_),
                cc=[c_um(tr[k][0]) for k in ks],
                kids=ks,
                ratio=dsum / pv if pv else float("nan"),
                pvol=pv,
                kvol=[round(float(tr[k][0].get("volume_um3") or 0)) for k in ks],
            )
        )
    return out


def event_near(evs, lo, hi, c, r=8.0):
    for e in evs:
        if lo <= e["b"] <= hi:
            if np.linalg.norm(e["pc"] - c) <= r or any(np.linalg.norm(x - c) <= r for x in e["cc"]):
                return e
    return None


def summary(tr, first_tp=100):
    from bfs2.analytics import lineage_qc

    ids = set(tr)
    spans = {t: (int(v[0]["timepoint"]), int(v[-1]["timepoint"])) for t, v in tr.items()}
    fv = {t: float(v[0].get("volume_um3") or 0) for t, v in tr.items()}
    lv = {t: float(v[-1].get("volume_um3") or 0) for t, v in tr.items()}
    graph = {}
    for t, _v in tr.items():
        for k in kids(tr, t):
            graph.setdefault(k, []).append(t)
    links = lineage_qc.find_continuation_links(graph, spans, fv, lv)
    chains = lineage_qc.collapse_continuation_chains(links)
    evs = div_events(tr)
    cons = sum(1 for e in evs if not (0.85 <= e["ratio"] <= 1.15))
    cons_wide = sum(1 for e in evs if not (0.6 <= e["ratio"] <= 1.25))
    gate, gate_ex = 0, []
    lim = RADIUS_UM * JUMP
    for t, v in tr.items():
        pairs = list(zip(v[:-1], v[1:]))
        for k in kids(tr, t):
            if k in tr:
                pairs.append((v[-1], tr[k][0]))
        for a, b in pairs:
            dc = c_um(b) - c_um(a)
            if np.linalg.norm(dc) > lim or abs(dc[0]) > ZSTEP_UM:
                gate += 1
                gate_ex.append((int(b["timepoint"]), t, round(float(np.linalg.norm(dc)), 1), round(float(dc[0]), 1)))
    dangling = sum(1 for t in tr for k in kids(tr, t) if k not in ids)
    parentless = sum(1 for v in tr.values() if int(v[0]["timepoint"]) > first_tp and not v[0].get("parent_id"))
    lens = [len(v) for v in tr.values()]
    return dict(
        tracks=len(tr),
        detections=sum(lens),
        divisions=len(evs),
        len200=sum(1 for n in lens if n >= 200),
        le10=sum(1 for n in lens if n <= 10),
        parentless_born=parentless,
        dangling=dangling,
        continuation_links=len(links),
        continuation_chains=len(chains),
        multi_relabel_chains=sum(1 for c in chains if c.n_links >= 2),
        conservation_viol_085_115=cons,
        conservation_viol_060_125=cons_wide,
        gate_violations=gate,
        gate_examples=sorted(gate_ex)[:30],
    )


def truth(tr, evs, fid, T):
    by = index_by_tp(tr)
    res = {}
    for name, lo, hi, c in T["REAL"]:
        e = event_near(evs, lo, hi, c)
        res[name] = ("FOUND", e["b"], e["parent"], e["kids"], round(e["ratio"], 2)) if e else ("MISSED",)
    for name, lo, hi, c in T["FALSE"]:
        e = event_near(evs, lo, hi, c, r=6.0)
        res[name] = ("FALSE_DIV_PRESENT", e["b"], e["parent"], e["kids"], round(e["ratio"], 2)) if e else ("ok_absent",)
    for name, tp, c in T["BEADS"]:
        t = near(by, tp, c, 3.0)
        fidhit = any(abs(int(r[1]) - tp) == 0 and np.linalg.norm(np.asarray(r[4:7], float) * V - c) <= 3.0 for r in fid)
        res[name] = ("TRACKED" if t is not None else "removed", t, len(tr[t]) if t else 0, "fiducial" if fidhit else "")
    for name, a, b, c in T["SAME_ID"]:
        ta, tb = near(by, a, c, 6.0), near(by, b, c, 6.0)
        res[name] = ("same_id" if ta is not None and ta == tb else "RELABEL", ta, tb)
    return res


def followup_checks(tr, T):
    by = index_by_tp(tr)
    out = {}
    for chk in T["FOLLOWUP"]:
        if chk["kind"] == "same":
            x = near(by, chk["a"], np.asarray(chk["pos_a_um"]), chk["r"])
            y = near(by, chk["b"], np.asarray(chk["pos_b_um"]), chk["r"])
            out[chk["label"]] = ("OK" if x is not None and x == y else "NO", x, y)
        else:
            p = near(by, chk["tp"] - 1, np.asarray(chk["pos_um"]), 4.0)
            ks = kids(tr, p) if p is not None else []
            out[chk["label"]] = ("OK" if (len(ks) >= 2) == chk["want"] else "NO", p, ks)
    return out


def score_run(run, T, fiducials=None, with_summary=True):
    tr = load(run)
    evs = div_events(tr)
    fp = Path(fiducials) if fiducials else find(run, "fiducials.csv")
    fid = [ln.split(",") for ln in fp.read_text().splitlines()[1:]] if fp else []
    return dict(
        summary=summary(tr) if with_summary else None,
        truth=truth(tr, evs, fid, T),
        followup=followup_checks(tr, T),
        n_fiducial_rows=len(fid),
        events=[
            (
                e["b"],
                e["parent"],
                e["kids"],
                [round(float(x), 1) for x in e["pc"]],
                round(e["ratio"], 2),
                round(e["pvol"]),
                e["kvol"],
            )
            for e in evs
        ],
    )


def headline(r, T):
    t = r["truth"]
    real = [k for k, *_ in T["REAL"]]
    return dict(
        real_found=sum(t[k][0] == "FOUND" for k in real),
        real_total=len(real),
        false_present=sum(t[k][0] != "ok_absent" for k, *_ in T["FALSE"]),
        false_total=len(T["FALSE"]),
        beads_tracked=sum(t[k][0] == "TRACKED" for k, *_ in T["BEADS"]),
        beads_total=len(T["BEADS"]),
        relabels=sum(t[k][0] == "RELABEL" for k, *_ in T["SAME_ID"]),
        same_id_total=len(T["SAME_ID"]),
        followup_ok=sum(v[0] == "OK" for v in r["followup"].values()),
        followup_total=len(r["followup"]),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+", help="name=run_dir_or_tracking_json")
    ap.add_argument("--truth", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    T = load_truth(a.truth)
    report = {}
    for arm in a.arms:
        name, run = arm.split("=", 1)
        report[name] = score_run(run, T)
    a.out.write_text(json.dumps(report, indent=1, default=str))
    for name, r in report.items():
        s = r["summary"]
        print(f"== {name}: " + " ".join(f"{k}={v}" for k, v in s.items() if k != "gate_examples"))
        h = headline(r, T)
        print(
            f"   real divisions found {h['real_found']}/{h['real_total']}; "
            f"false divisions present {h['false_present']}/{h['false_total']}; "
            f"beads tracked {h['beads_tracked']}/{h['beads_total']}; relabels {h['relabels']}/{h['same_id_total']}; "
            f"followup OK {h['followup_ok']}/{h['followup_total']}"
        )
    names = list(report)
    for other in names[1:]:
        base = names[0]
        print(f"\n-- truth rows differing {base} vs {other}:")
        for part in ("truth", "followup"):
            for k in report[base][part]:
                x, y = report[base][part][k], report[other][part][k]
                if x[0] != y[0]:
                    print(f"   {k:50} {base}: {x}   {other}: {y}")


if __name__ == "__main__":
    main()
