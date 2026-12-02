"""Full py-ctcmetrics 1.3.3 evaluation against the PARTIAL GT (port of work/lathoct/ctc_partial_eval.py).

This is the independent cross-check behind the archived HOCT 24/39 (partial_ctc_metrics.json in
the figure bundle). Only metrics that stay valid when the GT covers a subset of cells are kept:
AOGM_FN/NS/EA/EC/ED and division recall tp_div(i)/(tp_div(i)+fn_div(i)), i = 0..3. TRA, DET, LNK,
BC, CT, TF, CCA, BIO and CLB are NOT valid on a partial GT and are omitted.

Full-volume scoring of 702x970x1014 frames is slow (hours, ~21 GB); compact both sides first with
compact_ctc.py (exact for these metrics):

    python score/compact_ctc.py <gt> <RES> <compact>/GT <compact>/RES
    python score/ctc_partial_eval.py --out metrics.json hoct=<compact>/RES:<compact>/GT

partial_ctc_eval.py gives the same division recall in minutes and is what compute_fig5_numbers.py reads.
"""

import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+", help="name=<RES dir>:<GT seq dir>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gt-vertices", type=int, default=123)
    ap.add_argument("--n-gt-edges", type=int, default=81)
    a = ap.parse_args()
    from ctc_metrics import evaluate_sequence

    out = {}
    for arm in a.arms:
        name, dirs = arm.split("=", 1)
        res, gt = dirs.split(":", 1)
        r = evaluate_sequence(res, gt, metrics=["Valid", "TRA", "BC(3)"], threads=1)
        keep = {k: r.get(k) for k in ("Valid", "AOGM_FN", "AOGM_NS", "AOGM_EA", "AOGM_EC", "AOGM_ED", "gt_divisions")}
        keep["gt_vertices"], keep["gt_edges"] = a.n_gt_vertices, a.n_gt_edges
        for i in range(4):
            tp, fn = r.get(f"tp_div({i})"), r.get(f"fn_div({i})")
            keep[f"tp_div({i})"], keep[f"fn_div({i})"] = tp, fn
            keep[f"div_recall({i})"] = round(tp / (tp + fn), 3) if tp is not None and (tp + fn) else None
        out[name] = {k: (int(v) if hasattr(v, "item") and float(v).is_integer() else v) for k, v in keep.items()}
        print("ARM", name, json.dumps(out[name], default=float), flush=True)
        with open(a.out, "w") as fh:
            json.dump(
                dict(note="PARTIAL GT: only metrics valid on partial GT are reported.", arms=out),
                fh,
                indent=1,
                default=float,
            )


if __name__ == "__main__":
    main()
