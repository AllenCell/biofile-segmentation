"""Compute every number Figure 5 (lattice, v33) prints, for one BFS output and one HOCT output.

Two modes (both by default):

  figure  Faithful port of the bfs-paper-figures v33 build. The review must be in the run's own
          track-ID namespace: the published review for the reviewed run, or map_review.py output
          for a run whose ids differ. Every validation the figure performs raises on a mismatch
          (an unreviewed division, a reviewed case that no longer exists, ...).
  frozen  Scores the run against the FROZEN joint reference (truth/joint_reference_windows.csv:
          106 confirmed events + 89 reviewed non-division windows) and the frozen apoptosis
          events (truth/apoptosis_events.csv). Needs the (mapped) review only for the noncell
          exclusions of A/D/F. Never raises on a new prediction: predictions that fall in no
          reviewed window, and later parentless starts nobody reviewed, are written to
          needs_review_*.csv instead. This is the mode for a re-segmented / re-tracked run.

    python compute_fig5_numbers.py --arm published \
        --bfs-run /mnt/d/BFS_tracking_figure/exp/pr777_lattice \
        --hoct-run /mnt/d/BFS_tracking_figure/lattice_hoct/beadfilt/hoct \
        --bfs-partial-ctc out/partial_bfs --hoct-partial-ctc out/partial_hoct \
        --out-dir out/published

Run from the BFS repo root (g_score's summary imports bfs2.analytics.lineage_qc). CPU only.
Writes <out-dir>/fig5_numbers.csv (arm, mode, panel, tracker, quantity, value), tables/, inputs.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "score"))

# Import bfs2 from the BFS checkout that contains this package (not whatever the editable install points at).
_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "bfs2").is_dir():
    sys.path.insert(0, str(_REPO))
import fig5_lib as L  # noqa: E402
import g_score  # noqa: E402

READ = []


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(path):
    path = Path(path)
    READ.append(dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size))
    return path


def tracking_json(run):
    run = Path(run)
    return record(run if run.is_file() else next(run.rglob("tracking_data.json")))


def read_csv(path):
    return pd.read_csv(record(path), dtype=str, keep_default_na=False)


def partial_scores(folder, official_json=None, arm=None):
    """Strict CTC division recall (39 events) from partial_ctc_eval.py output, else an official json."""
    if folder and (Path(folder) / "marker_overlaps.csv").exists():
        folder = Path(folder)
        scores, _ = L.division_scores(
            pd.read_csv(record(folder / "marker_overlaps.csv")),
            np.loadtxt(record(folder / "reference_lineage.txt"), dtype=int),
            np.loadtxt(record(folder / "prediction_lineage.txt"), dtype=int),
        )
        row = scores.iloc[0]
        return int(row.passed), int(row.total), f"marker overlaps {folder}"
    if official_json:
        m = json.loads(record(official_json).read_text())["arms"][arm]
        return int(m["tp_div(0)"]), int(m["gt_divisions"]), f"py-ctcmetrics {official_json}:{arm}"
    return None


class Numbers:
    def __init__(self, arm):
        self.arm, self.rows = arm, []

    def add(self, mode, panel, tracker, quantity, value):
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        self.rows.append(dict(arm=self.arm, mode=mode, panel=panel, tracker=tracker, quantity=quantity, value=value))


def common(a, T, N):
    """Inputs and the mode-independent numbers (original curated checks, 39-event comparisons)."""
    runs = {
        "BFS": json.loads(tracking_json(a.bfs_run).read_text()),
        "HOCT": json.loads(tracking_json(a.hoct_run).read_text()),
    }
    fid_path = Path(a.bfs_fiducials) if a.bfs_fiducials else next(Path(a.bfs_run).rglob("fiducials.csv"))
    fiducials = set(pd.read_csv(record(fid_path)).track_id.astype(int))
    interval = float(json.loads(record(a.truth / "acquisition_params.json").read_text())["frame_interval_min"])
    scorer = record(a.truth / "g_score_source.txt").read_text()
    record(a.truth / "curated_checks.json")
    scores = {
        "BFS": g_score.score_run(a.bfs_run, T, fiducials=fid_path),
        "HOCT": g_score.score_run(a.hoct_run, T, fiducials=None),
    }
    checks0 = L.original_checks(scores, scorer)
    for r in checks0.itertuples():
        N.add("common", "original", r.tracker, f"{r.check} passed", r.passed)
        N.add("common", "original", r.tracker, f"{r.check} total", r.total)
    for tracker in ("BFS", "HOCT"):
        h = g_score.headline(scores[tracker], T)
        for k in ("beads_tracked", "relabels"):
            N.add("common", "original", tracker, k, h[k])
        s = scores[tracker]["summary"]
        for k in ("tracks", "detections", "divisions", "parentless_born", "gate_violations"):
            N.add("common", "summary", tracker, k, s[k])
    # 39-event partial reference: strict CTC marker matching and the event-window rule.
    events = json.loads(record(a.truth / "partial_ctc" / "events.json").read_text())["events"]
    for tracker, folder, official in (
        ("BFS", a.bfs_partial_ctc, None),
        ("HOCT", a.hoct_partial_ctc, a.hoct_partial_official),
    ):
        got = partial_scores(folder, official, "hoct")
        if got:
            N.add("common", "C-legend", tracker, "39-event CTC strict division recall passed", got[0])
            N.add("common", "C-legend", tracker, "39-event CTC strict division recall total", got[1])
        excl = fiducials if tracker == "BFS" else set()
        result, _ = L.event_window_recall(runs[tracker], events, excl, strict=False)
        N.add("common", "C-legend", tracker, "39-event event-window recall passed", result["passed"])
        N.add("common", "C-legend", tracker, "39-event event-window recall total", result["total"])
    return runs, fiducials, interval, scorer, scores, checks0, events


def census_numbers(N, mode, runs, bfs_excluded, hoct_excluded, interval, positive_births, apoptosis_absent):
    census, acc = L.derive_census(runs["BFS"], bfs_excluded, interval)
    hc, ha = L.derive_census(runs["HOCT"], hoct_excluded, interval)
    if not census.timepoint.equals(hc.timepoint):
        raise ValueError("BFS and HOCT must cover identical evaluated frames")
    census["hoct_tracked_cells"] = hc.tracked_cells
    for name in (
        "cumulative_predicted_divisions",
        "cumulative_track_ids",
        "cumulative_later_parentless_starts",
        "cumulative_ends_without_children",
    ):
        census["hoct_" + name] = hc[name]
    census["cumulative_confirmed_real_divisions"] = census.timepoint.map(lambda t: sum(b <= t for b in positive_births))
    initial = int(census.tracked_cells.iloc[0])
    census["division_only_cell_budget"] = initial + census.cumulative_confirmed_real_divisions
    census["division_only_track_id_budget"] = initial + 2 * census.cumulative_confirmed_real_divisions
    census["cumulative_confirmed_apoptosis"] = census.timepoint.map(lambda t: sum(a <= t for a in apoptosis_absent))
    census["viable_cell_budget"] = census.division_only_cell_budget - census.cumulative_confirmed_apoptosis
    balance = L.population_balance(census)
    last = census.iloc[-1]
    N.add(mode, "A", "budget", "N0 starting cells", initial)
    N.add(mode, "A", "budget", "D(t_f) confirmed divisions", int(last.cumulative_confirmed_real_divisions))
    N.add(mode, "A", "budget", "A(t_f) confirmed apoptotic cells", int(last.cumulative_confirmed_apoptosis))
    N.add(mode, "A", "budget", "expected IDs N0+2D", int(last.division_only_track_id_budget))
    N.add(mode, "A", "budget", "expected cells N0+D", int(last.division_only_cell_budget))
    N.add(mode, "A", "budget", "expected viable cells N0+D-A", int(last.viable_cell_budget))
    for tracker, cells, idcol in (
        ("BFS", "tracked_cells", "cumulative_track_ids"),
        ("HOCT", "hoct_tracked_cells", "hoct_cumulative_track_ids"),
    ):
        final = int(last[cells])
        N.add(mode, "A", tracker, "final cumulative IDs", int(last[idcol]))
        N.add(mode, "A", tracker, "final cells", final)
        N.add(
            mode,
            "A",
            tracker,
            "difference vs viable budget (%)",
            100 * (final - int(last.viable_cell_budget)) / int(last.viable_cell_budget),
        )
    for tracker, frame in (("BFS", acc), ("HOCT", ha)):
        for r in frame.itertuples():
            N.add(mode, "D", tracker, f"origin {r.origin}", r.track_identifiers)
    N.add(mode, "D", "expected", "origin initial", initial)
    N.add(mode, "D", "expected", "origin division_daughters", 2 * int(last.cumulative_confirmed_real_divisions))
    for r in balance.itertuples():
        for k in (
            "initial_cells",
            "predicted_divisions",
            "later_starts_without_parent",
            "ends_without_children",
            "final_cells",
        ):
            N.add(mode, "F", r.tracker, k, getattr(r, k))
    return census, pd.concat([acc.assign(tracker="BFS"), ha.assign(tracker="HOCT")]), balance


def metric_numbers(N, mode, checks, recall, metrics, runs):
    for r in checks.itertuples():
        N.add(mode, "B", r.tracker, f"{r.check} passed", r.passed)
        N.add(mode, "B", r.tracker, f"{r.check} total", r.total)
    for r in recall.itertuples():
        N.add(mode, "C", r.tracker, "matched confirmed events", r.passed)
        N.add(mode, "C", r.tracker, "confirmed events", r.total)
        N.add(mode, "C", r.tracker, "recall (%)", r.percent)
    for tracker, raw in runs.items():
        N.add(mode, "C", tracker, "recorded binary division calls", len(L.binary_predictions(raw)))
    for r in metrics.itertuples():
        for k in (
            "true_positive_checks",
            "false_negative_checks",
            "false_positive_checks",
            "true_negative_checks",
            "precision",
            "recall",
            "f1",
        ):
            N.add(mode, "E", r.tracker, k, getattr(r, k))


def figure_mode(a, N, base, tables):
    runs, fiducials, interval, scorer, scores, checks0, events = base
    rv = a.review
    reviewed, division_audit, warnings = L.validate_completed_review(
        read_csv(rv / "bfs" / "annotations.csv"),
        read_csv(rv / "bfs" / "template.csv"),
        read_csv(rv / "bfs" / "coverage_audit.csv"),
        runs["BFS"],
    )
    exclusions = L.bfs_noncell_exclusions(reviewed, runs["BFS"])
    # The figure's two cross-checks of prior (non-queue) confirmations.
    curated = set(division_audit.loc[division_audit.evidence == "already_scored_curated_event", "case_id"])
    if curated != L.found_event_names(scores["BFS"], scorer):
        raise ValueError("Prior division confirmations disagree with scored event identities")
    reference_names = set(division_audit.loc[division_audit.evidence == "already_annotated_reference_event", "case_id"])
    _, m39 = L.event_window_recall(runs["BFS"], events)
    matched_parents = set(m39.loc[m39.matched, "prediction_parent"].astype(int))
    for name in reference_names:
        if int(name.split(":parent")[1].split(":")[0]) not in matched_parents:
            raise ValueError("Additional prior confirmation lacks a matching annotated reference event")
    excluded = set(exclusions.track_id.astype(int))
    if excluded & fiducials:
        raise ValueError("New exclusion overlaps the existing fiducial filter")
    # HOCT reviews.
    hoct_reviewed = L.validate_hoct_review(
        read_csv(rv / "hoct" / "annotations.csv"), read_csv(rv / "hoct" / "template.csv"), runs["HOCT"]
    )
    remaining, remaining_template = (
        read_csv(rv / "remaining" / "annotations.csv"),
        read_csv(rv / "remaining" / "template.csv"),
    )
    terminals = L.validate_remaining(remaining, remaining_template, runs)
    added = L.validate_hoct_review(
        remaining[remaining.tracker.eq("HOCT")], remaining_template[remaining_template.tracker.eq("HOCT")], runs["HOCT"]
    )
    if set(added.case_id) & set(hoct_reviewed.case_id):
        raise ValueError("Remaining HOCT link reviews overlap earlier completed cases")
    hoct_reviewed = pd.concat([hoct_reviewed, added], ignore_index=True)
    prior = read_csv(rv / "hoct" / "prior_hoct_annotations.csv")
    prior_template = read_csv(rv / "hoct" / "prior_hoct_template.csv")
    prior = prior[prior.verdict.ne("")]
    prior = L.validate_hoct_review(prior, prior_template[prior_template.case_id.isin(prior.case_id)], runs["HOCT"])
    if set(prior.case_id) & set(hoct_reviewed.case_id):
        raise ValueError("Prior and remaining HOCT review cases overlap")
    all_hoct = pd.concat([prior, hoct_reviewed], ignore_index=True)
    literals = L.literal_negative_windows(scorer)
    positive, negative = L.joint_events(runs, division_audit, hoct_reviewed, literals)
    followup = {
        t: (int(r.passed), int(r.total))
        for t, r in checks0[checks0.check.eq("Tracking follow-up checks")].set_index("tracker").iterrows()
    }
    checks, matches, recall, metrics = L.score_windows(runs, positive, negative, followup, strict=True)
    dedup = read_csv(rv / "hoct" / "deduplication.csv")
    hoct_excl = L.hoct_noncell_candidates(all_hoct, dedup, runs["HOCT"])
    # HOCT prediction audit: every binary prediction must be explicitly reviewed or window-matched.
    coverage = read_csv(rv / "bfs" / "coverage_audit.csv")
    hoct_cov = coverage[coverage.tracker.eq("HOCT") & coverage.case_type.eq("division_candidate")]
    scored = matches[matches.tracker.eq("HOCT") & matches.matched].set_index("prediction_parent")
    explicit = all_hoct.set_index("case_id")
    audit = []
    for row in hoct_cov.itertuples():
        parent = int(row.case_id.split(":parent")[1].split(":")[0])
        if row.case_id in explicit.index:
            outcome = (
                "confirmed_event" if explicit.loc[row.case_id].effective_verdict == "good" else "author_rejected_event"
            )
        elif parent in scored.index:
            outcome = (
                "matched_confirmed_event"
                if scored.loc[parent].reference_class == "real_division"
                else "matched_reviewed_non_division"
            )
        else:
            outcome = "link_outcome_not_certified"
        audit.append(dict(case_id=row.case_id, prediction_parent=parent, outcome=outcome))
    audit = pd.DataFrame(audit)
    if len(audit) != len(L.binary_predictions(runs["HOCT"])) or not audit.case_id.is_unique:
        raise ValueError("HOCT audit must cover every archived binary prediction")
    if audit.outcome.eq("link_outcome_not_certified").any():
        raise ValueError("Final HOCT division audit has unresolved predictions")
    for tracker, total in (("BFS", len(division_audit)), ("HOCT", len(audit))):
        r = metrics[metrics.tracker.eq(tracker)].iloc[0]
        if int(r.true_positive_checks + r.false_positive_checks) != total:
            raise ValueError("Complete-prediction precision does not reconcile with archived divisions")
    roots = all_hoct[all_hoct.case_type.eq("new_id_without_parent")]
    shared_roots = dedup[
        dedup.disposition.eq("already_biologically_reviewed_in_BFS") & dedup.case_id.str.contains(":unlinked")
    ]
    expected_roots = set(
        coverage.loc[coverage.tracker.eq("HOCT") & coverage.case_type.eq("new_id_without_parent"), "case_id"]
    )
    if set(roots.case_id) | set(shared_roots.case_id) != expected_roots:
        raise ValueError("HOCT review does not cover all parentless-start biological cases")
    apoptosis = terminals[terminals.distinct_confirmed_apoptosis]
    applied = set(hoct_excl.loc[hoct_excl.applied, "track_id"].astype(int))
    census, acc, balance = census_numbers(
        N,
        "figure",
        runs,
        fiducials | excluded,
        applied,
        interval,
        [e["t"] + 1 for e in positive],
        list(apoptosis.absent_from_timepoint.astype(int)),
    )
    metric_numbers(N, "figure", checks, recall, metrics, runs)
    N.add("figure", "A", "BFS", "tracker output IDs", len(runs["BFS"]["tracks"]))
    N.add("figure", "A", "BFS", "fiducial IDs excluded", len(fiducials))
    N.add("figure", "A", "BFS", "reviewed noncell IDs excluded", len(excluded))
    for cls in ("bead", "apoptotic_debris"):
        N.add("figure", "A", "BFS", f"reviewed noncell excluded: {cls}", int(exclusions.annotation_class.eq(cls).sum()))
        N.add(
            "figure",
            "A",
            "HOCT",
            f"reviewed noncell excluded: {cls}",
            int(hoct_excl[hoct_excl.applied].annotation_class.eq(cls).sum()),
        )
    N.add("figure", "A", "HOCT", "tracker output IDs", len(runs["HOCT"]["tracks"]))
    N.add("figure", "A", "HOCT", "reviewed noncell IDs excluded", len(applied))
    N.add("figure", "A", "HOCT", "noncell candidates retained (descendants/mixed)", int((~hoct_excl.applied).sum()))
    N.add("figure", "C", "BFS", "author-rejected recorded calls", int((~division_audit.confirmed_real_division).sum()))
    for k, v in audit.outcome.value_counts().items():
        N.add("figure", "E", "HOCT", f"prediction audit: {k}", v)
    tables.update(
        figure_joint_reference_windows=L.windows_frame(positive, negative),
        figure_event_matches=matches,
        figure_curated_checks=checks,
        figure_review_metrics=metrics,
        figure_census=census,
        figure_track_accounting=acc,
        figure_population_balance=balance,
        figure_bfs_division_audit=division_audit,
        figure_bfs_noncell_exclusions=exclusions,
        figure_hoct_noncell_exclusions=hoct_excl,
        figure_hoct_division_audit=audit,
        figure_terminal_outcomes=terminals,
        figure_review_field_warnings=warnings,
    )
    if a.write_frozen_truth:
        L.windows_frame(positive, negative).to_csv(a.truth / "joint_reference_windows.csv", index=False)
        apoptosis[
            ["case_id", "track_ids", "annotation_class", "last_observed_timepoint", "absent_from_timepoint", "notes"]
        ].rename(columns={"case_id": "reviewed_case_id", "track_ids": "reviewed_track_id"}).to_csv(
            a.truth / "apoptosis_events.csv", index=False
        )
        print(
            f"froze {len(positive)} positive / {len(negative)} negative windows and {len(apoptosis)} apoptosis events into {a.truth}"
        )


def frozen_mode(a, N, base, tables):
    runs, fiducials, interval, scorer, scores, checks0, events = base
    rv = a.review
    positive, negative = L.windows_from_frame(read_csv(a.truth / "joint_reference_windows.csv"))
    followup = {
        t: (int(r.passed), int(r.total))
        for t, r in checks0[checks0.check.eq("Tracking follow-up checks")].set_index("tracker").iterrows()
    }
    checks, matches, recall, metrics = L.score_windows(runs, positive, negative, followup, strict=False)
    metric_numbers(N, "frozen", checks, recall, metrics, runs)
    needs = []
    for tracker, raw in runs.items():
        m = matches[matches.tracker.eq(tracker)]
        covered = set(m.loc[m.matched, "prediction_parent"].astype(int))
        for case_id, parent, _born, _kids in L.binary_predictions(raw):
            if parent not in covered:
                needs.append(
                    dict(
                        tracker=tracker,
                        case_type="division_candidate",
                        case_id=case_id,
                        reason="prediction in no reviewed window",
                    )
                )
        for r in m[m.ambiguous | m.prediction_reused].itertuples():
            needs.append(
                dict(
                    tracker=tracker,
                    case_type="reference_window",
                    case_id=r.case_id,
                    reason="ambiguous or reused window match",
                )
            )
        n_unrev = sum(1 for n in needs if n["tracker"] == tracker and n["case_type"] == "division_candidate")
        N.add("frozen", "E", tracker, "predictions in no reviewed window (need review)", n_unrev)
    # Noncell exclusions from the (mapped) review: explicit bad bead/debris later starts only.
    bfs_ann = read_csv(rv / "bfs" / "annotations.csv")
    reviewed_starts = set(
        bfs_ann.loc[bfs_ann.case_type.eq("new_id_without_parent"), "track_ids"].map(lambda s: L.ids(s)[0])
    )
    excluded, excluded_class = set(), {}
    for r in bfs_ann.itertuples():
        if (
            r.case_type == "new_id_without_parent"
            and r.verdict.strip().lower() == "bad"
            and r.annotation_class.strip() in L.NONCELL
        ):
            tid = L.ids(r.track_ids)[0]
            recs = runs["BFS"]["tracks"].get(str(tid))
            if (
                not recs
                or min(int(x["timepoint"]) for x in recs) != int(r.timepoint)
                or any(x.get("children_ids") for x in recs)
            ):
                needs.append(
                    dict(
                        tracker="BFS",
                        case_type="new_id_without_parent",
                        case_id=r.case_id,
                        reason="reviewed noncell no longer a childless later start",
                    )
                )
                continue
            excluded.add(tid)
            excluded_class[tid] = r.annotation_class.strip()
    first = min(int(d["timepoint"]) for v in runs["BFS"]["tracks"].values() for d in v)
    for tid, recs in runs["BFS"]["tracks"].items():
        recs = sorted(recs, key=lambda d: int(d["timepoint"]))
        if int(tid) in fiducials or not recs or int(recs[0]["timepoint"]) == first or recs[0].get("parent_id"):
            continue
        if int(tid) not in reviewed_starts:
            needs.append(
                dict(
                    tracker="BFS",
                    case_type="new_id_without_parent",
                    case_id=f"T{recs[0]['timepoint']}:unlinked{tid}",
                    reason="later parentless start not reviewed",
                )
            )
    hoct_excluded = set()
    hoct_frames = [read_csv(rv / "hoct" / n) for n in ("annotations.csv", "prior_hoct_annotations.csv")]
    rem = read_csv(rv / "remaining" / "annotations.csv")
    hoct_frames.append(rem[rem.tracker.eq("HOCT")])
    hrev = pd.concat(hoct_frames, ignore_index=True)
    hrev = hrev[hrev.verdict.ne("")].assign(
        effective_class=lambda d: d.annotation_class.str.strip(), effective_verdict=lambda d: d.verdict.str.lower()
    )
    hrev = hrev[hrev.track_ids.map(lambda s: str(L.ids(s)[0]) in runs["HOCT"]["tracks"])]
    hexcl = L.hoct_noncell_candidates(
        hrev.drop_duplicates("case_id"), read_csv(rv / "hoct" / "deduplication.csv"), runs["HOCT"]
    )
    hoct_excluded = set(hexcl.loc[hexcl.applied, "track_id"].astype(int))
    apop = read_csv(a.truth / "apoptosis_events.csv")
    census, acc, balance = census_numbers(
        N,
        "frozen",
        runs,
        fiducials | excluded,
        hoct_excluded,
        interval,
        [e["t"] + 1 for e in positive],
        list(apop.absent_from_timepoint.astype(int)),
    )
    # Terminal (apoptosis) cases: does the mapped track still end where the reviewer saw it end?
    for r in rem[rem.tracker.eq("BFS")].itertuples():
        recs = runs["BFS"]["tracks"].get(str(L.ids(r.track_ids)[0]))
        if (
            not recs
            or max(int(x["timepoint"]) for x in recs) != int(float(r.timepoint))
            or any(x.get("children_ids") for x in recs)
        ):
            needs.append(
                dict(
                    tracker="BFS",
                    case_type="terminal_track",
                    case_id=r.case_id,
                    reason="reviewed terminal no longer ends there",
                )
            )
    N.add("frozen", "A", "BFS", "tracker output IDs", len(runs["BFS"]["tracks"]))
    N.add("frozen", "A", "BFS", "fiducial IDs excluded", len(fiducials))
    N.add("frozen", "A", "BFS", "reviewed noncell IDs excluded", len(excluded))
    N.add("frozen", "A", "HOCT", "tracker output IDs", len(runs["HOCT"]["tracks"]))
    N.add("frozen", "A", "HOCT", "reviewed noncell IDs excluded", len(hoct_excluded))
    for cls in ("bead", "apoptotic_debris"):
        N.add("frozen", "A", "BFS", f"reviewed noncell excluded: {cls}", sum(c == cls for c in excluded_class.values()))
        N.add(
            "frozen",
            "A",
            "HOCT",
            f"reviewed noncell excluded: {cls}",
            int(hexcl[hexcl.applied].annotation_class.eq(cls).sum()),
        )
    N.add("frozen", "A", "HOCT", "noncell candidates retained (descendants/mixed)", int((~hexcl.applied).sum()))
    # Prediction outcomes by the window that claimed them (HOCT: prefix = window from the HOCT author review).
    for tracker in ("BFS", "HOCT"):
        m = matches[matches.tracker.eq(tracker) & matches.matched]
        own = m.case_id.str.startswith("HOCT:")
        pos = m.reference_class.eq("real_division")
        outcome = {
            "confirmed_event": int((pos & own).sum()),
            "matched_confirmed_event": int((pos & ~own).sum()),
            "author_rejected_event": int((~pos & own).sum()),
            "matched_reviewed_non_division": int((~pos & ~own).sum()),
        }
        if tracker == "HOCT":
            for k, v in outcome.items():
                N.add("frozen", "E", tracker, f"prediction audit: {k}", v)
        else:
            N.add("frozen", "C", tracker, "author-rejected recorded calls", int((~pos).sum()))
    # Cases map_review.py could not transfer (e.g. a reviewed noncell whose track no longer exists).
    for f in sorted((rv / "map_report").glob("needs_review_*.csv")) if (rv / "map_report").exists() else []:
        for r in read_csv(f).to_dict("records"):
            needs.append(
                dict(
                    tracker=r["tracker"],
                    case_type=r["case_type"],
                    case_id=r["case_id"],
                    reason="map_review: " + r["reason"],
                )
            )
    needs = pd.DataFrame(needs, columns=["tracker", "case_type", "case_id", "reason"]).drop_duplicates(
        ["tracker", "case_id"]
    )
    for tracker in ("BFS", "HOCT"):
        N.add("frozen", "review", tracker, "cases needing human review", int(needs.tracker.eq(tracker).sum()))
    tables.update(
        frozen_event_matches=matches,
        frozen_curated_checks=checks,
        frozen_review_metrics=metrics,
        frozen_census=census,
        frozen_track_accounting=acc,
        frozen_population_balance=balance,
        needs_review=needs,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="label written into every row")
    ap.add_argument(
        "--bfs-run", type=Path, required=True, help="BFS tracking output dir (tracking_data.json, fiducials.csv)"
    )
    ap.add_argument("--bfs-fiducials", type=Path, default=None)
    ap.add_argument(
        "--hoct-run", type=Path, required=True, help="bead-filtered HOCT tracking dir or tracking_data.json"
    )
    ap.add_argument("--truth", type=Path, default=HERE / "truth")
    ap.add_argument(
        "--review",
        type=Path,
        default=HERE / "review",
        help="review dir (bfs/, hoct/, remaining/) in the run's id namespace",
    )
    ap.add_argument("--bfs-partial-ctc", type=Path, default=None, help="partial_ctc_eval.py output for BFS")
    ap.add_argument("--hoct-partial-ctc", type=Path, default=None, help="partial_ctc_eval.py output for HOCT")
    ap.add_argument(
        "--hoct-partial-official",
        type=Path,
        default=None,
        help="py-ctcmetrics compact json (arm 'hoct') if no overlaps",
    )
    ap.add_argument("--mode", choices=["figure", "frozen", "both"], default="both")
    ap.add_argument(
        "--write-frozen-truth",
        action="store_true",
        help="figure mode: (re)write truth/joint_reference_windows.csv + apoptosis_events.csv",
    )
    ap.add_argument(
        "--allow-foreign-review", action="store_true", help="score with a review keyed to another run (debugging only)"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    import bfs2

    print("bfs2 =", bfs2.__file__, flush=True)
    N, tables = Numbers(a.arm), {}
    T = g_score.load_truth(a.truth / "curated_checks.json")
    base = common(a, T, N)
    keyed = json.loads(record(a.review / "review_run.json").read_text())
    for tracker, run in (("BFS", a.bfs_run), ("HOCT", a.hoct_run)):
        if keyed[tracker]["tracking_data_sha256"] != sha(tracking_json(run)) and not a.allow_foreign_review:
            raise SystemExit(
                f"{tracker} review in {a.review} is keyed to {keyed[tracker]['run']}, not to {run}. "
                "Run map_review.py for this output first (or pass --allow-foreign-review)."
            )
    if a.mode == "figure":
        figure_mode(a, N, base, tables)
    elif a.mode == "both":
        # A run with unreviewed cases cannot pass the figure's validations; keep the frozen numbers.
        try:
            figure_mode(a, N, base, tables)
        except ValueError as exc:
            N.rows = [r for r in N.rows if r["mode"] != "figure"]
            N.add("figure", "status", "all", "figure mode refused", str(exc))
            print(f"figure mode refused: {exc}", flush=True)
    if a.mode in ("frozen", "both"):
        frozen_mode(a, N, base, tables)
    (a.out_dir / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(N.rows).to_csv(a.out_dir / "fig5_numbers.csv", index=False)
    for name, frame in tables.items():
        frame.to_csv(a.out_dir / "tables" / f"{name}.csv", index=False)
    seen, inputs = set(), []
    for r in READ:
        if r["path"] not in seen:
            seen.add(r["path"])
            inputs.append(r)
    (a.out_dir / "inputs.json").write_text(
        json.dumps(dict(arm=a.arm, bfs2=bfs2.__file__, inputs=inputs), indent=1) + "\n"
    )
    print(f"wrote {len(N.rows)} numbers to {a.out_dir / 'fig5_numbers.csv'}")
    if "needs_review" in tables and len(tables["needs_review"]):
        print(f"{len(tables['needs_review'])} cases need human review: {a.out_dir / 'tables' / 'needs_review.csv'}")


if __name__ == "__main__":
    main()
