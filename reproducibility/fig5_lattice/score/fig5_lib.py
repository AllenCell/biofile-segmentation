"""Figure 5 (lattice) calculations, ported from bfs-paper-figures for any tracking output.

Source: bfs-paper-figures branch feat/performance-scaling-supplements (Figure 5 v33, commit
050cdcf5c), modules library/lattice_tracking.py, lineage_review_metrics.py, partial_ctc.py,
completed_lattice_review.py, expanded_lattice_review.py, completed_hoct_review.py and
completed_remaining_review.py. The arithmetic is unchanged. What changed:

* Inputs are explicit paths/objects, not a fixed data bundle; the bundle's sha256 receipts are
  replaced by recording the sha256 of every input actually read (compute_fig5_numbers.py).
* Counts the figure hard-coded for the reviewed run (157 HOCT predictions, 71 HOCT parentless
  starts, 6 terminal tracks, 13 literal negative windows) are taken from the inputs instead.
* `event_window_recall(strict=False)` reports ambiguous / doubly-claimed windows instead of
  raising, for scoring a NEW run against the frozen reference windows ("frozen" mode).
* Plotting and the per-case ledger tables (full_annotation_table) are not ported: they are
  exports, not numbers the figure prints.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from math import dist

import pandas as pd

V = 0.14499219272808386
NONCELL = {"bead", "apoptotic_debris"}


def ids(value):
    return [int(float(x)) for x in re.split(r"[,\s]+", str(value).strip()) if x]


# --------------------------------------------------------------------------- census (A, D, F)
def derive_census(raw, excluded, interval_min):
    """Exclude tracks; per-frame census, lineage origins, later parentless starts, leaf ends."""
    tracks = {
        int(key): sorted(values, key=lambda d: int(d["timepoint"]))
        for key, values in raw["tracks"].items()
        if values and int(key) not in excluded
    }
    census = Counter(int(d["timepoint"]) for values in tracks.values() for d in values)
    first, last = min(census), max(census)
    divisions, origins = Counter(), Counter()
    starts = Counter(int(v[0]["timepoint"]) for v in tracks.values())
    later_roots, leaf_ends, lineage_parents = Counter(), Counter(), set()
    daughter_ids, continuation_ids = set(), set()
    for tid, values in tracks.items():
        times = [int(d["timepoint"]) for d in values]
        if len(times) != len(set(times)):
            raise ValueError(f"Duplicate track/timepoint records: {tid}")
        children = {
            int(child) for d in values for child in (d.get("children_ids") or []) if child and int(child) in tracks
        }
        if children:
            lineage_parents.add(tid)
        if len(children) == 2:
            divisions[min(int(tracks[child][0]["timepoint"]) for child in children)] += 1
            daughter_ids.update(children)
        elif len(children) == 1:
            continuation_ids.update(children)
        elif children:
            raise ValueError("Conditional binary-division accounting requires <=2 children")
    for tid, values in tracks.items():
        if int(values[0]["timepoint"]) == first:
            origins["initial"] += 1
        elif tid in daughter_ids:
            origins["division_daughters"] += 1
        elif tid in continuation_ids:
            origins["continuation_children"] += 1
        elif not values[0].get("parent_id"):
            origins["parentless_later"] += 1
            later_roots[int(values[0]["timepoint"])] += 1
        else:
            raise ValueError(f"Unaccounted lineage origin: {tid}")
    for tid, values in tracks.items():
        if tid not in lineage_parents and int(values[-1]["timepoint"]) < last:
            leaf_ends[int(values[-1]["timepoint"]) + 1] += 1
    rows = []
    cumulative = cumulative_starts = cumulative_roots = cumulative_leaf_ends = 0
    for timepoint in range(first, last + 1):
        cumulative += divisions[timepoint]
        cumulative_starts += starts[timepoint]
        cumulative_roots += later_roots[timepoint]
        cumulative_leaf_ends += leaf_ends[timepoint]
        rows.append(
            dict(
                timepoint=timepoint,
                elapsed_hours=(timepoint - first) * interval_min / 60,
                tracked_cells=census[timepoint],
                divisions_this_frame=divisions[timepoint],
                cumulative_predicted_divisions=cumulative,
                division_only_cell_budget=census[first] + cumulative,
                cumulative_track_ids=cumulative_starts,
                division_only_track_id_budget=census[first] + 2 * cumulative,
                cumulative_later_parentless_starts=cumulative_roots,
                cumulative_ends_without_children=cumulative_leaf_ends,
            )
        )
    assert cumulative_starts == len(tracks)
    assert sum(origins.values()) == len(tracks)
    assert origins["initial"] == census[first]
    assert origins["division_daughters"] == 2 * sum(divisions.values())
    accounting = [
        dict(origin=key, track_identifiers=origins[key])
        for key in ("initial", "division_daughters", "continuation_children", "parentless_later")
    ]
    return pd.DataFrame(rows), pd.DataFrame(accounting)


def population_balance(census):
    """Endpoint accounting: initial + predicted divisions + later starts - leaf ends = final."""
    rows = []
    for tracker, prefix, count in (("BFS", "", "tracked_cells"), ("HOCT", "hoct_", "hoct_tracked_cells")):
        initial = int(census[count].iloc[0])
        divisions = int(census[prefix + "cumulative_predicted_divisions"].iloc[-1])
        starts = int(census[prefix + "cumulative_later_parentless_starts"].iloc[-1])
        ends = int(census[prefix + "cumulative_ends_without_children"].iloc[-1])
        final = int(census[count].iloc[-1])
        if initial + divisions + starts - ends != final:
            raise ValueError("Endpoint graph does not satisfy the stated population accounting")
        rows.append(
            dict(
                tracker=tracker,
                initial_cells=initial,
                predicted_divisions=divisions,
                later_starts_without_parent=starts,
                ends_without_children=ends,
                final_cells=final,
            )
        )
    return pd.DataFrame(rows)


def binary_predictions(raw, excluded=()):
    """Every binary division of a tracking output as (case_id, parent, born, children)."""
    tracks = {int(t): v for t, v in raw["tracks"].items() if v and int(t) not in excluded}
    out = []
    for tid, recs in tracks.items():
        kids = sorted({int(k) for r in recs for k in (r.get("children_ids") or []) if k and int(k) in tracks})
        if len(kids) == 2:
            born = min(min(int(r["timepoint"]) for r in tracks[k]) for k in kids)
            out.append((f"T{born}:parent{tid}:children{kids[0]},{kids[1]}", tid, born, kids))
    return out


# --------------------------------------------------------------------------- event rule (B, C, E)
def event_window_recall(raw, reference_events, fiducials=(), *, voxel_um=V, exclude_prediction_parents=(), strict=True):
    """The archived g_score event rule: 8 um proximity, births within [t, latest_birth (default t+2)].

    strict=True raises on ambiguity exactly like the figure. strict=False (frozen-reference scoring of
    a new run) keeps the nearest candidate and flags the window `ambiguous` / `prediction_reused`.
    """
    tracks = {
        int(t): sorted(v, key=lambda d: int(d["timepoint"]))
        for t, v in raw["tracks"].items()
        if v and int(t) not in fiducials
    }
    proposed = []
    for parent, records in tracks.items():
        if parent in exclude_prediction_parents:
            continue
        children = sorted({int(k) for d in records for k in (d.get("children_ids") or []) if k and int(k) in tracks})
        if len(children) < 2:
            continue
        born = min(int(tracks[k][0]["timepoint"]) for k in children)
        previous = [d for d in records if int(d["timepoint"]) < born]
        mother = previous[-1] if previous else records[-1]
        proposed.append(
            dict(
                parent=parent, born=born, positions=[mother["centroid"], *[tracks[k][0]["centroid"] for k in children]]
            )
        )
    rows, matched_ids = [], set()
    for event in reference_events:
        if event["kind"] != "division":
            continue
        hits = []
        for prediction in proposed:
            if event["t"] <= prediction["born"] <= event.get("latest_birth", event["t"] + 2):
                distance = min(dist(c, event["mc"]) * voxel_um for c in prediction["positions"])
                if distance <= 8.0:
                    hits.append((prediction, distance))
        ambiguous = len(hits) > 1
        if ambiguous and strict:
            raise ValueError("Multiple event-window candidates need review")
        hits.sort(key=lambda h: h[1])
        reused = False
        if hits:
            prediction, distance = hits[0]
            if prediction["parent"] in matched_ids:
                if strict:
                    raise ValueError("One prediction cannot count as two reference divisions")
                reused = True
            matched_ids.add(prediction["parent"])
        rows.append(
            dict(
                case_id=event.get("case_id", ""),
                reference_mother=int(event["gt_labels"][0]),
                timepoint=event["t"],
                matched=bool(hits),
                prediction_parent=hits[0][0]["parent"] if hits else None,
                daughter_start=hits[0][0]["born"] if hits else None,
                distance_um=hits[0][1] if hits else None,
                radius_um=8.0,
                earliest_birth=event["t"],
                latest_birth=event.get("latest_birth", event["t"] + 2),
                n_candidates=len(hits),
                ambiguous=ambiguous,
                prediction_reused=reused,
            )
        )
    details = pd.DataFrame(rows)
    total = len(details)
    passed = int(details.matched.sum()) if total else 0
    return dict(passed=passed, total=total, percent=100 * passed / total if total else float("nan")), details


def review_check_metrics(checks):
    """Precision/recall/F1 from positive (division) and negative (false-division) check rows."""
    rows = []
    for tracker, group in checks.groupby("tracker", sort=False):
        indexed = group.set_index("check")
        positive = indexed.loc["Reviewed division checks"]
        negative = indexed.loc["False-division checks"]
        tp, fn = int(positive.passed), int(positive.total - positive.passed)
        tn, fp = int(negative.passed), int(negative.total - negative.passed)
        if int(negative.total) == 0:
            raise ValueError("Review-check F1 requires reviewed negative cases")
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        rows.append(
            dict(
                tracker=tracker,
                true_positive_checks=tp,
                false_negative_checks=fn,
                false_positive_checks=fp,
                true_negative_checks=tn,
                reviewed_positive_checks=int(positive.total),
                reviewed_negative_checks=int(negative.total),
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- strict CTC division recall
def division_scores(overlaps, reference, prediction):
    """py-ctcmetrics' strict-majority, unique-parent/child division matching on marker overlaps."""
    mapping = defaultdict(dict)
    for (frame, label), group in overlaps.groupby(["frame", "reference_label"]):
        total = int(group.reference_voxels.iloc[0])
        if int(group.overlap_voxels.sum()) != total:
            raise ValueError("Marker overlap counts do not sum to its voxel count")
        hits = group[(group.result_label > 0) & (2 * group.overlap_voxels > total)]
        if len(hits) > 1:
            raise ValueError("A reference marker cannot have two majority matches")
        if len(hits):
            mapping[int(frame)][int(label)] = int(hits.result_label.iloc[0])
    ref = {int(row[0]): tuple(map(int, row[1:])) for row in reference}
    pred = {int(row[0]): tuple(map(int, row[1:])) for row in prediction}

    def children(tracks):
        result = defaultdict(list)
        for label, (_, _, parent) in tracks.items():
            if parent:
                result[parent].append(label)
        return result

    rc, pc = children(ref), children(pred)
    rd = [label for label, kids in rc.items() if len(kids) > 1]
    pd_ids = [label for label, kids in pc.items() if len(kids) > 1]
    unique = {f: Counter(m.values()) for f, m in mapping.items()}
    results, details = [], []
    for tolerance in range(4):
        matches = []
        for mother in rd:
            end_ref = ref[mother][1]
            found = []
            for proposed in pd_ids:
                end_pred = pred[proposed][1]
                if abs(end_ref - end_pred) > tolerance or len(rc[mother]) != len(pc[proposed]):
                    continue
                f = min(end_ref, end_pred)
                if mapping[f].get(mother) != proposed or unique.get(f, {}).get(proposed) != 1:
                    continue
                matched_children = set()
                for child_ref in rc[mother]:
                    for child_pred in pc[proposed]:
                        start_ref, start_pred = ref[child_ref][0], pred[child_pred][0]
                        if abs(start_ref - start_pred) > tolerance:
                            continue
                        f = max(start_ref, start_pred)
                        if mapping[f].get(child_ref) == child_pred and unique.get(f, {}).get(child_pred) == 1:
                            matched_children.add(child_pred)
                            break
                if len(matched_children) == len(rc[mother]):
                    matches.append((mother, proposed))
                    found.append(proposed)
            details.append(
                dict(
                    reference_mother=mother,
                    frame=end_ref,
                    tolerance=tolerance,
                    matched=bool(found),
                    prediction_mothers=",".join(map(str, found)),
                )
            )
        tp, fn = len(matches), len(rd) - len(matches)
        results.append(dict(tolerance=tolerance, passed=tp, total=len(rd), missed=fn, percent=100 * tp / len(rd)))
    return pd.DataFrame(results), pd.DataFrame(details)


# --------------------------------------------------------------------------- curated checks (B, original)
def literal_names(scorer_source, name):
    tree = ast.parse(scorer_source)
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    )
    return [ast.literal_eval(item.elts[0]) for item in node.value.elts]


def literal_negative_windows(scorer_source):
    """The scorer's FALSE rows as reference windows (parse literals, never execute the scorer)."""
    node = next(
        n.value
        for n in ast.parse(scorer_source).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FALSE" for t in n.targets)
    )
    negative = []
    for item in node.elts:
        name, lo, hi = [ast.literal_eval(n) for n in item.elts[:3]]
        position = item.elts[3]
        if not isinstance(position, ast.Call) or getattr(position.func, "id", "") != "vox" or len(position.args) != 3:
            raise ValueError("Negative-window coordinates must be three voxel literals")
        negative.append(
            dict(
                kind="division",
                case_id=name,
                t=lo,
                latest_birth=hi,
                mc=[ast.literal_eval(a) for a in position.args],
                gt_labels=[0],
                evidence="Archived human-reviewed non-division window",
            )
        )
    return negative


def original_checks(scores, scorer_source):
    """52 division / 17 follow-up / 13 false-division checks from g_score outputs {tracker: score}."""
    real, false = literal_names(scorer_source, "REAL"), literal_names(scorer_source, "FALSE")
    rows = []
    for tracker, score in scores.items():
        for category, passed, total in (
            ("Reviewed division checks", sum(score["truth"][k][0] == "FOUND" for k in real), len(real)),
            (
                "Tracking follow-up checks",
                sum(v[0] == "OK" for v in score["followup"].values()),
                len(score["followup"]),
            ),
            ("False-division checks", sum(score["truth"][k][0] == "ok_absent" for k in false), len(false)),
        ):
            rows.append(dict(tracker=tracker, check=category, passed=passed, total=total, percent=100 * passed / total))
    return pd.DataFrame(rows)


def found_event_names(score, scorer_source):
    """g_score FOUND rows as prediction case ids (T<birth>:parent<p>:children<a>,<b>)."""
    real = literal_names(scorer_source, "REAL")
    out = set()
    for key in real:
        value = score["truth"][key]
        if value[0] == "FOUND":
            out.add(f"T{value[1]}:parent{value[2]}:children" + ",".join(map(str, value[3])))
    return out


# --------------------------------------------------------------------------- BFS review (A, D)
def validate_completed_review(review, template, coverage, raw):
    """Validate the BFS division/parentless review against its template and the archived lineage."""
    if not review.case_id.is_unique or set(review.case_id) != set(template.case_id):
        raise ValueError("Completed review must cover each template case exactly once")
    original = template.set_index("case_id")
    rows, warnings = [], []
    for row in review.to_dict("records"):
        case = original.loc[row["case_id"]]
        for field in ("tracker", "case_type", "timepoint", "track_ids", "mask_label"):
            if str(row[field]) != str(case[field]):
                raise ValueError(f"Review identity changed: {row['case_id']} / {field}")
        verdict = row["verdict"].strip().lower()
        category = row["annotation_class"].strip()
        if verdict not in {"good", "bad"}:
            raise ValueError(f"Missing, invalid or unresolved verdict: {row['case_id']}")
        expected_ids = ids(row["track_ids"])
        if row["case_type"] == "division_candidate":
            if len(expected_ids) != 3:
                raise ValueError("Division row must identify a mother and two daughters")
            parent, *children = expected_ids
            actual_children = {int(k) for r in raw["tracks"][str(parent)] for k in r.get("children_ids", [])}
            if actual_children != set(children):
                raise ValueError(f"Reviewed division differs from archived lineage: {row['case_id']}")
            if verdict == "good":
                if category not in {"", "real_division"}:
                    raise ValueError("Good division conflicts with its biological class")
                category = "real_division"
                supplied = row.get("confirmed_parent_track_id", "")
                if supplied and ids(supplied) != [parent]:
                    warnings.append(
                        dict(
                            case_id=row["case_id"],
                            field="confirmed_parent_track_id",
                            supplied_value=supplied,
                            effective_value=parent,
                            reason="Good verdict confirms displayed IDs; redundant field not applied",
                        )
                    )
            elif not category:
                raise ValueError("Rejected division requires a biological class")
        elif not category:
            raise ValueError("Parentless-start review requires a biological class")
        if category in NONCELL and verdict != "bad":
            raise ValueError("Noncell exclusion conflicts with a good verdict")
        row.update(effective_class=category, effective_verdict=verdict)
        rows.append(row)
    reviewed = pd.DataFrame(rows)
    audited = coverage[coverage.tracker.eq("BFS") & coverage.case_type.eq("division_candidate")]
    if not audited.case_id.is_unique:
        raise ValueError("Division coverage audit duplicates events")
    predicted = set(audited.case_id)
    queue_ids = set(reviewed.loc[reviewed.case_type.eq("division_candidate"), "case_id"])
    prior = audited[~audited.case_id.isin(queue_ids)]
    allowed = {"already_scored_curated_event", "already_annotated_reference_event"}
    if not set(prior.disposition).issubset(allowed) or predicted != queue_ids | set(prior.case_id):
        bad = sorted(set(prior.loc[~prior.disposition.isin(allowed), "case_id"]))
        raise ValueError(f"Division predictions without a verdict or accepted prior classification: {bad[:10]}")
    division_rows = []
    for case in audited.to_dict("records"):
        matching = reviewed[reviewed.case_id.eq(case["case_id"])]
        good = matching.empty or matching.iloc[0].effective_verdict == "good"
        division_rows.append(
            dict(
                case_id=case["case_id"],
                confirmed_real_division=good,
                evidence=(case["disposition"] if matching.empty else "completed BFS human review"),
                annotation_class=("real_division" if matching.empty else matching.iloc[0].effective_class),
            )
        )
    division_audit = pd.DataFrame(division_rows)
    if len(division_audit) != len(binary_predictions(raw)):
        raise ValueError("Prediction review does not cover every archived binary division")
    return reviewed, division_audit, pd.DataFrame(warnings)


def bfs_noncell_exclusions(reviewed, raw):
    exclusions = []
    for row in reviewed[reviewed.effective_class.isin(NONCELL)].to_dict("records"):
        if row["case_type"] != "new_id_without_parent":
            raise ValueError("Whole-track noncell filtering is only supported for reviewed later starts")
        tid = ids(row["track_ids"])[0]
        records = raw["tracks"][str(tid)]
        if min(int(r["timepoint"]) for r in records) != int(row["timepoint"]):
            raise ValueError("Noncell annotation does not refer to the track's start")
        if any(r.get("children_ids") for r in records):
            raise ValueError("Noncell exclusion has descendants requiring separate review")
        exclusions.append(
            dict(
                track_id=tid,
                annotation_class=row["effective_class"],
                case_id=row["case_id"],
                first_timepoint=min(int(r["timepoint"]) for r in records),
                last_timepoint=max(int(r["timepoint"]) for r in records),
                removed_records=len(records),
            )
        )
    return pd.DataFrame(
        exclusions,
        columns=["track_id", "annotation_class", "case_id", "first_timepoint", "last_timepoint", "removed_records"],
    )


# --------------------------------------------------------------------------- joint reference windows
def reference_windows(raw, division_audit, negative_literals):
    """Confirmed events (positives) and literal + rejected-event windows (negatives)."""
    positive, rejected = [], []
    for row in division_audit.itertuples():
        match = re.fullmatch(r"T(\d+):parent(\d+):children(\d+),(\d+)", row.case_id)
        if match is None:
            raise ValueError("Invalid audited division identity")
        born, parent, first, second = map(int, match.groups())
        children = [first, second]
        records = sorted(raw["tracks"][str(parent)], key=lambda d: int(d["timepoint"]))
        actual_children = {int(k) for r in records for k in r.get("children_ids", [])}
        actual_birth = min(min(int(r["timepoint"]) for r in raw["tracks"][str(k)]) for k in children)
        if actual_children != set(children) or actual_birth != born:
            raise ValueError("Audited event differs from the archived prediction")
        previous = [r for r in records if int(r["timepoint"]) < born]
        if not previous:
            raise ValueError("Reviewed division has no preceding mother record")
        event = dict(
            kind="division",
            case_id=row.case_id,
            t=born - 1,
            latest_birth=born + 1,
            mc=previous[-1]["centroid"],
            gt_labels=[parent, *children],
            evidence=row.evidence,
        )
        (positive if row.confirmed_real_division else rejected).append(event)
    if len({e["case_id"] for e in positive}) != len(positive):
        raise ValueError("Confirmed division reference repeats a biological event")
    return positive, [dict(e) for e in negative_literals] + rejected


def windows_frame(positive, negative):
    return pd.DataFrame(
        [
            dict(
                case_id=e["case_id"],
                reference_class=category,
                earliest_birth=e["t"],
                latest_birth=e["latest_birth"],
                z=e["mc"][0],
                y=e["mc"][1],
                x=e["mc"][2],
                evidence=e["evidence"],
                radius_um=8.0,
            )
            for category, events in (("real_division", positive), ("non_division", negative))
            for e in events
        ]
    )


def windows_from_frame(frame):
    positive, negative = [], []
    for r in frame.itertuples():
        e = dict(
            kind="division",
            case_id=r.case_id,
            t=int(r.earliest_birth),
            latest_birth=int(r.latest_birth),
            mc=[float(r.z), float(r.y), float(r.x)],
            gt_labels=[0],
            evidence=r.evidence,
        )
        (positive if r.reference_class == "real_division" else negative).append(e)
    return positive, negative


def score_windows(runs, positive, negative, followup, strict=True):
    """Joint-reference scoring of each tracker: B checks, C recall, E metrics."""
    checks, matches, recall = [], [], []
    for tracker, raw in runs.items():
        result, positives = event_window_recall(raw, positive, strict=strict)
        positive_parents = set(positives.loc[positives.matched, "prediction_parent"].astype(int))
        _, nearby = event_window_recall(raw, negative, strict=strict)
        false_result, negatives = event_window_recall(
            raw, negative, exclude_prediction_parents=positive_parents, strict=strict
        )
        negatives["nearby_confirmed_positive_parent"] = nearby.prediction_parent.where(
            nearby.prediction_parent.isin(positive_parents)
        )
        combined = pd.concat([positives, negatives], ignore_index=True)
        assigned = combined.loc[combined.matched, "prediction_parent"]
        if strict and not assigned.is_unique:
            raise ValueError("Joint review credits one prediction in multiple windows")
        matches.extend(
            [
                positives.assign(tracker=tracker, reference_class="real_division"),
                negatives.assign(tracker=tracker, reference_class="non_division"),
            ]
        )
        recall.append(dict(tracker=tracker, method="Joint BFS and HOCT confirmed events", **result))
        fu_passed, fu_total = followup[tracker]
        for category, passed, total in (
            ("Reviewed division checks", result["passed"], result["total"]),
            ("Tracking follow-up checks", fu_passed, fu_total),
            ("False-division checks", false_result["total"] - false_result["passed"], false_result["total"]),
        ):
            checks.append(
                dict(tracker=tracker, check=category, passed=passed, total=total, percent=100 * passed / total)
            )
    checks = pd.DataFrame(checks)
    return checks, pd.concat(matches, ignore_index=True), pd.DataFrame(recall), review_check_metrics(checks)


# --------------------------------------------------------------------------- HOCT review
def validate_hoct_review(review, template, raw):
    if not review.case_id.is_unique or set(review.case_id) != set(template.case_id):
        raise ValueError("HOCT review must cover each template case exactly once")
    original = template.set_index("case_id")
    rows = []
    for row in review.to_dict("records"):
        case = original.loc[row["case_id"]]
        for field in ("tracker", "case_type", "timepoint", "track_ids", "mask_label"):
            if str(row[field]) != str(case[field]):
                raise ValueError(f"HOCT review identity changed: {row['case_id']} / {field}")
        verdict = row["verdict"].strip().lower()
        category = row["annotation_class"].strip()
        if verdict not in {"good", "bad"}:
            raise ValueError(f"Unresolved HOCT verdict: {row['case_id']}")
        track_ids = ids(row["track_ids"])
        if row["case_type"] == "division_candidate":
            if len(track_ids) != 3:
                raise ValueError("HOCT division requires mother and two daughters")
            parent, *children = track_ids
            actual = {int(c) for r in raw["tracks"][str(parent)] for c in r.get("children_ids", [])}
            born = min(int(r["timepoint"]) for c in children for r in raw["tracks"][str(c)])
            if actual != set(children) or not row["case_id"].startswith(f"T{born}:"):
                raise ValueError(f"HOCT review differs from archived division: {row['case_id']}")
            if verdict == "good":
                if category not in {"", "real_division"}:
                    raise ValueError("Good HOCT division conflicts with class")
                category = "real_division"
            elif not category:
                if not row["notes"].strip():
                    raise ValueError("Rejected HOCT event requires class or explanatory notes")
                category = "rejected_event_with_notes"
        elif row["case_type"] == "new_id_without_parent":
            if len(track_ids) != 1:
                raise ValueError("Parentless case requires one track")
            records = raw["tracks"][str(track_ids[0])]
            if min(int(r["timepoint"]) for r in records) != int(row["timepoint"]):
                raise ValueError("Parentless review differs from archived birth")
            if not category:
                if not row["notes"].strip():
                    raise ValueError("Parentless verdict requires class or explanatory notes")
                category = "mixed_object_with_notes"
        else:
            raise ValueError("Unexpected HOCT case type")
        rows.append({**row, "effective_class": category, "effective_verdict": verdict})
    return pd.DataFrame(rows)


def hoct_noncell_candidates(reviewed, deduplication, raw):
    candidates = []
    for row in reviewed[reviewed.case_type.eq("new_id_without_parent")].itertuples():
        if row.effective_class in NONCELL:
            candidates.append(
                (ids(row.track_ids)[0], row.effective_class, row.case_id, row.notes, "Completed HOCT author review")
            )
    shared = deduplication[
        deduplication.disposition.eq("already_biologically_reviewed_in_BFS")
        & deduplication.biological_class.isin(NONCELL)
    ]
    for row in shared.itertuples():
        if ":unlinked" not in row.case_id:
            continue
        candidates.append(
            (
                int(float(row.hoct_track_id)),
                row.biological_class,
                row.case_id,
                "",
                "Reciprocal unambiguous BFS biological-label transfer",
            )
        )
    audit = []
    for tid, category, case, notes, evidence in candidates:
        records = raw["tracks"][str(tid)]
        children = {int(c) for r in records for c in r.get("children_ids", [])}
        mixed = bool(re.search(r"\bmerged\b|\bmergd\b", notes.lower()))
        applied = not children and not mixed
        audit.append(
            dict(
                track_id=tid,
                annotation_class=category,
                case_id=case,
                first_timepoint=min(int(r["timepoint"]) for r in records),
                last_timepoint=max(int(r["timepoint"]) for r in records),
                removed_records=len(records) if applied else 0,
                applied=applied,
                evidence=evidence,
            )
        )
    frame = pd.DataFrame(audit)
    if not frame.track_id.is_unique:
        raise ValueError("HOCT noncell exclusion candidates repeat a track")
    return frame


def validate_remaining(review, template, runs):
    """Terminal BFS outcomes (apoptosis budget); HOCT link rows are validated by validate_hoct_review."""
    if not review.case_id.is_unique or set(review.case_id) != set(template.case_id):
        raise ValueError("Remaining review must cover each of the original cases exactly once")
    original = template.set_index("case_id")
    terminals = []
    for row in review.to_dict("records"):
        case = original.loc[row["case_id"]]
        for field in ("tracker", "case_type", "timepoint", "track_ids", "mask_label", "z", "y", "x"):
            left, right = str(row[field]), str(case[field])
            numeric = field in {"timepoint", "mask_label", "z", "y", "x"}
            if not (float(left) == float(right) if numeric else left == right):
                raise ValueError(f"Remaining review identity changed: {row['case_id']} / {field}")
        verdict = row["verdict"].strip().lower()
        if verdict not in {"good", "bad"}:
            raise ValueError(f"Unresolved remaining case: {row['case_id']}")
        if row["tracker"] != "BFS":
            continue
        if row["case_type"] != "terminal_track" or not row["annotation_class"].strip():
            raise ValueError("Terminal outcome requires a biological or tracking class")
        tid = ids(row["track_ids"])[0]
        records = runs["BFS"]["tracks"][str(tid)]
        last = max(int(r["timepoint"]) for r in records)
        if last != int(row["timepoint"]) or any(r.get("children_ids") for r in records):
            raise ValueError(f"Terminal verdict differs from archived track ending: {row['case_id']}")
        category = row["annotation_class"].strip()
        death = verdict == "good" and category in {"apoptosis", "apoptotic_debris"}
        if verdict == "good" and category not in {"apoptosis", "apoptotic_debris", "left_field_of_view"}:
            raise ValueError("Good terminal verdict requires a biological ending")
        if verdict == "bad" and category == "apoptosis":
            raise ValueError("Bad terminal verdict conflicts with confirmed apoptosis")
        if death and not re.search(r"apopto", row["notes"], re.I):
            raise ValueError("Apoptosis budget requires an explicit distinct-cell death interpretation")
        terminals.append(
            {
                **row,
                "effective_verdict": verdict,
                "effective_class": "apoptosis" if death else category,
                "distinct_confirmed_apoptosis": death,
                "last_observed_timepoint": last,
                "absent_from_timepoint": last + 1,
            }
        )
    terminal = pd.DataFrame(terminals)
    expected = int((template.tracker.eq("BFS") & template.case_type.eq("terminal_track")).sum())
    if len(terminal) != expected or not terminal.track_ids.is_unique:
        raise ValueError("Terminal coverage must include every distinct reviewed terminal track")
    return terminal


def joint_events(runs, bfs_division_audit, hoct_reviewed, negative_literals):
    """Positives: BFS-confirmed events + HOCT-confirmed events BFS does not already represent."""
    positive, negative = reference_windows(runs["BFS"], bfs_division_audit, negative_literals)
    divisions = hoct_reviewed[hoct_reviewed.case_type.eq("division_candidate")]
    audit = pd.DataFrame(
        [
            dict(
                case_id=r.case_id,
                confirmed_real_division=r.effective_verdict == "good",
                evidence="Completed HOCT author review",
            )
            for r in divisions.itertuples()
        ]
    )
    extra_positive, extra_negative = reference_windows(runs["HOCT"], audit, negative_literals)
    extra_negative = extra_negative[len(negative_literals) :]  # literal windows are already present
    for event in extra_positive:
        _, matches = event_window_recall(runs["HOCT"], positive)
        parent = event["gt_labels"][0]
        if not matches.loc[matches.matched, "prediction_parent"].eq(parent).any():
            event["case_id"] = "HOCT:" + event["case_id"]
            positive.append(event)
    negative.extend([{**e, "case_id": "HOCT:" + e["case_id"]} for e in extra_negative])
    return positive, negative
