"""Put the Figure 5 / Table S3 reruns on BFS main beside the published values, and flag every difference.

    cd <a copy of this folder>   # compare/ is written beside this file
    $FIGREPO/.venv/bin/python -B compare.py            # -> compare/ (about 2 min, CPU)

Reads, never writes: the figures repo ($FIGREPO: its data/, figures/, scripts/ and
library), the BFS reproducibility guide (/home/derekt/bfs_wt/reprodoc/reproducibility) and the original run
folders on D:. Writes only under --out (default tables3/compare). CPU only; it never imports bfs2.

Every number is computed with the figures repo's OWN code, never a re-implementation of it:
  * Table S3 rows: transfer_exclusions -> score_events -> derive_census (bfs_figures.library.tracking_fix_comparison
    / lattice_tracking), the chain scripts/compare_tracking_merge_fix.py runs; the "BFS original"/"BFS rerun" rows
    additionally with the corrected_comparison definitions (binary_count, FP = calls - TP) they were published with.
  * Figure 5 (PR #8) legend numbers: the figure_5.py table chain up to lattice_rejoin_figure.current_tables, with
    CURRENT pointed at a folder built from the rerun, then check_pr8_numbers.computed() against the 44 values of
    expected_pr8_numbers.csv. current_tables refuses (raises) when a rerun needs human review; the BFS-side numbers
    are then also computed guard-free from the same library calls, and the refusal is reported.
  * scripts/compare_tracking_merge_fix.py itself is run on each rerun (as the fix runs were scored), and each of its
    11 outputs is compared byte for byte with the frozen folder.

Self-test first (exit 2 if it fails, because then nothing below can be trusted): table_s3() rebuilds the published
table_S3.csv byte for byte; the generic S3 scorer reproduces all four published BFS rows from the archived tracking
JSON; the Figure 5 chain reproduces 44/44 from the frozen run, and the guard-free path agrees with it.

Per rerun case (tables3/<case>/DONE present): receipts (status, commit, bfs2.__file__, tree unchanged, the 200 input
mask hashes equal to the original run's, CSV hashes, environment), tracking_data.json sha256 against the original,
an object-level diff (detections, links, division events, later parentless starts, ends without children; keyed by
(timepoint, segmentation object id), so independent of track-id renumbering), the S3 row, the Figure 5 numbers,
mask/JSON consistency and the T210 voxel audit, determinism across the reruns of one request, and a review queue of
everything a human must look at before a changed result could be published.

Exit 0: every compared quantity equal. 1: at least one difference or review item (all listed in
compare/differences.csv and summary.md). 2: self-test failed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

sys.dont_write_bytecode = True  # the figures repo is read-only: no __pycache__ in it
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402  (the guide's settings; repro_settings.resolve: a recorded path's archive copy)

REPO = Path(__file__).resolve().parents[3]  # the BFS checkout this file is in
FIG = repro_settings.figrepo()
REPRO = REPO / "reproducibility"
# the workstation regeneration's cases (D:\\BFS_repro_main_20261027\\republish_v5\\tables3), archived
T = repro_settings.vast("Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/republish_v5/tables3")
DATA = FIG / "data/lattice_tracking_2026-10-06"
REVIEW = DATA / "review_update_2026-10-21"
REJOIN = DATA / "rejoin_fix_full_2026-10-22"
MERGE = DATA / "merge_fix_full_2026-10-21"
PUBLISHED_S3 = FIG / "figures/table_S3.csv"
PUBLISHED_S3_SHA = "ae60efee5f21bd70b4fff07d4f87972fa192c80da97cd4d74817956efe153996"
EXPECTED_PR8 = REPRO / "fig5_lattice/verification/pr8/expected_pr8_numbers.csv"
CHECKER = REPRO / "fig5_lattice/verification/pr8/check_pr8_numbers.py"
MAIN_SHA = "df2b8ce56281106ed1968f6f6c7e757db0f6409c"
FIG5_SHA = "8ec5ffe7531d538c0e854ba8fa830ca4bab93acb"
TREES = {  # the bfs2 trees the receipts' code hashes are checked against (tables3_compare.py sets its own)
    MAIN_SHA: str(REPO / "bfs2") + "/",
    FIG5_SHA: str(repro_settings.vast("Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_repro_main_20261111/fig5/tree_8ec5ffe75/bfs2")) + "/",
}
# Archived tracking outputs, by the S3 row they produced (all frozen in the figures repo; sha256 of the JSON).
ARCHIVE = {
    "BFS original": (
        DATA / "tracking_data.json.gz",
        "e89811f92742d5f8d7756526a423181e4a064eec8d6e645ac59dd804abe0aa67",
    ),
    "BFS rerun": (
        REVIEW / "rerun_tracking_data.json.gz",
        "1f05b908f7432c59fa6ef5ba82cc48046b03d20763c87c7be1047efa1f21ddab",
    ),
    "BFS merge fix": (
        MERGE / "candidate_tracking_data.json.gz",
        "ff9eb361e3f4187b36036f552e0a3b784b0f06474ec81904bfa20bc7cbe59726",
    ),
    "BFS rejoin fix": (
        REJOIN / "candidate_tracking_data.json.gz",
        "f662bd0db6e0baab75b9433b6e13e7217c8febf038fb35a886e7aed69ade5a0a",
    ),
}
# main d41ef7154 on the published masks via `bfs batch --stages track` (Fig 5 guide, arm pubmasks_main_d41).
D41_PUBMASKS = repro_settings.resolve(  # on VAST: BFS_paper_2026_not_released/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/inputs/BFS_repro_runs
    "/mnt/d/BFS_repro_runs/lattice_pubmasks/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/"
    "stitched_with_metadata_S0/tracking_data.json"
)
# The archived run whose reviewed noncell exclusions each row inherits, by unchanged segmentation object.
PRIOR_OF = {
    "BFS original": "BFS original",
    "BFS rerun": "BFS rerun",
    "BFS merge fix": "BFS rerun",
    "BFS rejoin fix": "BFS rerun",
}
CASES = {
    "T3_1_rejoin_fix_main": dict(
        code=MAIN_SHA, row="BFS rejoin fix", masks="rerun", frozen=REJOIN, baseline=MERGE / "comparison_metrics.csv"
    ),
    "T3_2_merge_fix_main": dict(code=MAIN_SHA, row="BFS merge fix", masks="rerun", frozen=MERGE, baseline=None),
    "T3_3_rerun_track_main": dict(
        code=MAIN_SHA, row="BFS rerun", masks="rerun", frozen=REJOIN, baseline=MERGE / "comparison_metrics.csv"
    ),
    "T3_4_original_pubmasks_main": dict(
        code=MAIN_SHA, row="BFS original", masks="published", frozen=None, baseline=None
    ),
    "T3_5_ctl_rejoin_fix_8ec5ffe75": dict(
        code=FIG5_SHA, row="BFS rejoin fix", masks="rerun", frozen=REJOIN, baseline=MERGE / "comparison_metrics.csv"
    ),
}
# Figure 1 panel C reads these two files of the Figure 5 run (sha256 of the bytes, gz included).
FIG1_INPUTS = {
    "candidate_tracking_data.json.gz": "166c8b40a1ace5c557cbdb33553f4657ae0abb243f2c626842747865bab6d17a",
    "exclusion_transfer.csv": "dc5ded7692da7ed25782e70f3676ae1908cf180f37c886b8f58d7969113655d5",
}
# The request each main case resolves to is the same (checked by the dry run); these must give one JSON.
SAME_REQUEST = ["T3_1_rejoin_fix_main", "T3_2_merge_fix_main", "T3_3_rerun_track_main"]
METRIC_COLUMNS = [
    "true_positive_checks", "false_negative_checks", "false_positive_checks", "true_negative_checks",
    "reviewed_positive_checks", "reviewed_negative_checks", "predicted_divisions", "precision", "recall", "f1",
    "unreviewed_prediction_parents",
]  # fmt: skip
BALANCE_COLUMNS = [
    "initial_cells", "predicted_divisions_accounting", "later_starts_without_parent", "ends_without_children",
    "final_cells", "track_ids", "object_frame_observations",
]  # fmt: skip
NOT_COMPARED = {"tracker", "scope", "shown_in_figure_5"}  # labels, not measurements
SCRIPT_OUTPUTS = [
    "candidate_accounting.csv", "candidate_census.csv", "candidate_event_matches.csv", "candidate_tracking_data.json.gz",
    "comparison_metrics.csv", "comparison_receipt.json", "daughter_link_audit.csv", "exclusion_transfer.csv",
    "terminal_merge_candidates.csv", "track_correspondence.csv", "unreviewed_new_divisions.csv",
]  # fmt: skip

sys.path.insert(0, str(FIG / "src"))
import pandas as pd  # noqa: E402

import bfs_figures  # noqa: E402

assert Path(bfs_figures.__file__).resolve().is_relative_to(FIG / "src"), bfs_figures.__file__
import bfs_figures.library.lattice_rejoin_figure as lrf  # noqa: E402
from bfs_figures.library.completed_hoct_review import joint_review_tables  # noqa: E402
from bfs_figures.library.completed_lattice_review import completed_review_tables  # noqa: E402
from bfs_figures.library.expanded_lattice_review import expanded_review_tables  # noqa: E402
from bfs_figures.library.lattice_rerun_review import binary_count, read_table  # noqa: E402
from bfs_figures.library.lattice_tracking import (  # noqa: E402
    derive_census,
    load_tables,
    population_balance,
    review_comparison_tables,
)
from bfs_figures.library.tracking_fix_comparison import (  # noqa: E402
    daughter_audit,
    division_parents,
    score_events,
    transfer_exclusions,
)
from bfs_figures.workflows.production.build_supp_tables import table_s3  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_pr8_numbers", CHECKER)
check_pr8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_pr8)

DIFFS: list[dict] = []  # every flagged item, written to differences.csv


def flag(case, area, item, published, rerun, status, note=""):
    DIFFS.append(dict(case=case, area=area, item=item, published=published, rerun=rerun, status=status, note=note))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def load_json(path):
    data = Path(path).read_bytes()
    raw = gzip.decompress(data) if str(path).endswith(".gz") else data
    return json.loads(raw), sha256_bytes(raw)


def same(a, b):
    """'equal', 'equal (float repr differs)' or 'DIFFERS' -- ints exact, floats to 1e-12 relative."""
    if pd.isna(a) and pd.isna(b) or str(a) == str(b):
        return "equal"
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return "DIFFERS"
    if fa == fb:
        return "equal"
    return "equal (float repr differs)" if math.isclose(fa, fb, rel_tol=1e-12, abs_tol=0.0) else "DIFFERS"


def norm(v):
    """Blank cells read back as NaN; compare them as ''."""
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else v


# ---------------------------------------------------------------- Table S3 rows


def s3_row(prior, candidate, row):
    """The S3 row `row` for a tracking output, scored as the published row was (see module docstring)."""
    exclusions = pd.read_csv(REVIEW / "comparison_exclusions.csv", keep_default_na=False).query(
        "tracker == @excl", local_dict=dict(excl=PRIOR_OF[row])
    )
    filtered, audit, mapping = transfer_exclusions(prior, candidate, exclusions)
    metrics, matches = score_events(filtered, pd.read_csv(REVIEW / "corrected_reference_windows.csv"))
    census, account = derive_census(filtered, (), 5)
    first, last = census.iloc[0], census.iloc[-1]
    out = {k: metrics[k] for k in METRIC_COLUMNS}
    out.update(
        initial_cells=int(first.tracked_cells),
        predicted_divisions_accounting=int(last.cumulative_predicted_divisions),
        later_starts_without_parent=int(last.cumulative_later_parentless_starts),
        ends_without_children=int(last.cumulative_ends_without_children),
        final_cells=int(last.tracked_cells),
        track_ids=int(account.track_identifiers.sum()),
        object_frame_observations=int(census.tracked_cells.sum()),
    )
    # corrected_comparison (lattice_rerun_review) definitions, used for the published original/rerun rows.
    calls, tp = binary_count(filtered), metrics["true_positive_checks"]
    alt = dict(
        predicted_divisions=calls,
        false_positive_checks=calls - tp,
        true_negative_checks=metrics["reviewed_negative_checks"] - (calls - tp),
        track_ids=int(last.cumulative_track_ids),
    )
    alt.update(
        precision=tp / (tp + alt["false_positive_checks"]) if calls else 0,
        recall=metrics["recall"],
        f1=2 * tp / (2 * tp + alt["false_positive_checks"] + metrics["false_negative_checks"]),
    )
    definitions_agree = all(same(out[k], v).startswith("equal") for k, v in alt.items())
    if row in ("BFS original", "BFS rerun"):
        out.update(alt)
    stats = dict(
        raw_track_ids=len(candidate["tracks"]),
        retained_track_ids=len(filtered["tracks"]),
        excluded_observations=int(audit.applied.sum()) if len(audit) else 0,
        excluded_observations_absent=int(audit.mapping_status.eq("absent").sum()) if len(audit) else 0,
        exclusions_requiring_geometry_review=int(audit.mapping_status.eq("changed_geometry").sum())
        if len(audit)
        else 0,
        binary_divisions=calls,
        division_parents=len(division_parents(filtered)),
        score_events_and_corrected_comparison_definitions_agree=definitions_agree,
    )
    return out, stats, audit


def compare_s3(case, row, published, mine, area="Table S3", note=""):
    rows = []
    for col in published.index:
        if col in NOT_COMPARED:
            continue
        a, b = norm(published[col]), norm(mine.get(col))
        status = same(a, b)
        rows.append(dict(case=case, area=area, tracker=row, column=col, published=a, rerun=b, status=status))
        if status == "DIFFERS":
            flag(case, area, f"{row}: {col}", a, b, "DIFFERS", note)
    return rows


# ---------------------------------------------------------------- Figure 5 (PR #8)

BUDGET_COLUMNS = {"division_only_cell_budget", "division_only_track_id_budget"}  # kept by current_tables


def fig5_base():
    """figure_5.main()'s table chain up to (not including) current_tables, which reads CURRENT."""
    census, checks, partial, accounting, _ = load_tables()
    review_comparison_tables(checks, partial)
    census, accounting, reviewed = completed_review_tables(census, accounting)
    expanded_review_tables(reviewed, checks)
    census, accounting, joint = joint_review_tables(census, accounting, reviewed, checks)
    return census, accounting, joint


def fig5_chain(base, folder, build):
    """current_tables with CURRENT = folder (an absolute path wins over repo_root()/DATA), then the 44 numbers."""
    census, accounting, joint = base
    lrf.CURRENT = str(folder)
    try:
        census, accounting, current = lrf.current_tables(census.copy(), accounting.copy(), joint)
    except (ValueError, KeyError) as exc:  # current_tables' refusals (and a receipt without code_sha)
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        lrf.CURRENT = "rejoin_fix_full_2026-10-22"
    build.mkdir(parents=True, exist_ok=True)
    census.to_csv(build / "census.csv", index=False)
    population_balance(census).to_csv(build / "population_balance.csv", index=False)
    for name in ("current_exclusion_summary", "joint_curated_checks", "joint_review_metrics"):
        current[name].to_csv(build / f"{name}.csv", index=False)
    return check_pr8.computed(build), None


def fig5_guard_free(base, candidate, frozen_values):
    """The BFS-side legend numbers from the same library calls as current_tables, without its refusals."""
    census, _, _ = base
    prior, _ = load_json(ARCHIVE["BFS rerun"][0])
    excluded = read_table(REVIEW / "comparison_exclusions.csv").query("tracker == 'BFS rerun'")
    bfs, audit, _ = transfer_exclusions(prior, candidate, excluded)
    new_census, _ = derive_census(bfs, (), 5)
    census = census.copy()
    windows_equal = census.timepoint.tolist() == new_census.timepoint.tolist()
    for column in new_census:
        if column not in BUDGET_COLUMNS:
            census[column] = new_census[column].to_numpy()
    metric, _ = score_events(bfs, read_table(REVIEW / "corrected_reference_windows.csv"))
    follow = lrf.followup_scores(bfs, read_table(REJOIN / "followup_reference.csv"))
    balance = population_balance(census).set_index("tracker").loc["BFS"]
    links, link_result = daughter_audit(candidate)
    v = dict(frozen_values)  # HOCT and the reviewed budgets do not depend on the BFS run
    v.update({
        ("BFS", "retained_track_ids"): census.cumulative_track_ids.iloc[-1],
        ("BFS", "raw_track_ids"): len(candidate["tracks"]),
        ("BFS", "removed_noncell_ids"): len(candidate["tracks"]) - len(bfs["tracks"]),
        ("BFS", "division_checks_passed"): metric["true_positive_checks"],
        ("BFS", "division_checks_total"): metric["reviewed_positive_checks"],
        ("BFS", "followup_checks_passed"): int(follow.passed.sum()),
        ("BFS", "followup_checks_total"): len(follow),
        ("BFS", "false_division_checks_passed"): metric["true_negative_checks"],
        ("BFS", "false_division_checks_total"): metric["reviewed_negative_checks"],
        ("BFS", "predicted_divisions_reviewed"): metric["predicted_divisions"],
        ("BFS", "true_positive"): metric["true_positive_checks"],
        ("BFS", "false_negative"): metric["false_negative_checks"],
        ("BFS", "false_positive"): metric["false_positive_checks"],
        ("BFS", "true_negative"): metric["true_negative_checks"],
        ("BFS", "precision"): metric["precision"],
        ("BFS", "recall"): metric["recall"],
        ("BFS", "f1"): metric["f1"],
        **{("BFS", col): balance[col] for col in balance.index},
    })  # fmt: skip
    extras = dict(
        tracking_windows_equal=windows_equal,
        exclusions_changed_geometry=int(audit.mapping_status.eq("changed_geometry").sum()),
        exclusions_absent=int(audit.mapping_status.eq("absent").sum()),
        excluded_observations=int(audit.applied.sum()),
        unreviewed_prediction_parents=metric["unreviewed_prediction_parents"],
        followup_failed=" | ".join(follow.loc[~follow.passed, "case_id"]),
        **link_result,
    )
    return v, extras, links


def compare_fig5(case, values, expected, label):
    rows = []
    for r in expected.itertuples():
        got = values.get((r.tracker, r.quantity))
        if got is None:
            status = "MISSING"
        elif r.decimals:
            status = (
                "equal"
                if round(float(got), int(r.decimals)) == round(float(r.expected), int(r.decimals))
                else "DIFFERS"
            )
        else:
            status = "equal" if float(got) == float(r.expected) else "DIFFERS"
        rows.append(
            dict(
                case=case,
                source=label,
                panel=r.panel,
                tracker=r.tracker,
                quantity=r.quantity,
                published=r.expected,
                rerun=got,
                status=status,
            )
        )
    return rows


# ---------------------------------------------------------------- object-level diff (track-id free)


def graph(raw):
    """Detections, links, divisions, later starts and early ends, keyed by (timepoint, segmentation object id)."""
    key = lambda r: (int(r["timepoint"]), int(r.get("object_id", r["label_id"])))  # noqa: E731
    tracks = {t: sorted(rows, key=lambda r: int(r["timepoint"])) for t, rows in raw["tracks"].items()}
    first_t = min(int(r["timepoint"]) for rows in tracks.values() for r in rows)
    last_t = max(int(r["timepoint"]) for rows in tracks.values() for r in rows)
    det = {
        key(r): (r.get("area"), tuple(round(float(c), 3) for c in r["centroid"]))
        for rows in tracks.values()
        for r in rows
    }
    links, divisions, starts, ends = set(), set(), set(), set()
    for rows in tracks.values():
        links |= {(key(a), key(b)) for a, b in pairwise(rows)}
        children = [c for c in {int(c) for r in rows for c in (r.get("children_ids") or [])} if str(c) in tracks]
        for c in children:
            links.add((key(rows[-1]), key(tracks[str(c)][0])))
        if len(children) >= 2:
            divisions.add((key(rows[-1]), tuple(sorted(key(tracks[str(c)][0]) for c in children))))
        if rows[0].get("parent_id") in (None, 0, -1, "") and int(rows[0]["timepoint"]) > first_t:
            starts.add(key(rows[0]))
        if not children and int(rows[-1]["timepoint"]) < last_t:
            ends.add(key(rows[-1]))
    terminal = sum(1 for rows in tracks.values() for r in rows if r.get("terminal_merge"))
    return dict(
        det=det, links=links, divisions=divisions, starts=starts, ends=ends, tracks=len(tracks), terminal_merge=terminal
    )


def rekey(g, mapping):
    """Rename detection keys (relabelled objects) throughout one graph."""
    m = lambda k: mapping.get(k, k)  # noqa: E731
    return dict(
        g,
        det={m(k): v for k, v in g["det"].items()},
        links={(m(x), m(y)) for x, y in g["links"]},
        divisions={(m(p), tuple(sorted(m(c) for c in cs))) for p, cs in g["divisions"]},
        starts={m(k) for k in g["starts"]},
        ends={m(k) for k in g["ends"]},
    )


def object_diff(new, old):
    """Graph difference keyed by (timepoint, object id). A detection whose object id changed but whose frame, area
    and centroid did not (merge/split steps renumber labels; fig5_main had 2) counts as relabelled, not added/removed."""
    a, b = graph(new), graph(old)
    by_geometry = {}
    for k in set(b["det"]) - set(a["det"]):
        by_geometry.setdefault((k[0], b["det"][k]), []).append(k)
    relabel = {}
    for k in set(a["det"]) - set(b["det"]):
        hits = by_geometry.get((k[0], a["det"][k]), [])
        if len(hits) == 1:
            relabel[k] = hits[0]
    a = rekey(a, relabel)
    shared = set(a["det"]) & set(b["det"])

    def delta(name):
        return dict(added=sorted(a[name] - b[name]), removed=sorted(b[name] - a[name]))

    out = dict(
        tracks=dict(rerun=a["tracks"], original=b["tracks"]),
        detections=dict(
            rerun=len(a["det"]),
            original=len(b["det"]),
            added=sorted(set(a["det"]) - set(b["det"])),
            removed=sorted(set(b["det"]) - set(a["det"])),
            geometry_changed=sorted(k for k in shared if a["det"][k] != b["det"][k]),
            relabelled=sorted(relabel.items()),
        ),
        links=dict(rerun=len(a["links"]), original=len(b["links"]), **{k: len(v) for k, v in delta("links").items()}),
        divisions=delta("divisions"),
        later_parentless_starts=delta("starts"),
        ends_without_children=delta("ends"),
        terminal_merge_records=dict(rerun=a["terminal_merge"], original=b["terminal_merge"]),
    )
    out["identical_graph"] = not any(
        [
            out["detections"]["added"],
            out["detections"]["removed"],
            out["detections"]["geometry_changed"],
            out["links"]["added"],
            out["links"]["removed"],
        ]
    )
    return out


# ---------------------------------------------------------------- per case


def check_receipt(case, spec, d):
    receipt = json.loads((d / "run_receipt.json").read_text())
    checks = {
        "status complete": receipt.get("status") == "complete",
        f"code_sha {spec['code'][:9]}": receipt.get("code_sha") == spec["code"],
        "bfs2 imported from the tree under test": str(receipt.get("bfs_import", "")).startswith(TREES[spec["code"]]),
        "200 input masks hash-checked": receipt.get("input_mask_check", {}).get(
            "equal", receipt.get("input_mask_check", {}).get("inside")
        )
        == 200,
        "tree unchanged by the run": receipt.get("tree_unchanged", True) is True,
        "200 tracked TIFFs consistent with the JSON": receipt.get("mask_json_consistency", {}).get("frames_consistent")
        == 200,
    }
    if receipt.get("parameters", {}).get("written_csv_equals"):
        checks["run CSV equals the original run's"] = (
            receipt["parameters"]["written_csv_sha256"] == receipt["parameters"]["written_csv_equals"]
        )
    for name, ok in checks.items():
        if not ok:
            flag(case, "receipt", name, "true", "false", "FAILED")
    log = T / f"{case}.run.log"
    profile = (
        [line.strip() for line in log.read_text(errors="replace").splitlines() if "Tracking profile" in line]
        if log.exists()
        else []
    )
    env = receipt.get("environment", {})
    return receipt, dict(
        checks=checks,
        tracking_profile_lines=profile,
        python=env.get("python", "").split()[0] if env else None,
        packages=env.get("packages"),
        elapsed_seconds=receipt.get("elapsed_seconds"),
        output=receipt.get("output"),
        deviations=receipt.get("parameters", {}).get("deviations_from_original"),
    )


def run_scorer(case, spec, json_path, out):
    """scripts/compare_tracking_merge_fix.py exactly as the fix runs were scored; outputs compared with the frozen folder."""
    if out.exists():
        shutil.rmtree(out)
    cmd = [
        sys.executable,
        "-B",
        str(FIG / "scripts/compare_tracking_merge_fix.py"),
        "--candidate-json",
        str(json_path),
        "--label",
        ARCHIVE_LABEL[spec["frozen"]],
        "--output",
        str(out),
    ]
    if spec["baseline"]:
        cmd += ["--baseline-metrics", str(spec["baseline"])]
    env = {
        "PYTHONPATH": str(FIG / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PATH": "/usr/bin:/bin",
    }
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=out.parent)
    (out.parent / "scorer.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        flag(
            case,
            "scorer",
            "compare_tracking_merge_fix.py",
            "exit 0",
            f"exit {proc.returncode}",
            "FAILED",
            proc.stderr[-300:],
        )
        return {}
    files = {}
    for name in SCRIPT_OUTPUTS:
        mine, frozen = out / name, spec["frozen"] / name
        if name.endswith(".gz"):
            equal = gzip.decompress(mine.read_bytes()) == gzip.decompress(frozen.read_bytes())
        else:
            equal = mine.read_bytes() == frozen.read_bytes()
        files[name] = "identical" if equal else "DIFFERS"
        if not equal:
            flag(case, "scorer outputs", name, f"frozen {spec['frozen'].name}", "differs", "DIFFERS")
    return files


ARCHIVE_LABEL = {REJOIN: "BFS rejoin fix", MERGE: "BFS merge fix"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=T / "compare")
    ap.add_argument(
        "--case-dir",
        action="append",
        default=[],
        metavar="CASE=DIR",
        help="testing only: read CASE from DIR instead of tables3/CASE (e.g. an original run folder)",
    )
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    case_dirs = {c: T / c for c in CASES} | dict(item.split("=", 1) for item in a.case_dir)
    case_dirs = {c: Path(p) for c, p in case_dirs.items()}
    summary = dict(
        figures_repo=dict(
            path=str(FIG),
            head=subprocess.run(
                ["git", "-C", str(FIG), "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            dirty=bool(
                subprocess.run(
                    ["git", "-C", str(FIG), "status", "--porcelain", "--untracked-files=no"],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            ),
        ),
        python=sys.version.split()[0],
        pandas=pd.__version__,
        selftest={},
        cases={},
    )

    # ---- references
    published_text = PUBLISHED_S3.read_text()
    assert sha256(PUBLISHED_S3) == PUBLISHED_S3_SHA, f"{PUBLISHED_S3} is not the published Table S3"
    published = pd.read_csv(PUBLISHED_S3, keep_default_na=False).set_index("tracker")
    expected = pd.read_csv(EXPECTED_PR8)
    archived = {row: load_json(path) for row, (path, _) in ARCHIVE.items()}
    for row, (_, digest) in ARCHIVE.items():
        assert archived[row][1] == digest, f"archived {row} JSON hash changed"

    # ---- self-test
    st = summary["selftest"]
    st["table_s3_rebuilds_published_bytes"] = table_s3().to_csv(index=False) == published_text
    s3_self, published_audit = [], {}
    for row in ARCHIVE:
        mine, stats, published_audit[row] = s3_row(archived[PRIOR_OF[row]][0], archived[row][0], row)
        s3_self += compare_s3("selftest", row, published.loc[row], mine)
    st["s3_rows_from_archived_json"] = all(r["status"].startswith("equal") for r in s3_self)
    base = fig5_base()
    frozen_values, err = fig5_chain(base, REJOIN, out / "selftest/fig5_tables")
    st["fig5_chain_frozen_error"] = err
    rows = compare_fig5("selftest", frozen_values or {}, expected, "chain")
    st["fig5_chain_frozen_44"] = f"{sum(r['status'] == 'equal' for r in rows)}/{len(expected)}"
    gf, _, _ = fig5_guard_free(base, archived["BFS rejoin fix"][0], frozen_values or {})
    gf_rows = compare_fig5("selftest", gf, expected, "guard-free")
    st["fig5_guard_free_frozen_44"] = f"{sum(r['status'] == 'equal' for r in gf_rows)}/{len(expected)}"
    selftest_ok = (
        st["table_s3_rebuilds_published_bytes"]
        and st["s3_rows_from_archived_json"]
        and st["fig5_chain_frozen_44"] == st["fig5_guard_free_frozen_44"] == f"{len(expected)}/{len(expected)}"
    )
    st["passed"] = selftest_ok
    fig5_rows, s3_rows = rows + gf_rows, list(s3_self)
    if not selftest_ok:
        flag("selftest", "selftest", "machinery reproduces the published values", "true", json.dumps(st), "FAILED")

    # ---- reruns
    shas, s3_main = {}, {}
    for case, spec in CASES.items():
        d = case_dirs[case]
        info = summary["cases"].setdefault(case, dict(s3_row=spec["row"]))
        if not (d / "DONE").exists():
            info["status"] = (
                "not run"
                if not (d / "run_receipt.json").exists()
                else json.loads((d / "run_receipt.json").read_text()).get("status")
            )
            flag(case, "run", "DONE", "present", info["status"], "NOT RUN")
            continue
        receipt, info["receipt"] = check_receipt(case, spec, d)
        found = sorted([*(d / "tracked").glob("*/tracking_data.json"), *(d / "tracked").glob("*/*/tracking_data.json")])
        assert len(found) == 1, f"{case}: expected one tracking_data.json under {d / 'tracked'}, found {found}"
        json_path = found[0]
        candidate, digest = load_json(json_path)
        shas[case] = digest
        original_row = spec["row"]
        info["tracking_json"] = dict(
            path=str(json_path),
            sha256=digest,
            original_sha256=ARCHIVE[original_row][1],
            byte_identical_to_published_run=digest == ARCHIVE[original_row][1],
            raw_track_ids=len(candidate["tracks"]),
        )
        if digest != ARCHIVE[original_row][1]:
            flag(case, "tracking_data.json", f"sha256 vs {original_row}", ARCHIVE[original_row][1], digest, "DIFFERS")
        # object-level diffs: against the row's own published run, and (2.37.2 masks) against the Figure 5 run
        refs = {original_row: archived[original_row][0]}
        if spec["masks"] == "rerun":
            refs["BFS rejoin fix"] = archived["BFS rejoin fix"][0]
        elif D41_PUBMASKS.exists():
            refs["main d41ef7154 published-masks arm"] = load_json(D41_PUBMASKS)[0]
        info["object_diff"] = {}
        for ref_name, ref in refs.items():
            diff = object_diff(candidate, ref)
            info["object_diff"][ref_name] = {
                k: (
                    v
                    if k != "detections"
                    else {kk: (vv if not isinstance(vv, list) else len(vv)) for kk, vv in v.items()}
                )
                for k, v in diff.items()
            }
            (out / case).mkdir(parents=True, exist_ok=True)
            (out / case / f"object_diff_vs_{re.sub(r'[^A-Za-z0-9]+', '_', ref_name)}.json").write_text(
                json.dumps(diff, indent=1, default=str)
            )
            if not diff["identical_graph"] or diff["divisions"]["added"] or diff["divisions"]["removed"]:
                flag(
                    case,
                    "object graph",
                    f"vs {ref_name}",
                    "identical",
                    f"det +{len(diff['detections']['added'])}/-{len(diff['detections']['removed'])}/geom {len(diff['detections']['geometry_changed'])}; "
                    f"links +{diff['links']['added']}/-{diff['links']['removed']}; divisions +{len(diff['divisions']['added'])}/-{len(diff['divisions']['removed'])}; "
                    f"later starts +{len(diff['later_parentless_starts']['added'])}/-{len(diff['later_parentless_starts']['removed'])}; "
                    f"ends +{len(diff['ends_without_children']['added'])}/-{len(diff['ends_without_children']['removed'])}",
                    "DIFFERS",
                )
        # Table S3 row
        mine, stats, audit = s3_row(archived[PRIOR_OF[original_row]][0], candidate, original_row)
        info["s3_stats"] = stats
        own_note = (
            ""
            if original_row == "BFS rejoin fix"
            else "row made by older code; on main this case resolves to the Fig 5 run's request"
        )
        s3_rows += compare_s3(case, original_row, published.loc[original_row], mine, note=own_note)
        if spec["masks"] == "rerun" and original_row != "BFS rejoin fix":
            # On main cases 1-3 are one TrackingRequest, so each is also held to the Figure 5 run's row.
            mine_fix, _, _ = s3_row(archived["BFS rerun"][0], candidate, "BFS rejoin fix")
            s3_rows += compare_s3(
                case, "BFS rejoin fix", published.loc["BFS rejoin fix"], mine_fix, area="Table S3 vs Fig 5 run"
            )
            if digest != ARCHIVE["BFS rejoin fix"][1]:
                flag(
                    case,
                    "tracking_data.json",
                    "sha256 vs BFS rejoin fix (Fig 5 run)",
                    ARCHIVE["BFS rejoin fix"][1],
                    digest,
                    "DIFFERS",
                )
        if case != "T3_5_ctl_rejoin_fix_8ec5ffe75" and original_row not in s3_main:
            s3_main[original_row] = mine
        if not stats["score_events_and_corrected_comparison_definitions_agree"]:
            flag(
                case,
                "Table S3",
                "scoring definitions disagree (unreviewed calls or >2 children)",
                "agree",
                "disagree",
                "REVIEW",
            )
        review = []
        if mine["unreviewed_prediction_parents"]:
            review.append(
                dict(
                    kind="division outside every reviewed window",
                    detail=mine["unreviewed_prediction_parents"],
                    blocks_figure=spec["masks"] == "rerun",
                )
            )
        before = published_audit[original_row]  # the published run's own transfer (rejoin: 1 absent, T230/object 2)
        known = (
            {(int(r.timepoint), int(r.object_id), r.mapping_status) for r in before.itertuples()}
            if len(before)
            else set()
        )
        for r in audit.itertuples() if len(audit) else []:
            if (
                r.mapping_status != "unchanged_object"
                and (int(r.timepoint), int(r.object_id), r.mapping_status) not in known
            ):
                review.append(
                    dict(
                        kind=f"reviewed noncell observation {r.mapping_status}",
                        detail=f"T{r.timepoint} object {r.object_id} (old track {r.previous_track_id})",
                        blocks_figure=r.mapping_status == "changed_geometry",
                    )
                )
        for ref_name, diff in info["object_diff"].items():
            if ref_name != original_row:
                continue
            for k in diff["later_parentless_starts"]["added"]:
                review.append(
                    dict(
                        kind="new later parentless start (bead/debris or real fragment?)",
                        detail=f"T{k[0]} object {k[1]}",
                        blocks_figure=False,
                    )
                )
            for k in diff["ends_without_children"]["added"]:
                review.append(
                    dict(
                        kind="new end without children (apoptosis budget?)",
                        detail=f"T{k[0]} object {k[1]}",
                        blocks_figure=False,
                    )
                )
        # Figure 5 (2.37.2 masks only: the PR #8 figure tracks those)
        if spec["masks"] == "rerun":
            files = run_scorer(case, spec, json_path, out / case / "fig5_current")
            info["scorer_outputs_vs_frozen"] = files
            folder = out / case / "fig5_current"
            if case == "T3_1_rejoin_fix_main" and files:
                # Figure 1 panel C reads exactly these two files of the Figure 5 run (fig1_platform guide).
                fig1 = {name: (sha256(folder / name), want) for name, want in FIG1_INPUTS.items()}
                summary["figure1_inputs"] = {
                    k: dict(rerun=a, published=b, identical=a == b) for k, (a, b) in fig1.items()
                }
                for name, (got, want) in fig1.items():
                    if got != want:
                        flag(case, "Figure 1 inputs", name, want, got, "DIFFERS", "Figure 1 panel C must be re-staged")
            if files:
                shutil.copy2(d / "run_receipt.json", folder / "run_receipt.json")
                shutil.copy2(REJOIN / "followup_reference.csv", folder / "followup_reference.csv")
                values, err = fig5_chain(base, folder, out / case / "fig5_tables")
            else:
                values, err = None, "scorer failed"
            info["fig5_chain_refused"] = err
            if err:
                flag(case, "Figure 5", "figure build guard (current_tables)", "builds", err, "REFUSED")
            gf, extras, links = fig5_guard_free(base, candidate, frozen_values or {})
            links.to_csv(out / case / "daughter_link_audit.csv", index=False)
            info["fig5_extras"] = extras
            if not extras["tracking_windows_equal"]:
                flag(case, "Figure 5 checks", "tracking windows (T100-T299)", True, False, "DIFFERS")
            if files:  # the scorer's receipt, field by field, against the frozen run's (rejoin: 374 raw, 354 kept, 1153/1/0 ...)
                new = json.loads((folder / "comparison_receipt.json").read_text())
                old = json.loads((spec["frozen"] / "comparison_receipt.json").read_text())
                info["comparison_receipt"] = new
                for key in sorted(set(new) | set(old)):
                    if key != "candidate_sha256" and new.get(key) != old.get(key):
                        flag(case, "comparison_receipt.json", key, old.get(key), new.get(key), "DIFFERS")
            if extras["followup_failed"]:
                review.append(
                    dict(kind="follow-up check failed", detail=extras["followup_failed"], blocks_figure=False)
                )
            if not extras["exact_reviewed_parent_daughter_links_correct"]:
                review.append(
                    dict(
                        kind="reviewed T210 parent->daughter links not reproduced",
                        detail="see daughter_link_audit.csv",
                        blocks_figure=True,
                    )
                )
            for source, vals in (("chain", values), ("guard-free", gf)):
                if vals is None:
                    continue
                rows = compare_fig5(case, vals, expected, source)
                fig5_rows += rows
                info[f"fig5_{source}"] = f"{sum(r['status'] == 'equal' for r in rows)}/{len(expected)}"
                for r in rows:
                    if r["status"] != "equal" and source == "guard-free":
                        flag(
                            case,
                            "Figure 5",
                            f"{r['panel']} {r['tracker']} {r['quantity']}",
                            r["published"],
                            r["rerun"],
                            r["status"],
                        )
            if values is not None and any(
                values.get(k) != gf.get(k) and same(values.get(k), gf.get(k)) == "DIFFERS" for k in values
            ):
                flag(case, "Figure 5", "chain and guard-free numbers disagree", "agree", "disagree", "FAILED")
            audit_path = d / "case_voxel_audit.json"
            if audit_path.exists():
                mine_vox = {x["role"]: x for x in json.loads(audit_path.read_text())}
                for x in json.loads((REJOIN / "case_voxel_audit.json").read_text()):
                    y = mine_vox.get(x["role"], {})
                    for col in (
                        "source_object_id",
                        "source_voxels",
                        "correct_track_voxels_within_source",
                        "total_candidate_track_voxels",
                        "source_coverage",
                    ):
                        if same(x[col], y.get(col)) == "DIFFERS":
                            flag(case, "T210 voxel audit", f"{x['role']} {col}", x[col], y.get(col), "DIFFERS")
        info["review_queue"] = review
        if review:
            pd.DataFrame(review).to_csv(out / case / "needs_review.csv", index=False)
            for r in review:
                flag(
                    case,
                    "human review",
                    r["kind"],
                    "",
                    r["detail"],
                    "REVIEW",
                    "blocks the figure build" if r["blocks_figure"] else "advisory",
                )

    # ---- determinism across reruns of one request
    present = {c: shas[c] for c in SAME_REQUEST if c in shas}
    summary["determinism"] = dict(cases=present, one_json=len(set(present.values())) <= 1)
    if len(set(present.values())) > 1:
        flag(
            "determinism",
            "tracking_data.json",
            " / ".join(present),
            "one sha256",
            json.dumps(present),
            "DIFFERS",
            "the three cases resolve to one TrackingRequest (only GPU fields differ)",
        )
    if "T3_5_ctl_rejoin_fix_8ec5ffe75" in shas:
        summary["control"] = dict(
            sha256=shas["T3_5_ctl_rejoin_fix_8ec5ffe75"],
            reproduces_fig5_json=shas["T3_5_ctl_rejoin_fix_8ec5ffe75"] == ARCHIVE["BFS rejoin fix"][1],
            meaning="8ec5ffe75 in today's env: equal -> any main difference is code; different -> the env alone changes tracking",
        )

    # ---- Table S3 on main: the published table with each BFS row replaced by its main rerun (HOCT is not BFS code)
    table = pd.read_csv(PUBLISHED_S3, keep_default_na=False)
    table["source"] = "published (not rerun: not BFS code)"
    for i, row in table.iterrows():
        if row.tracker in s3_main:
            for col, v in s3_main[row.tracker].items():
                table.at[i, col] = v
            table.at[i, "source"] = "BFS main df2b8ce56 rerun"
        elif row.tracker != "HOCT":
            table.at[i, "source"] = "NOT RERUN YET (published values)"
    table.to_csv(out / "table_S3_main.csv", index=False)
    pd.DataFrame(s3_rows).to_csv(out / "table_S3_side_by_side.csv", index=False)
    pd.DataFrame(fig5_rows).to_csv(out / "fig5_numbers_side_by_side.csv", index=False)
    pd.DataFrame(DIFFS, columns=["case", "area", "item", "published", "rerun", "status", "note"]).to_csv(
        out / "differences.csv", index=False
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_markdown(out, summary)
    print((out / "summary.md").read_text())
    if not selftest_ok:
        sys.exit(2)
    sys.exit(1 if DIFFS else 0)


def write_markdown(out, s):
    L = [
        "# Figure 5 / Table S3 on BFS main: rerun vs published",
        "",
        f"figures repo {s['figures_repo']['head'][:9]} (dirty={s['figures_repo']['dirty']}), python {s['python']}, pandas {s['pandas']}",
        "",
        "## Self-test (the comparison machinery on the archived runs)",
        "",
    ]
    L += [f"- {k}: {v}" for k, v in s["selftest"].items()]
    L += [
        "",
        "## Cases",
        "",
        "| case | S3 row | status | JSON = published run | S3 row | Fig 5 (chain / guard-free) | review items |",
        "|---|---|---|---|---|---|---|",
    ]
    for case, info in s["cases"].items():
        if "tracking_json" not in info:
            L.append(f"| {case} | {info['s3_row']} | {info.get('status')} | | | | |")
            continue
        s3 = [d for d in DIFFS if d["case"] == case and d["area"] == "Table S3" and d["status"] == "DIFFERS"]
        L.append(
            f"| {case} | {info['s3_row']} | complete | {info['tracking_json']['byte_identical_to_published_run']} | "
            f"{'equal' if not s3 else f'{len(s3)} columns differ'} | {info.get('fig5_chain', info.get('fig5_chain_refused') or '-')} / {info.get('fig5_guard-free', '-')} | {len(info.get('review_queue', []))} |"
        )
    L += [
        "",
        f"Figure 1 panel C inputs (case 1): {s.get('figure1_inputs', 'case 1 not run')}",
        f"Determinism (cases 1-3, one TrackingRequest): {s.get('determinism')}",
        f"Control: {s.get('control', 'not run')}",
        "",
        f"## Every flagged item ({len(DIFFS)}; also differences.csv)",
        "",
        "| case | area | item | published | rerun | status | note |",
        "|---|---|---|---|---|---|---|",
    ]
    L += [
        f"| {d['case']} | {d['area']} | {d['item']} | {d['published']} | {str(d['rerun'])[:160]} | {d['status']} | {d['note']} |"
        for d in DIFFS
    ]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
