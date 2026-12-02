"""From graded batch-QC numbers to plain-language recommendations, each one verified.

:func:`recommend` runs ordered symptom -> remedy rules over a
:class:`~bfs2.analytics.batch_qc.types.BatchQCReport`. Every rule that fires
returns a :class:`~bfs2.analytics.batch_qc.types.Recommendation` that names the
exact transform and its parameters, the numbers that triggered it, what it is
expected to change, and what it cannot fix. Upstream fixes come first: a
feature-level correction only hides a preprocessing or design problem.

1. **Confounded design** -- batch goes with biology (Cramér's V at or above
   ``rubric.confounding_v_high``), or a shifted group cannot be attributed:
   no automatic correction; image a shared reference well in every batch.
2. **Processing differs** -- the preprocessing chain, BFS version or config
   differs between batches; or a channel whose acquisition settings are the
   same in every batch still shifts on a denoised chain.
3. **Black reference** differs or is missing in a batch.
4. **Processing-suspect features** (missing, all-zero or constant in a batch,
   extreme shift) and **zero-inflated features**: never normalised.
5. **Batches too small** to estimate a correction from.
6. **Feature correction** for each technical intensity group, chosen from the
   candidates :func:`evaluate_corrections` measured.
7. **Harmony** (GPL, opt-in only, never imported) when batches stay separable
   after the best feature-level correction.
8. **Segmentation drift** -- morphology/density shifts on bridges, unit-count
   outliers, missing volumes: re-segment; features cannot repair masks.
9. **Between-unit** groups: no correction, the wells differ, not the imaging.

**Verification** (:func:`evaluate_corrections`). A correction can remove every
per-feature shift and still make batches *more* separable: on the laser set's
denoised chain per-batch robust z drove iLISI 0.51 -> 0.17 and classifier
skill 0.41 -> 0.57. So each candidate is applied to the QC sample and the
group is measured again; candidates are ranked by, in order: no harm (mixing
and biology not worse), residual improved, residual grade
(bridge eps2 when bridge units exist, otherwise median eps2), classifier-skill
grade, then the gentler method.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from bfs2.analytics.batch_qc.corrections import correct
from bfs2.analytics.batch_qc.design import bridge_residuals
from bfs2.analytics.batch_qc.metrics import (
    batch_labels,
    epsilon_squared,
    group_kind,
    group_name,
    numeric_values,
    ordered_batches,
    processing_suspects,
    sample_per_batch,
    univariate_stats,
)
from bfs2.analytics.batch_qc.mixing import mixing_metrics
from bfs2.analytics.batch_qc.severity import grade, grade_rank
from bfs2.analytics.batch_qc.types import (
    BatchQCReport,
    BridgeUnit,
    FeatureStat,
    GroupStat,
    Recommendation,
    SeverityRubric,
    _Contract,
    _jsonable,
)
from bfs2.classification.batch_normalization import MIN_ROWS_FOR_BATCH_STATS

logger = logging.getLogger(__name__)

# A correction may not make the batches more separable than this, in
# classifier skill or iLISI (both on a 0..1 scale).
MIXING_TOLERANCE = 0.05
# A correction may not change the within-batch separation of the biology
# column by more than this fraction.
BIOLOGY_TOLERANCE = 0.20
# A feature whose eps2 rises by more than this (to at least mild) is listed
# as made worse.
WORSENED_EPS2_DELTA = 0.01

TECHNICAL_ATTRIBUTIONS = ("technical-confirmed", "technical-likely")
# Methods that fit the whole feature matrix and need a value in every cell.
_WHOLE_MATRIX_METHODS = ("combat", "sphering")
# Every method correction_candidates can propose; the control-based ones only when the report has controls.
_CANDIDATE_METHODS = ("robust_z", "ratio_median", "quantile", "combat")
_CONTROL_CANDIDATE_METHODS = ("control_robust_z", "ratio_control", "sphering")
_MAX_LISTED = 8
_NO_BLACK_REFERENCE = "(none)"
# No source recorded the black reference (bfs2.io.batch_metadata leaves it missing): not "(none)".
_UNKNOWN_BLACK_REFERENCE = "(unknown)"
# Reprocessing commands; ``--output_dir`` because bfs batch writes to ./project without it.
_BATCH_COMMAND = (
    'bfs batch "<project>/configs/processing_parameters.csv" "<project>/paths_csv/<file list>.csv" '
    '--output_dir "<project>"'
)
_PROCESSING_COLUMNS = {
    "Metadata_FeatureChain": "preprocessing chain",
    "Metadata_BFSVersion": "BFS version",
    "Metadata_ConfigHash": "processing configuration",
}
_HARMONY_CAVEAT = (
    "Harmony (harmonypy) is GPL-3.0 and is not installed with BFS2: it is an opt-in extra you install yourself "
    "(pip install 'bfs2[harmony]'). BFS2 never imports it unless you ask for it."
)
Shell = Literal["posix", "powershell"]
#: The shell the printed commands are quoted for: PowerShell on Windows, a POSIX shell (bash, zsh) elsewhere.
COMMAND_SHELL: Shell = "powershell" if os.name == "nt" else "posix"
# A PowerShell (and cmd.exe) argument that needs no quotes: no space, comma (an array), @, $, quote, ; or & ...
_BARE_ARGUMENT = re.compile(r"[A-Za-z0-9_./\\:=+-]+")
# What a PowerShell double-quoted string expands or ends on, typographic double quotes included.
_POWERSHELL_EXPANDS = frozenset('$`"“”„')
# What ends a PowerShell single-quoted string: ' and its typographic forms, each written twice to be literal.
_POWERSHELL_SINGLE_QUOTES = frozenset("'‘’‚‛")
# Windows PowerShell 5.1 (any PowerShell before 7.3) passes a program its arguments the legacy way: it drops an
# empty one, strips the double quotes in one, and wraps one holding whitespace in double quotes without escaping
# a trailing backslash, which then escapes the closing quote. PowerShell 7.3+ with $PSNativeCommandArgumentPassing
# set to 'Legacy' drops and strips the same way (it passes a trailing backslash as written). No quoting passes these
# both ways, and 7.3+ otherwise passes every argument as written, so a command holding such a value ends with this
# PowerShell comment.
_LEGACY_POWERSHELL_NOTE = (
    "# needs PowerShell 7.3 or later, with $PSNativeCommandArgumentPassing not 'Legacy': Windows PowerShell 5.1 "
    "and the Legacy mode drop an empty value and strip double quotes, and 5.1 misreads a trailing backslash"
)
# What cmd.exe reads specially even inside double quotes (its %VAR% and !VAR! variables) or outside them (the
# & | < > operators and the ^ escape), and what PowerShell expands ($ and the backtick): a printed value holding
# none of them, nor a double quote, reaches the program alike from either shell.
_CMD_SPECIAL = frozenset('"%!^&|<>$`')
# One word of a printed command: a single-quoted (PowerShell) value, a double-quoted one, or a bare word.
_PRINTED_WORD = re.compile(r"'(?:[^']|'')*'|\"[^\"]*\"|\S+")


# ---------------------------------------------------------------------------- contracts


@dataclass(frozen=True)
class CorrectionCandidate(_Contract):
    """One correction to try on one feature group, and why it is a candidate."""

    method: str
    group: str
    columns: tuple[str, ...]
    covariates: tuple[str, ...] = ()
    use_controls: bool = False
    reason: str = ""


@dataclass(frozen=True)
class CorrectionEvaluation(_Contract):
    """A candidate correction applied to the QC sample, and the group measured again.

    ``before``/``after`` hold ``eps2_median``, ``bridge_residual``,
    ``classifier_skill``, ``ilisi`` and ``biology_eps2`` (within-batch eps2 of
    the biology column, the biology a correction must keep), measured on every
    column any candidate of the group corrects: ``columns`` are the ones this
    candidate corrected, the rest are measured unchanged. ``residual_metric``
    names the number the correction is judged on: the bridge residual when
    bridge units exist, otherwise the median eps2. ``rank`` is 1 for the best
    candidate of its group; a candidate that failed has an ``error`` and no rank.
    """

    method: str
    group: str
    columns: tuple[str, ...]
    options: dict[str, Any] = field(default_factory=dict)
    residual_metric: str = "bridge_residual"
    before: dict[str, float | None] = field(default_factory=dict)
    after: dict[str, float | None] = field(default_factory=dict)
    resolved: bool = False
    improved: bool = False
    harms: tuple[str, ...] = ()
    worsened_features: tuple[str, ...] = ()
    error: str | None = None
    rank: int | None = None
    seconds: float = 0.0

    @property
    def recommendable(self) -> bool:
        """Ran, made nothing worse, and reduced the residual."""
        return self.error is None and not self.harms and self.improved


# ---------------------------------------------------------------------------- small helpers


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _listed(items: Sequence[Any], limit: int = _MAX_LISTED) -> str:
    shown = ", ".join(str(i) for i in items[:limit])
    return shown + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _median(values: Sequence[float | None]) -> float | None:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(finite)) if finite else None


def shell_quote(value: str, shell: Shell | None = None) -> str:
    """``value`` as one argument that ``shell`` (default :data:`COMMAND_SHELL`) passes on exactly as written.

    POSIX: :func:`shlex.quote`, single quotes inside which nothing expands. PowerShell: a bare word
    when the value holds only plain characters; else double quotes when it holds nothing PowerShell
    expands or ends a string on (``$``, a backtick, a double quote), a form cmd.exe (the BFS2 Command
    Line shortcut) reads the same way unless the value holds one of its own special characters
    (:func:`command_shell_label` names the shell a command is for); else single quotes, inside which
    PowerShell expands nothing, with each single quote doubled. Never a double quote around ``$(...)``:
    bash and PowerShell both run it. The ``bfs`` commands take their text options as typed
    (``bfs2.cli_parity``), so a value such as ``1.50`` needs no escaping for Fire. PowerShell passes the
    result to a program as written from 7.3 on; Windows PowerShell 5.1, and 7.3+ with
    ``$PSNativeCommandArgumentPassing = 'Legacy'``, do not for some values, which the commands built here
    note (:data:`_LEGACY_POWERSHELL_NOTE`).
    """
    if (shell or COMMAND_SHELL) == "posix":
        return shlex.quote(value)
    if _BARE_ARGUMENT.fullmatch(value):
        return value
    if not _POWERSHELL_EXPANDS.intersection(value):
        return f'"{value}"'
    return "'" + "".join(ch * 2 if ch in _POWERSHELL_SINGLE_QUOTES else ch for ch in value) + "'"


def _legacy_powershell_changes(value: str) -> bool:
    """Whether Windows PowerShell 5.1 passes ``value`` to a program changed (:data:`_LEGACY_POWERSHELL_NOTE`)."""
    return not value or '"' in value or (value.endswith("\\") and any(ch.isspace() for ch in value))


class _CommandValues:
    """The values of one command: each quoted with :func:`shell_quote`, and kept as typed for :meth:`join`."""

    def __init__(self) -> None:
        self.values: list[str] = []

    def quote(self, value: str) -> str:
        self.values.append(value)
        return shell_quote(value)

    def join(self, words: Sequence[str]) -> str:
        """``words`` as one command, ending in :data:`_LEGACY_POWERSHELL_NOTE` when PowerShell 5.1 would change a value."""
        command = " ".join(words)
        if COMMAND_SHELL == "powershell" and any(map(_legacy_powershell_changes, self.values)):
            return f"{command}  {_LEGACY_POWERSHELL_NOTE}"
        return command


def _cmd_reads_alike(word: str) -> bool:
    """Whether cmd.exe passes the printed ``word`` to a program as PowerShell does."""
    if word.startswith(("'", "#")):  # PowerShell's single quotes and its 5.1 note: cmd.exe passes both on as text
        return False
    quoted = len(word) >= 2 and word[0] == word[-1] == '"'
    inner = word[1:-1] if quoted else word
    # Inside double quotes a trailing backslash escapes the closing quote for the program that reads them.
    return not _CMD_SPECIAL.intersection(inner) and not (quoted and inner.endswith("\\"))


def command_shell_label(command: str) -> str | None:
    """The shell to name above a printed command, or ``None`` when commands are quoted for a POSIX shell.

    On Windows (:data:`COMMAND_SHELL`) they are quoted for PowerShell. cmd.exe, which the BFS2 Command Line
    shortcut opens, keeps single quotes as characters, expands ``%VAR%`` inside double quotes and runs ``&``,
    ``|``, ``<``, ``>`` and ``^``, so such a command is "PowerShell". It is "PowerShell or cmd" when every word
    is a bare word or a double-quoted value holding none of ``" % ! ^ & | < > $`` or a backtick, nor ending
    in a backslash: both shells pass those on as written.
    """
    if COMMAND_SHELL == "posix":
        return None
    return "PowerShell or cmd" if all(map(_cmd_reads_alike, _PRINTED_WORD.findall(command))) else "PowerShell"


def group_label(group: str) -> str:
    """Plain name of a feature group: ``intensity:C0`` -> ``channel C0 intensity``."""
    kind, _, channel = group.partition(":")
    if kind == "intensity":
        return f"channel {channel} intensity" if channel else "intensity"
    return {"density": "neighbour distance / density", "tracking": "tracking"}.get(kind, kind)


def _rec(
    rec_id: str,
    title: str,
    text: str,
    kind: str,
    *,
    method: str | None = None,
    params: Mapping[str, Any] | None = None,
    cli: str | None = None,
    caveats: Sequence[str] = (),
    evidence: Mapping[str, Any] | None = None,
) -> Recommendation:
    """A Recommendation whose dicts hold JSON types only, so it round-trips equal."""
    return Recommendation(
        id=rec_id,
        title=title,
        plain_text=text,
        action_kind=kind,
        method=method,
        params=_jsonable(dict(params or {})),
        cli=cli,
        caveats=tuple(caveats),
        evidence=_jsonable(dict(evidence or {})),
    )


def _by_value(values: Mapping[str, str | None]) -> dict[str, list[str]]:
    """``{value: [batches]}`` in batch order."""
    grouped: dict[str, list[str]] = {}
    for batch, value in values.items():
        grouped.setdefault("(missing)" if value is None else value, []).append(batch)
    return grouped


def _describe_by_value(grouped: Mapping[str, Sequence[str]]) -> str:
    return "; ".join(f"{value} in {', '.join(batches)}" for value, batches in grouped.items())


def _roots_arg(projects: Sequence[str], quote: Callable[[str], str]) -> str:
    """The projects as the CLI takes them: one ``;``-separated argument, quoted with ``quote``."""
    return quote(";".join(projects) if projects else "<project roots>")


def batch_correct_command(
    method: str,
    *,
    batch_column: str,
    group: str,
    projects: Sequence[str] = (),
    chain: str | None = None,
    control: tuple[str, str] | None = None,
    covariates: Sequence[str] = (),
    exclude: Sequence[str] = (),
    batch_map: str | None = None,
    feature_families: Sequence[str] = (),
    predictions_name: str | None = None,
) -> str:
    """The ``bfs batch_correct`` command that applies one recommended correction.

    ``exclude`` names the columns of ``group`` the recommendation leaves uncorrected
    (``--exclude_columns``), so the command corrects exactly the recommended columns.
    ``batch_map`` (the ``project,batch`` CSV that defined the batch), ``feature_families``
    and ``predictions_name`` make the command read the table the report read; a batch map
    replaces ``--batch_column``, whose column only exists once the map is applied.
    """
    values = _CommandValues()
    q = values.quote
    parts = [
        "bfs batch_correct",
        _roots_arg(projects, q),
        f"--method {method}",
        f"--group {q(group)}",
        f"--batch_map {q(batch_map)}" if batch_map else f"--batch_column {q(batch_column)}",
    ]
    if chain:
        parts.append(f"--chain {q(chain)}")
    if feature_families and tuple(feature_families) != ("all",):
        parts.append(f"--feature_families {q(','.join(feature_families))}")
    if predictions_name:
        parts.append(f"--predictions_name {q(predictions_name)}")
    if control is not None:
        parts += [f"--control_column {q(control[0])}", f"--control_label {q(control[1])}"]
    if covariates:
        parts.append(f"--covariates {q(','.join(covariates))}")
    if exclude:
        parts.append(f"--exclude_columns {q(','.join(exclude))}")
    return values.join(parts)


def _numbers(values: Sequence[float]) -> str:
    return ",".join(repr(float(v)) for v in values)


def _qc_report_flags(report: BatchQCReport, quote: Callable[[str], str]) -> list[str]:
    """The ``--qc_*`` flags that make ``bfs qc_report`` read, batch and score the projects as ``report`` did.

    Every setting the report recorded is named, even one equal to ``bfs qc_report``'s default: a
    setting the command leaves out is read from the first project's CSV, which need not hold what
    this report ran with.
    """
    params, rubric = report.params, report.rubric
    if params.get("batch_map"):
        flags = ["--qc_batch_columns auto", f"--qc_batch_map {quote(str(params['batch_map']))}"]
    else:
        flags = [f"--qc_batch_columns {quote(','.join(report.batch_column.split('+')))}"]
    families = list(params.get("feature_families") or ())
    if families:
        flags.append(f"--qc_feature_families {quote(','.join(families))}")
    if params.get("predictions_name"):
        flags.append(f"--qc_predictions_name {quote(str(params['predictions_name']))}")
    if report.design is not None:  # the biology columns the report checked: a named one must be in the tables
        checked = [c.column for c in report.design.confounding]
        flags.append(f"--qc_biology_columns {quote(','.join(checked) or 'none')}")
    if params.get("control"):
        column, label = params["control"]
        flags += [f"--qc_control_column {quote(str(column))}", f"--qc_control_label {quote(str(label))}"]
    if params.get("unit_column"):
        flags.append(f"--qc_unit_column {quote(str(params['unit_column']))}")
    bridges = list(params.get("bridge_columns") or ())
    if len(bridges) == 1:
        flags.append(f"--qc_bridge_column {quote(str(bridges[0]))}")
    for name in ("max_cells_per_batch", "seed"):
        if params.get(name) is not None:
            flags.append(f"--qc_{name} {int(params[name])}")
    for name, values in (
        ("eps2_thresholds", rubric.eps2),
        ("unit_omega2_thresholds", rubric.unit_omega2),
        ("classifier_skill_thresholds", rubric.classifier_skill),
    ):
        flags.append(f"--qc_{name} {quote(_numbers(values))}")
    tried = params.get("candidate_corrections")
    if tried is None and params.get("evaluate") is not None:
        # run_batch_qc records no list: with evaluate it tried every candidate correction_candidates
        # proposed (a control-based one only with a control, which bfs qc_report also requires);
        # without, it recommended by symptom and tried none.
        tried = (
            [*_CANDIDATE_METHODS, *(_CONTROL_CANDIDATE_METHODS if params.get("control") else ())]
            if params["evaluate"]
            else []
        )
    if tried is not None:
        flags.append(f"--qc_candidate_corrections {quote(','.join(tried) or 'none')}")
    return flags


def batch_qc_command(projects: Sequence[str], chain: str, report: BatchQCReport | None = None) -> str:
    """The ``bfs qc_report`` command that re-measures the same projects on another chain.

    With ``report``, the command carries the ``--qc_*`` flags that reproduce it on that chain (the
    batch definition and every setting the report recorded); the first project supplies the
    settings the command does not name.
    """
    values = _CommandValues()
    q = values.quote
    first = q(projects[0] if projects else "<project root>")
    flags = _qc_report_flags(report, q) if report is not None else []
    return values.join(
        [f"bfs qc_report {first} --project_roots {_roots_arg(projects, q)} --qc_chain {q(chain)}", *flags]
    )


# ---------------------------------------------------------------------------- report queries


def _metadata(report: BatchQCReport, metadata: Mapping[str, Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    source = metadata if metadata is not None else report.params.get("batch_metadata", {})
    return {str(k): dict(v) for k, v in source.items()}


def _sensitive_channels(report: BatchQCReport) -> dict[str, list[str]]:
    stored = report.params.get("sensitive_channels")
    if stored is not None:
        return {str(k): list(v) for k, v in stored.items()}
    return {g.channel: [] for g in report.groups if g.acquisition_sensitive and g.channel}


def _channel_settings(metadata: Mapping[str, Mapping[str, Any]], channel: str | None) -> dict[str, dict[str, Any]]:
    """``{setting: {batch: value}}`` from the ``Metadata_Ch<i>_<Setting>`` columns of one channel."""
    if not channel or not channel.startswith("C"):
        return {}
    prefix = f"Metadata_Ch{channel[1:]}_"
    return {k.removeprefix(prefix): dict(v) for k, v in metadata.items() if k.startswith(prefix)}


def _settings_sentence(channel: str, settings: Mapping[str, Mapping[str, Any]], differing: Sequence[str]) -> str:
    parts = []
    for name in differing or list(settings):
        values = settings.get(name)
        if values:
            shown = ", ".join(f"{v} ({b})" for b, v in values.items() if v is not None)
            parts.append(f"Ch{channel[1:]} {name} {shown}")
    return "; ".join(parts)


def _globally_confounded(report: BatchQCReport) -> bool:
    v = report.design.max_cramers_v if report.design is not None else None
    return v is not None and v >= report.rubric.confounding_v_high


def _shifted(group: GroupStat) -> bool:
    return grade_rank(group.grade) >= grade_rank("mild")


def _technical_intensity_groups(report: BatchQCReport) -> list[GroupStat]:
    groups = [g for g in report.groups if g.kind == "intensity" and g.attribution in TECHNICAL_ATTRIBUTIONS]
    return sorted(groups, key=lambda g: (-grade_rank(g.grade), -(g.eps2_median or 0.0)))


def do_not_correct(report: BatchQCReport) -> dict[str, tuple[str, ...]]:
    """Scored features that must not be normalised, with the reasons.

    Processing suspects (missing, all-zero or constant in a batch, zero
    spread, extreme shift) are pipeline defects; zero-inflated features have
    zero rates that differ between batches (a compartment that failed), so a
    location/scale correction shifts the zeros of each batch differently.
    """
    scored = {f.feature for f in report.features}
    reasons: dict[str, list[str]] = {}
    for feature, flags in processing_suspects(report.completeness, report.features).items():
        if feature in scored:
            reasons.setdefault(feature, []).extend(flags)
    for stat in report.completeness:
        if stat.feature in scored and "zero_inflated" in stat.flags:
            reasons.setdefault(stat.feature, []).append("zero_inflated")
    return {feature: tuple(flags) for feature, flags in reasons.items()}


def _gain_like(group: GroupStat, features: Mapping[str, FeatureStat]) -> bool:
    """A laser/exposure-gain signature: the channel's setting differs, or most features scale with level."""
    members = [features[f] for f in group.features if f in features]
    share = sum(f.multiplicative for f in members) / len(members) if members else 0.0
    return group.acquisition_sensitive or share >= 0.5


def protected_covariates(report: BatchQCReport) -> tuple[str, ...]:
    """Biology columns with two or more levels that batch is not fully confounded with.

    A partly confounded column (Cramér's V between the rubric's low and high
    cut-offs) is exactly the one a correction must protect.
    """
    if report.design is None:
        return ()
    high = report.rubric.confounding_v_high
    return tuple(
        c.column
        for c in report.design.confounding
        if c.cramers_v is not None and c.cramers_v < high and c.n_levels >= 2
    )


def _controls(report: BatchQCReport) -> tuple[str, str] | None:
    design = report.design
    if design is None or design.control_column is None or design.control_label is None:
        return None
    return (design.control_column, design.control_label) if design.controls_in_every_batch else None


# ---------------------------------------------------------------------------- candidates


def correction_candidates(report: BatchQCReport) -> tuple[CorrectionCandidate, ...]:
    """Corrections worth trying, per technical intensity group, gentlest first.

    Only intensity groups attributed ``technical-confirmed`` or
    ``technical-likely`` get candidates: a morphology or density shift is a
    segmentation question, a between-unit shift is biology, and an
    unattributable one cannot be corrected safely. Nothing is offered when
    batch is confounded with biology. Features in :func:`do_not_correct` are
    left out. Order is the preference among equally good results: a ratio
    first for a gain-like group (positive values only), then robust z,
    ComBat (only with a biology covariate batch is not confounded with),
    quantile, and sphering (controls in every batch and a shift that is
    multivariate rather than per feature).
    """
    if _globally_confounded(report):
        return ()
    rubric = report.rubric
    excluded = do_not_correct(report)
    features = {f.feature: f for f in report.features}
    controls = _controls(report)
    covariates = protected_covariates(report)
    candidates: list[CorrectionCandidate] = []
    for group in _technical_intensity_groups(report):
        columns = tuple(c for c in group.features if c not in excluded)
        if not columns:
            continue
        positive = tuple(c for c in columns if c in features and all(m > 0 for m in features[c].batch_median.values()))
        name = group.group
        ratio = "ratio_control" if controls else "ratio_median"
        robust = "control_robust_z" if controls else "robust_z"
        if _gain_like(group, features) and positive:
            why = (
                "the channel's acquisition setting differs"
                if group.acquisition_sensitive
                else "features scale with level"
            )
            candidates.append(
                CorrectionCandidate(ratio, name, positive, use_controls=bool(controls), reason=f"gain: {why}")
            )
        candidates.append(
            CorrectionCandidate(robust, name, columns, use_controls=bool(controls), reason="location/scale shift")
        )
        if covariates:
            candidates.append(
                CorrectionCandidate(
                    "combat", name, columns, covariates=covariates, reason=f"protects {', '.join(covariates)}"
                )
            )
        candidates.append(CorrectionCandidate("quantile", name, columns, reason="distribution shape may differ"))
        skill_grade = grade(group.classifier_skill, rubric.classifier_skill)
        if controls and grade_rank(skill_grade) > grade_rank(grade(group.eps2_median, rubric.eps2)):
            candidates.append(
                CorrectionCandidate(
                    "sphering", name, columns, use_controls=True, reason="batch shift is multivariate (skill > eps2)"
                )
            )
    return tuple(candidates)


# ---------------------------------------------------------------------------- evaluation


def _biology_separation(
    frame: pd.DataFrame, columns: Sequence[str], batch_column: str, biology_column: str
) -> float | None:
    """Mean over batches of the median eps2 of the biology column within each batch."""
    labels = batch_labels(frame, batch_column)
    biology = batch_labels(frame, biology_column)
    values = {c: numeric_values(frame, c) for c in columns}
    per_batch: list[float] = []
    for batch in ordered_batches(labels):
        in_batch = labels == batch
        masks = [m for lv in ordered_batches(biology[in_batch]) if (m := in_batch & (biology == lv)).sum() >= 2]
        if len(masks) < 2:
            continue
        eps = [epsilon_squared(*(values[c][m] for m in masks)) for c in columns]
        median = _median(eps)
        if median is not None:
            per_batch.append(median)
    return float(np.mean(per_batch)) if per_batch else None


@dataclass(frozen=True)
class _Measured:
    metrics: dict[str, float | None]
    feature_eps2: dict[str, float]


def _measure(
    frame: pd.DataFrame,
    columns: Sequence[str],
    group: str,
    batch_column: str,
    bridges: Sequence[BridgeUnit],
    biology_column: str | None,
    rubric: SeverityRubric,
    mixing_cells: int | None,
    seed: int,
) -> _Measured:
    stats, _ = univariate_stats(frame, columns, batch_column, max_cells_per_batch=None, rubric=rubric)
    eps = {s.feature: s.eps2 for s in stats if s.eps2 is not None}
    mix = {
        m.metric: m.value
        for m in mixing_metrics(frame, columns, batch_column, group=group, max_cells_per_batch=mixing_cells, seed=seed)
    }
    bridge = None
    if bridges:
        pairs = bridge_residuals(frame, {group: list(columns)}, batch_column, bridges, seed=seed)
        bridge = _median([p.eps2_median for p in pairs])
    biology = _biology_separation(frame, columns, batch_column, biology_column) if biology_column else None
    return _Measured(
        metrics={
            "eps2_median": _median(list(eps.values())),
            "bridge_residual": bridge,
            "classifier_skill": mix.get("classifier_skill"),
            "ilisi": mix.get("ilisi"),
            "biology_eps2": biology,
        },
        feature_eps2=eps,
    )


def _harms(before: Mapping[str, float | None], after: Mapping[str, float | None], biology: str | None) -> list[str]:
    """What a correction made worse: batch mixing, or the biology it must keep.

    A residual that did not drop is not listed here; ``improved`` carries it.
    """
    harms: list[str] = []
    skill_b, skill_a = before.get("classifier_skill"), after.get("classifier_skill")
    if skill_b is not None and skill_a is not None and skill_a > skill_b + MIXING_TOLERANCE:
        harms.append(f"batch-classifier skill rose {skill_b:.2f} -> {skill_a:.2f} (batches easier to tell apart)")
    ilisi_b, ilisi_a = before.get("ilisi"), after.get("ilisi")
    if ilisi_b is not None and ilisi_a is not None and ilisi_a < ilisi_b - MIXING_TOLERANCE:
        harms.append(f"iLISI fell {ilisi_b:.2f} -> {ilisi_a:.2f} (batches less mixed)")
    bio_b, bio_a = before.get("biology_eps2"), after.get("biology_eps2")
    if bio_b is not None and bio_a is not None and bio_b > 0:
        change = (bio_a - bio_b) / bio_b
        if abs(change) > BIOLOGY_TOLERANCE:
            harms.append(
                f"separation by {biology} within batch changed {bio_b:.3f} -> {bio_a:.3f} ({change:+.0%}, "
                f"more than {BIOLOGY_TOLERANCE:.0%})"
            )
    return harms


def _rank_key(evaluation: CorrectionEvaluation, order: int, rubric: SeverityRubric) -> tuple[Any, ...]:
    residual = evaluation.after.get(evaluation.residual_metric)
    skill = evaluation.after.get("classifier_skill")

    def band(value: float | None, thresholds: tuple[float, float, float]) -> int:
        rank = grade_rank(grade(value, thresholds))
        return rank if rank >= 0 else len(thresholds) + 1  # n/a sorts after severe

    return (
        evaluation.error is not None,
        bool(evaluation.harms),
        not evaluation.improved,
        band(residual, rubric.eps2),
        band(skill, rubric.classifier_skill),
        order,
    )


def evaluate_corrections(
    frame: pd.DataFrame,
    report: BatchQCReport,
    candidates: Sequence[CorrectionCandidate],
    *,
    biology_column: str | None = None,
    max_cells_per_batch: int | None = None,
    mixing_cells_per_batch: int | None = None,
    seed: int | None = None,
) -> tuple[CorrectionEvaluation, ...]:
    """Apply each candidate to the QC sample, measure its group again, and rank.

    The sample is the report's (``sample_per_batch`` with the report's cap and
    seed, read from ``report.params`` unless given), so before and after are
    measured on the same cells. ``biology_column`` is the column whose
    within-batch separation a correction must keep (within
    ``BIOLOGY_TOLERANCE``). A candidate that cannot run (too few rows, a
    non-positive median for a ratio, a missing covariate) is returned with
    its ``error``, never raised: it is one option among several.

    Returns the evaluations grouped by feature group (in candidate order) and
    ranked within each group, best first.
    """
    if biology_column is not None and biology_column not in frame.columns:
        raise KeyError(
            f"Biology column {biology_column!r} is not in the table; pass one of the report's biology columns "
            f"({[c.column for c in report.design.confounding] if report.design is not None else []}) or None."
        )
    params = report.params
    batch_column = report.batch_column
    rubric = report.rubric
    seed = int(params.get("seed", 0)) if seed is None else seed
    cap = max_cells_per_batch or params.get("max_cells_per_batch") or 3000
    mixing_cells = mixing_cells_per_batch or params.get("mixing_cells_per_batch") or 1500
    bridges = report.design.bridges if report.design is not None else ()
    # Only the report's batches: one it left out (too few cells) would make a per-batch method refuse.
    scored = pd.Series(batch_labels(frame, batch_column)).isin(report.batches).to_numpy()
    sample = sample_per_batch(frame if scored.all() else frame[scored], batch_column, int(cap), seed=seed)
    controls = _controls(report)
    control_mask = None
    if controls is not None and controls[0] in sample.columns:
        control_mask = batch_labels(sample, controls[0]) == controls[1]

    residual_metric = "bridge_residual" if bridges else "eps2_median"
    # Every candidate of a group is measured on the same columns, the union of what every candidate the
    # report proposes for it corrects, evaluated or not: a column one method leaves out (a non-positive
    # median for a ratio) is measured unchanged, so that method cannot rank as resolved on its own subset,
    # even when a restricted run (bfs qc_report --qc_candidate_corrections ratio_median) tries only it.
    measured: dict[str, list[str]] = {}
    for candidate in (*correction_candidates(report), *candidates):
        group_columns = measured.setdefault(candidate.group, [])
        group_columns += [c for c in candidate.columns if c in sample.columns and c not in group_columns]
    before_cache: dict[str, _Measured] = {}
    evaluations: list[CorrectionEvaluation] = []
    for candidate in candidates:
        start = time.perf_counter()
        columns = [c for c in candidate.columns if c in sample.columns]
        options: dict[str, Any] = {"covariates": list(candidate.covariates), "reason": candidate.reason}
        if candidate.use_controls and controls is not None:
            options["control"] = list(controls)
        if candidate.method in _WHOLE_MATRIX_METHODS:
            complete = [c for c in columns if np.isfinite(numeric_values(sample, c)).all()]
            if len(complete) < len(columns):
                options["left_out_with_missing_values"] = [c for c in columns if c not in complete]
            columns = complete
        evaluation = CorrectionEvaluation(
            method=candidate.method,
            group=candidate.group,
            columns=tuple(columns),
            options=_jsonable(options),
            residual_metric=residual_metric,
        )
        try:
            if not columns:
                raise ValueError("no column of the group can be corrected with this method")
            group_columns = measured[candidate.group]
            if candidate.group not in before_cache:
                before_cache[candidate.group] = _measure(
                    sample,
                    group_columns,
                    candidate.group,
                    batch_column,
                    bridges,
                    biology_column,
                    rubric,
                    mixing_cells,
                    seed,
                )
            before = before_cache[candidate.group]
            outcome = correct(
                sample,
                columns,
                candidate.method,
                batch_column,
                control_mask=control_mask if candidate.use_controls else None,
                covariates=candidate.covariates,
                seed=seed,
            )
            assert outcome.frame is not None
            after = _measure(
                outcome.frame,
                group_columns,
                candidate.group,
                batch_column,
                bridges,
                biology_column,
                rubric,
                mixing_cells,
                seed,
            )
        except Exception as exc:  # noqa: BLE001 - one failing candidate must not abort the others
            logger.warning(f"Batch-QC candidate {candidate.method} on {candidate.group} failed: {exc!r}")
            evaluations.append(
                replace(evaluation, error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - start)
            )
            continue
        res_b = before.metrics.get(residual_metric)
        res_a = after.metrics.get(residual_metric)
        worsened = [
            f
            for f, e in after.feature_eps2.items()
            if f in before.feature_eps2
            and e > before.feature_eps2[f] + WORSENED_EPS2_DELTA
            and grade_rank(grade(e, rubric.eps2)) >= grade_rank("mild")
        ]
        evaluations.append(
            replace(
                evaluation,
                before=before.metrics,
                after=after.metrics,
                resolved=grade_rank(grade(res_a, rubric.eps2)) in (0, 1),
                improved=res_b is not None and res_a is not None and res_a < res_b,
                harms=tuple(_harms(before.metrics, after.metrics, biology_column)),
                worsened_features=tuple(worsened),
                seconds=time.perf_counter() - start,
            )
        )

    group_order = list(dict.fromkeys(c.group for c in candidates))
    ranked: list[CorrectionEvaluation] = []
    for name in group_order:
        members = [(i, e) for i, e in enumerate(evaluations) if e.group == name]
        members.sort(key=lambda item: _rank_key(item[1], item[0], rubric))
        position = 0
        for _, member in members:
            if member.error is None:
                position += 1
                ranked.append(replace(member, rank=position))
            else:
                ranked.append(member)
    return tuple(ranked)


# ---------------------------------------------------------------------------- method wording


def _method_sentence(
    method: str, n: int, group: str, controls: tuple[str, str] | None, covariates: Sequence[str]
) -> str:
    where = f"{n} {group_label(group)} feature{'s' if n != 1 else ''}"
    control = f"'{controls[1]}' cells in {controls[0]}" if controls else "control cells"
    text = {
        "ratio_median": f"divide each cell's value by its batch's median (ratio_median) for {where}; this is a shift "
        "in log space, the standard fix for a laser or exposure gain",
        "ratio_control": f"divide each cell's value by the median of its batch's {control} (ratio_control) for {where}",
        "robust_z": f"rescale each batch to median 0 and robust SD 1, (x - batch median) / (1.4826 x batch MAD) "
        f"(robust_z), for {where}",
        "control_robust_z": f"rescale each batch by the median and MAD of its {control} (control_robust_z) for {where}",
        "quantile": f"map each batch's values onto one common distribution by rank (quantile normalization to the "
        f"mean of the batches' quantile functions) for {where}",
        "combat": f"apply empirical-Bayes location/scale adjustment (ComBat, Johnson et al. 2007) protecting "
        f"{', '.join(covariates) or 'no covariate'} for {where}",
        "sphering": f"whiten {where} on the {control} (ZCA sphering, epsilon 1)",
    }
    return text.get(method, f"apply {method} to {where}")


def _numbers_sentence(evaluation: CorrectionEvaluation, rubric: SeverityRubric, biology: str | None) -> str:
    b, a = evaluation.before, evaluation.after
    metric = evaluation.residual_metric
    residual_name = "bridge eps2" if metric == "bridge_residual" else "median eps2"
    parts = [
        f"{residual_name} {_fmt(b.get(metric))} -> {_fmt(a.get(metric))} ({grade(a.get(metric), rubric.eps2)})",
        f"batch-classifier skill {_fmt(b.get('classifier_skill'), 2)} -> {_fmt(a.get('classifier_skill'), 2)}",
        f"iLISI {_fmt(b.get('ilisi'), 2)} -> {_fmt(a.get('ilisi'), 2)}",
    ]
    if biology and b.get("biology_eps2") is not None:
        parts.append(
            f"{biology} separation within batch {_fmt(b.get('biology_eps2'))} -> {_fmt(a.get('biology_eps2'))}"
        )
    return ", ".join(parts)


# ---------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class _Context:
    report: BatchQCReport
    metadata: dict[str, dict[str, Any]]
    evaluations: tuple[CorrectionEvaluation, ...]
    projects: tuple[str, ...]

    @property
    def rubric(self) -> SeverityRubric:
        return self.report.rubric

    @property
    def chain(self) -> str | None:
        values = {v for v in self.metadata.get("Metadata_FeatureChain", {}).values() if v is not None}
        return next(iter(values)) if len(values) == 1 else None


def _confounded_design(ctx: _Context) -> list[Recommendation]:
    report, rubric = ctx.report, ctx.rubric
    design = report.design
    stats = [c for c in design.confounding if c.cramers_v is not None] if design is not None else []
    strong = [c for c in stats if c.cramers_v is not None and c.cramers_v >= rubric.confounding_v_high]
    blocked = [g for g in report.groups if g.attribution == "unattributable" and _shifted(g)]
    if not strong and not blocked:
        return []
    confined = [f"{c.column}: {_listed(c.confined_levels)}" for c in stats if c.confined_levels]
    if strong:
        names = ", ".join(f"{c.column} (Cramér's V {c.cramers_v:.2f})" for c in strong)
        text = (
            f"Batch goes together with biology: {names}, at or above {rubric.confounding_v_high:g}. Each batch imaged "
            "mostly different samples, so no correction can remove the batch difference without removing the "
            "biological difference too. Automatic correction is refused for every feature group."
        )
    else:
        reasons = "; ".join(
            f"{g.group} ({g.grade}): {g.reasons[-1] if g.reasons else 'no attribution'}" for g in blocked
        )
        text = (
            f"The shift in {', '.join(g.group for g in blocked)} cannot be attributed to imaging: {reasons}. "
            "No automatic correction is offered for these groups."
        )
    text += (
        " Fix the design: image one control or reference well in every session and on every microscope (a bridge "
        "well lets the analysis separate imaging from biology), and spread treatments across batches."
    )
    caveats = [f"Levels seen in only one batch, {c}" for c in confined]
    return [
        _rec(
            "design:confounded",
            "Batch is confounded with biology: no automatic correction"
            if strong
            else "Batch shift cannot be attributed to imaging: no automatic correction",
            text,
            "design",
            caveats=caveats,
            evidence={
                "cramers_v": {c.column: c.cramers_v for c in stats},
                "confounding_v_high": rubric.confounding_v_high,
                "confounding_v_low": rubric.confounding_v_low,
                "unattributable_groups": [g.group for g in blocked],
                "bridges": [b.label for b in design.bridges] if design is not None else [],
            },
        )
    ]


def _processing_differences(ctx: _Context) -> list[Recommendation]:
    recs: list[Recommendation] = []
    differing = {}
    for column, label in _PROCESSING_COLUMNS.items():
        grouped = _by_value(ctx.metadata.get(column, {}))
        grouped.pop("(missing)", None)
        if len(grouped) > 1:
            differing[label] = grouped
    if differing:
        details = " ".join(f"The {label} differs: {_describe_by_value(g)}." for label, g in differing.items())
        recs.append(
            _rec(
                "processing:differs",
                "Batches were processed differently",
                f"{details} Comparing differently processed features makes a batch difference by construction, "
                "whatever the imaging did. Re-extract features for every project with one chain (feat_input_source), "
                "one parameter file and one BFS version, or switch the Data Viewer to a chain every project has, "
                "then run batch QC again.",
                "reprocess",
                cli=batch_qc_command(ctx.projects, "<a chain every project has>", ctx.report),
                evidence={"differing": differing},
            )
        )

    chain = ctx.chain
    if chain and "Denoised" in chain:
        sensitive = _sensitive_channels(ctx.report)
        suspects = []
        for group in _technical_intensity_groups(ctx.report):
            settings = _channel_settings(ctx.metadata, group.channel)
            if group.channel and settings and group.channel not in sensitive:
                suspects.append((group, settings))
        if suspects:
            plain_chain = chain.replace("_Denoised", "")
            sentences = []
            for group, settings in suspects:
                numbers = (
                    f"bridge eps2 {_fmt(group.bridge_residual)}"
                    if group.attribution == "technical-confirmed"
                    else f"median eps2 {_fmt(group.eps2_median)}"
                )
                assert group.channel is not None
                sentences.append(
                    f"Channel {group.channel}'s acquisition settings are the same in every batch "
                    f"({_settings_sentence(group.channel, settings, [])}), yet its intensities differ between batches "
                    f"({numbers}, {group.grade}; {group.attribution})."
                )
            recs.append(
                _rec(
                    "processing:denoised_chain",
                    f"Check {', '.join(g.channel or g.group for g, _ in suspects)} on a non-denoised chain",
                    " ".join(sentences) + f" These features were measured on a denoised chain ({chain}); denoising "
                    "rescales each project on its own and can create such a shift. Re-run batch QC on the matching "
                    f"non-denoised chain ({plain_chain}) to check. For intensity quantification prefer a non-denoised "
                    "chain; if the shift is gone there, match the denoise output ranges across plates "
                    "(bfs denoise_profile) before comparing denoised intensities.",
                    "reprocess",
                    cli=batch_qc_command(ctx.projects, plain_chain, ctx.report),
                    evidence={
                        "chain": chain,
                        "suggested_chain": plain_chain,
                        "groups": [{**_group_evidence(g), "settings": s} for g, s in suspects],
                    },
                )
            )
    return recs


def _black_reference_value(value: Any) -> str:
    """A batch's black reference: ``(unknown)`` when no source recorded one, ``(none)`` when it was explicitly none."""
    text = "" if value is None else str(value).strip()
    if not text:
        return _UNKNOWN_BLACK_REFERENCE
    return _NO_BLACK_REFERENCE if text.lower() in ("none", _NO_BLACK_REFERENCE) else text


def _black_reference(ctx: _Context) -> list[Recommendation]:
    values = ctx.metadata.get("Metadata_BlackReference")
    if not values:
        return []
    # Every report batch, also one the metadata has no entry for: its black reference is unknown, not the same.
    batches = dict.fromkeys([*ctx.report.batches, *values])
    normalised = {b: _black_reference_value(values.get(b)) for b in batches}
    unknown = [b for b, v in normalised.items() if v == _UNKNOWN_BLACK_REFERENCE]
    grouped = _by_value({b: v for b, v in normalised.items() if v != _UNKNOWN_BLACK_REFERENCE})
    if len(grouped) < 2 and not (grouped and unknown):
        return []
    technical = _technical_intensity_groups(ctx.report)
    shift = (
        "Intensity groups shifted by imaging: "
        + ", ".join(f"{g.group} ({g.grade}, {g.attribution})" for g in technical)
        + "."
        if technical
        else "No intensity group is attributed to imaging at the current cut-offs, but the black reference still "
        "changes every intensity value."
    )
    missing = grouped.get(_NO_BLACK_REFERENCE, [])
    missing_text = f" {', '.join(missing)} ran with no black reference at all." if missing else ""
    unknown_text = (
        f" No preprocessing record or file list names the black reference of {', '.join(unknown)}: check its "
        "provenance (the preprocessing manifest, or br_path in the file list) before comparing intensities."
        if unknown
        else ""
    )
    if len(grouped) >= 2:
        title = "Black reference differs between batches"
        lead = f"The batches were preprocessed with different black references: {_describe_by_value(grouped)}."
    else:
        title = "Black reference unknown for some batches"
        lead = f"The black reference is known for only some batches: {_describe_by_value(grouped)}."
    return [
        _rec(
            "processing:black_reference",
            title,
            f"{lead}{missing_text}{unknown_text} The black reference is subtracted from every image before features "
            "are measured, so a missing or different one shifts intensities in a way a feature-level correction only "
            f"hides. {shift} "
            "Re-run preprocessing with one matched black reference (br_path in each project's file list) and every "
            "stage after it, then run batch QC again. To check the image-level effect first, run "
            "python -m bfs2.tools.cnr_report --project-root <root>; if denoise output ranges also differ, match "
            "them across plates with bfs denoise_profile.",
            "reprocess",
            cli=f"{_BATCH_COMMAND} --stages preprocess,segment,features --force",
            evidence={"black_reference": normalised, "technical_intensity_groups": [g.group for g in technical]},
        )
    ]


def _processing_suspect_features(ctx: _Context) -> list[Recommendation]:
    suspects = processing_suspects(ctx.report.completeness, ctx.report.features)
    if not suspects:
        return []
    labels = {
        "missing_in": "missing in a batch",
        "all_zero_in": "all zero in a batch",
        "constant_in": "constant in a batch",
        "zero_scale_in": "with zero spread (MAD 0) in a batch",
        "extreme_shift": f"shifted by more than {ctx.rubric.processing_shift_mad:g} MADs",
    }
    features_by_kind: dict[str, set[str]] = {}
    batches_by_kind: dict[str, set[str]] = {}
    for feature, flags in suspects.items():
        for flag in flags:
            kind, _, batch = flag.partition(":")
            features_by_kind.setdefault(kind, set()).add(feature)
            if batch:
                batches_by_kind.setdefault(kind, set()).add(batch)
    order = list(ctx.report.batches)
    by_kind = "; ".join(
        f"{len(features)} {labels.get(kind, kind)}"
        + (
            f" ({', '.join(sorted(batches_by_kind[kind], key=lambda b: order.index(b) if b in order else len(order)))})"
            if kind in batches_by_kind
            else ""
        )
        for kind, features in sorted(features_by_kind.items(), key=lambda kv: -len(kv[1]))
    )
    scored = {f.feature for f in ctx.report.features}
    in_scored = sorted(f for f in suspects if f in scored)
    examples = _listed(in_scored or sorted(suspects))
    return [
        _rec(
            "processing:suspect_features",
            f"{len(suspects)} features look like pipeline defects, not batch effects",
            f"{len(suspects)} measured columns differ between batches in a way imaging does not produce: {by_kind}. "
            f"{len(in_scored)} of them are among the scored features, e.g. {examples}. That pattern comes from the "
            "pipeline or from the feature itself (a column absent from one project's table, a compartment that "
            "failed, a count that is almost always the same value), not from imaging. They are left out of every "
            "correction. Re-extract features for the named batches with one parameter file and one BFS version, or "
            "exclude these features.",
            "reprocess",
            cli=f"{_BATCH_COMMAND} --stages features --force",
            evidence={
                "n_suspect": len(suspects),
                "n_scored_suspect": len(in_scored),
                "features_per_flag": {kind: len(features) for kind, features in features_by_kind.items()},
                "features": dict(sorted(suspects.items())[:50]),
            },
        )
    ]


def _zero_inflated_features(ctx: _Context) -> list[Recommendation]:
    scored = {f.feature for f in ctx.report.features}
    stats = [c for c in ctx.report.completeness if c.feature in scored and "zero_inflated" in c.flags]
    if not stats:
        return []
    rates = {
        c.feature: {b: round(r, 3) for b, r in c.zero_rate.items()} for c in sorted(stats, key=lambda c: c.feature)
    }
    first = stats[0]
    example = ", ".join(f"{b} {r:.0%}" for b, r in first.zero_rate.items())
    return [
        _rec(
            "processing:zero_inflated",
            f"Do not normalise {len(stats)} zero-inflated features",
            f"{len(stats)} scored features are exactly 0 in a share of cells that differs between batches by more "
            f"than {ctx.rubric.zero_inflation_delta:.0%} (e.g. {first.feature}: {example}). A 0 there is a floor "
            "or a failed measurement (an intensity clipped at zero, no cell compartment found), not a value on the "
            "same scale as the rest, so per-batch scaling would move the zeros of each batch differently and make "
            "the batches look more different, not less. They are left out of "
            f"every correction: {_listed(sorted(rates))}. Treat 0 as missing, or fix the cell segmentation and "
            "re-extract features.",
            "reprocess",
            evidence={"zero_rate": dict(list(rates.items())[:50]), "n_features": len(stats)},
        )
    ]


def _small_batches(ctx: _Context) -> list[Recommendation]:
    small = {b: n for b, n in ctx.report.batch_n.items() if n < MIN_ROWS_FOR_BATCH_STATS}
    if not small:
        return []
    listed = ", ".join(f"{b} ({n} cells)" for b, n in small.items())
    return [
        _rec(
            "design:small_batches",
            "Batches too small to correct",
            f"{listed} {'has' if len(small) == 1 else 'have'} fewer than {MIN_ROWS_FOR_BATCH_STATS} cells, too few "
            "for a median or MAD to mean anything: a correction would be driven by which cells happen to be "
            "there, so none is applied to them. Merge such a batch with another one imaged the same way, or leave "
            "it out of the comparison.",
            "design",
            evidence={"batch_n": dict(small), "min_rows": MIN_ROWS_FOR_BATCH_STATS},
        )
    ]


def _attribution_sentence(group: GroupStat, ctx: _Context) -> str:
    if group.attribution == "technical-confirmed":
        pairs = "; ".join(
            f"{b.unit} {b.batch_a} vs {b.batch_b} {_fmt(b.eps2_median)}"
            for b in group.bridges
            if b.eps2_median is not None
        )
        return (
            f"the same well imaged in two batches still differs (bridge eps2 {_fmt(group.bridge_residual)}, "
            f"{grade(group.bridge_residual, ctx.rubric.eps2)}; {pairs})"
        )
    v = ctx.report.design.max_cramers_v if ctx.report.design is not None else None
    return (
        f"no well was imaged in two batches, but batch is not confounded with biology (Cramér's V {_fmt(v, 2)} < "
        f"{ctx.rubric.confounding_v_low:g}), so the shift is most likely technical"
    )


def _group_evidence(group: GroupStat) -> dict[str, Any]:
    return {
        "group": group.group,
        "grade": group.grade,
        "attribution": group.attribution,
        "n_features": group.n_features,
        "eps2_median": group.eps2_median,
        "rsmd_median": group.rsmd_median,
        "ks_median": group.ks_median,
        "abs_log2_ratio_median": group.abs_log2_ratio_median,
        "bridge_residual": group.bridge_residual,
        "bridges": [
            {"unit": b.unit, "batches": [b.batch_a, b.batch_b], "eps2_median": b.eps2_median} for b in group.bridges
        ],
        "classifier_skill": group.classifier_skill,
        "ilisi": group.ilisi,
        "acquisition_sensitive": group.acquisition_sensitive,
    }


def _feature_corrections(ctx: _Context) -> list[Recommendation]:
    report, rubric = ctx.report, ctx.rubric
    if _globally_confounded(report):
        return []
    features = {f.feature: f for f in report.features}
    excluded = do_not_correct(report)
    controls = _controls(report)
    sensitive = _sensitive_channels(report)
    candidates = correction_candidates(report)
    biology = report.params.get("evaluation_biology_column")
    recs: list[Recommendation] = []
    for group in _technical_intensity_groups(report):
        evaluations = [e for e in ctx.evaluations if e.group == group.group]
        best = next((e for e in evaluations if e.recommendable), None)
        why = _attribution_sentence(group, ctx)
        settings = _channel_settings(ctx.metadata, group.channel)
        label = group_label(group.group)
        context = [f"{label[0].upper()}{label[1:]} features differ between batches because of imaging: {why}."]
        if group.channel and group.channel in sensitive:
            setting_text = _settings_sentence(group.channel, settings, sensitive[group.channel])
            context.append(
                f"The batches used different settings for this channel ({setting_text})."
                if setting_text
                else "The batches used different acquisition settings for this channel."
            )
        if _gain_like(group, features) and group.abs_log2_ratio_median:
            context.append(
                f"Batch medians differ by about {2**group.abs_log2_ratio_median:.2f}x (median over features), "
                "the signature of a gain."
            )
        caveats: list[str] = []
        covariates: tuple[str, ...] = next(
            (c.covariates for c in candidates if c.method == "combat" and c.group == group.group), ()
        )
        left_out = [c for c in group.features if c in excluded]
        if left_out:
            caveats.append(
                f"{len(left_out)} feature(s) of this group are left uncorrected (zero-inflated or processing "
                f"suspects): {_listed(left_out)}."
            )
        if group.attribution == "technical-likely":
            caveats.append(
                "No well was imaged in two batches, so this is inferred, not confirmed. Image one shared reference "
                "well in every batch to confirm it."
            )
        if group.channel and group.channel not in sensitive and settings and "Denoised" in (ctx.chain or ""):
            caveats.append(
                "The acquisition settings of this channel did not change, so the shift may come from denoising: "
                "check the non-denoised chain first (see the processing recommendation)."
            )
        if report.design is not None:
            caveats += [
                f"Batch is partly confounded with {c.column} (Cramér's V {c.cramers_v:.2f} >= "
                f"{rubric.confounding_v_low:g}): a correction also removes part of the {c.column} difference between "
                f"batches{'' if c.column in covariates else '; prefer combat with it protected'}."
                for c in report.design.confounding
                if c.cramers_v is not None and c.cramers_v >= rubric.confounding_v_low
            ]
            caveats += [
                f"{c.column} levels {_listed(c.confined_levels)} appear in one batch only; correcting removes "
                "their difference from other batches too."
                for c in report.design.confounding
                if c.confined_levels
            ]

        evidence = {**_group_evidence(group), "evaluations": [e.to_dict() for e in evaluations]}
        if evaluations and best is None:
            failures = "; ".join(
                f"{e.method}: {e.error or ', '.join(e.harms) or 'did not reduce the residual'}" for e in evaluations
            )
            recs.append(
                _rec(
                    f"no_safe_correction:{group.group}",
                    f"{group.group}: no feature-level correction is safe",
                    " ".join(context) + f" None of the candidate corrections removed the shift without making "
                    f"something else worse ({failures}). Fix it upstream instead: matched acquisition settings, a "
                    "matched black reference, or a non-denoised chain.",
                    "reprocess",
                    caveats=caveats,
                    evidence=evidence,
                )
            )
            continue

        if best is not None:
            method, columns = best.method, best.columns
            covariates = tuple(best.options.get("covariates", ()))
            alternatives = [e for e in evaluations if e is not best]
            measured = (
                f"Measured on the QC sample ({report.params.get('max_cells_per_batch', 'all')} cells per batch at "
                f"most): {_numbers_sentence(best, rubric, biology)}."
            )
            if not best.resolved:
                caveats.append(
                    f"The residual stays {grade(best.after.get(best.residual_metric), rubric.eps2)} after this "
                    "correction; part of the batch difference is not a location, scale or gain shift."
                )
            if best.worsened_features:
                caveats.append(
                    f"{len(best.worsened_features)} feature(s) separate the batches more after this correction: "
                    f"{_listed(best.worsened_features)}."
                )
            rejected = [f"{e.method} ({'; '.join(e.harms) or e.error})" for e in alternatives if e.harms or e.error]
            if rejected:
                caveats.append("Rejected: " + "; ".join(rejected) + ".")
        else:
            group_candidates = [c for c in candidates if c.group == group.group]
            allowed = report.params.get("candidate_corrections")
            if allowed is not None:  # the run named the corrections it may try: never offer another one
                applicable = [c.method for c in group_candidates]
                group_candidates = [c for c in group_candidates if c.method in allowed]
                if applicable and not group_candidates:
                    recs.append(
                        _rec(
                            f"no_allowed_correction:{group.group}",
                            f"{group.group}: none of the requested corrections applies",
                            " ".join(context)
                            + f" This run was allowed to try {', '.join(allowed) or 'no correction'}, "
                            f"and none of them applies to this group; the corrections that do are "
                            f"{', '.join(applicable)}. Run batch QC again with them allowed "
                            "(qc_candidate_corrections) to measure them before applying one.",
                            "reprocess",
                            caveats=caveats,
                            evidence={
                                **evidence,
                                "requested_corrections": list(allowed),
                                "applicable_corrections": applicable,
                            },
                        )
                    )
                    continue
            if not group_candidates:
                continue
            first = group_candidates[0]
            method, columns, covariates = first.method, first.columns, first.covariates
            measured = "Not verified: run batch QC with evaluation to measure the effect before applying it."
            caveats.append(
                "Alternatives to evaluate: " + ", ".join(c.method for c in group_candidates[1:]) + "."
                if len(group_candidates) > 1
                else "Re-measure after applying."
            )
        use_controls = method in ("ratio_control", "control_robust_z", "sphering")
        params = {
            "group": group.group,
            "columns": list(columns),
            "batch_column": report.batch_column,
            "covariates": list(covariates),
            "control_column": controls[0] if use_controls and controls else None,
            "control_label": controls[1] if use_controls and controls else None,
            "excluded_features": left_out,
        }
        # bfs batch_correct --group selects every usable column of the group, including the ones
        # the report could not score (a processing suspect missing in one batch, say).
        unscored = [c for c in report.params.get("unscored_features") or () if group_name(c) == group.group]
        recs.append(
            _rec(
                f"correct:{group.group}",
                f"{group.group}: apply {method} ({len(columns)} features)",
                " ".join(context)
                + f" Recommended: {_method_sentence(method, len(columns), group.group, controls, covariates)}. "
                + measured
                + " The corrected table is written as a new file; the measured features are never changed.",
                "correct",
                method=method,
                params=params,
                cli=batch_correct_command(
                    method,
                    batch_column=report.batch_column,
                    group=group.group,
                    projects=ctx.projects,
                    chain=ctx.chain,
                    control=controls if use_controls else None,
                    covariates=covariates,
                    exclude=[c for c in (*group.features, *unscored) if c not in columns],
                    batch_map=report.params.get("batch_map"),
                    feature_families=report.params.get("feature_families") or (),
                    predictions_name=report.params.get("predictions_name"),
                ),
                caveats=caveats,
                evidence=evidence,
            )
        )
    return recs


def _harmony_opt_in(ctx: _Context) -> list[Recommendation]:
    report, rubric = ctx.report, ctx.rubric
    if _globally_confounded(report) or len(report.batches) < 3:
        return []
    allowed = report.params.get("candidate_corrections")
    candidates = correction_candidates(report) if allowed is not None else ()
    residual: list[tuple[str, float, str]] = []
    for group in _technical_intensity_groups(report):
        evaluations = [e for e in ctx.evaluations if e.group == group.group]
        if evaluations:
            # Measured: only the residual after a safe correction counts. When no
            # candidate was safe the advice is an upstream fix, not another correction.
            best = next((e for e in evaluations if e.recommendable), None)
            if best is None:
                continue
            skill, when = best.after.get("classifier_skill"), f"after {best.method}"
        else:
            applicable = [c.method for c in candidates if c.group == group.group]
            if applicable and not any(m in allowed for m in applicable):
                # None of the run's corrections applies to this group, so the advice is to measure
                # the ones that do (no_allowed_correction), not Harmony on the uncorrected skill.
                continue
            skill, when = group.classifier_skill, "before correction"
        if skill is not None and skill >= rubric.classifier_skill[0]:
            residual.append((group.group, skill, when))
    if not residual:
        return []
    listed = ", ".join(f"{g} skill {s:.2f} {when}" for g, s, when in residual)
    return [
        _rec(
            "harmony:opt_in",
            "Optional: Harmony for well-level profiles (GPL, opt-in)",
            f"A classifier can still tell the {len(report.batches)} batches apart from these features "
            f"({listed}; at or above {rubric.classifier_skill[0]:g} counts as a batch effect). For well-level "
            "profiling, Harmony can integrate the batches in principal-component space. It was not run or evaluated "
            "here. Harmony is GPL-licensed and opt-in: install the bfs2[harmony] extra yourself, then add harmony "
            "to the profiling corrections.",
            "correct",
            method="harmony",
            params={"groups": [g for g, _, _ in residual]},
            cli="bfs profile <project> --prof_corrections=mad,harmony",
            caveats=(
                _HARMONY_CAVEAT,
                "Harmony removes whatever separates the batches in PCA space; use it only when batches image "
                "comparable samples.",
                "It corrects profiles, not the cell table, so re-measure batch QC on the profiles afterwards.",
            ),
            evidence={
                "residual_skill": {g: {"skill": s, "measured": when} for g, s, when in residual},
                "n_batches": len(report.batches),
            },
        )
    ]


def _segmentation(ctx: _Context) -> list[Recommendation]:
    report, rubric = ctx.report, ctx.rubric
    shape_groups = [
        g
        for g in report.groups
        if group_kind(g.group) in ("morphology", "density") and g.attribution in TECHNICAL_ATTRIBUTIONS
    ]
    seg = report.segmentation
    outliers = list(seg.outliers) if seg is not None else []
    missing = dict(seg.batch_volume_missing_rate) if seg is not None else {}
    volume_gap = bool(missing) and max(missing.values()) - min(missing.values()) > rubric.nan_rate
    if not shape_groups and not outliers and not volume_gap:
        return []
    parts: list[str] = []
    for g in shape_groups:
        numbers = (
            f"bridge eps2 {_fmt(g.bridge_residual)}"
            if g.attribution == "technical-confirmed"
            else f"median eps2 {_fmt(g.eps2_median)}"
        )
        parts.append(f"{group_label(g.group)} features differ between batches ({numbers}, {g.grade}; {g.attribution})")
    if outliers and seg is not None:
        shown = ", ".join(
            f"{o.unit} of {o.batch} ({o.n_objects} objects, robust z {o.robust_z:+.1f})" for o in outliers[:5]
        )
        counts = ", ".join(f"{b} {c:g}" for b, c in seg.batch_median_count.items())
        parts.append(
            f"{len(outliers)} {seg.unit_column} value(s) have an unusual number of objects: {shown} "
            f"(median objects per unit: {counts})"
        )
    if volume_gap and seg is not None:
        parts.append(
            f"the share of objects without a {seg.volume_column} value differs between batches: "
            + ", ".join(f"{b} {r:.0%}" for b, r in missing.items())
        )
    morphology = next((g for g in report.groups if g.group == "morphology"), None)
    stable = (
        f" Bridge-well morphology agrees (bridge eps2 {_fmt(morphology.bridge_residual)}), so the masks themselves "
        "look consistent across batches; check the listed units."
        if morphology is not None and morphology.bridge_residual is not None and not shape_groups
        else ""
    )
    return [
        _rec(
            "segmentation:drift",
            "Check segmentation" if not shape_groups else "Segmentation differs between batches",
            "Segmentation may differ between batches: " + "; ".join(parts) + "." + stable + " A feature correction "
            "cannot repair masks. Look at those scenes in napari, then re-segment or tune segmentation for the "
            "affected batches and re-extract features.",
            "reprocess",
            cli=f"{_BATCH_COMMAND} --stages segment,features --force",
            evidence={
                "groups": [_group_evidence(g) for g in shape_groups],
                "outliers": [o.to_dict() for o in outliers],
                "batch_median_count": dict(seg.batch_median_count) if seg is not None else {},
                "count_eps2": seg.count_eps2 if seg is not None else None,
                "volume_missing_rate": missing,
            },
        )
    ]


def _between_unit(ctx: _Context) -> list[Recommendation]:
    recs = []
    for g in ctx.report.groups:
        if g.attribution != "between-unit" or not _shifted(g):
            continue
        units = ", ".join(sorted({b.unit for b in g.bridges}))
        recs.append(
            _rec(
                f"between_unit:{g.group}",
                f"{g.group}: differences are between wells, not batches",
                f"Batches differ in {group_label(g.group)} features (median eps2 {_fmt(g.eps2_median)}, {g.grade}; "
                f"batch-classifier skill {_fmt(g.classifier_skill, 2)}), but the same well imaged in two batches "
                f"agrees (bridge eps2 {_fmt(g.bridge_residual)} in {units}). The difference is between the wells each "
                "batch imaged, such as plating density or plate position, not the imaging. Do not correct it: a "
                "correction would erase a real difference. Compare these features within a batch, or include the "
                "well as a covariate.",
                "none",
                evidence=_group_evidence(g),
            )
        )
    return recs


_RULES = (
    _confounded_design,
    _processing_differences,
    _black_reference,
    _processing_suspect_features,
    _zero_inflated_features,
    _small_batches,
    _feature_corrections,
    _harmony_opt_in,
    _segmentation,
    _between_unit,
)


def recommend(
    report: BatchQCReport,
    metadata: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    evaluations: Sequence[CorrectionEvaluation] = (),
    projects: Sequence[str] = (),
) -> tuple[Recommendation, ...]:
    """Every rule that fires, in rule order (upstream fixes before corrections).

    ``metadata`` maps each batch-level ``Metadata_*`` column to ``{batch: value}``
    (:func:`bfs2.analytics.batch_qc.engine.batch_metadata`); it defaults to
    ``report.params["batch_metadata"]``. ``evaluations`` come from
    :func:`evaluate_corrections`; without them a correction is recommended by
    symptom and marked as not verified. ``projects`` only fill the CLI
    commands. When no rule asks for an action, one ``none`` recommendation
    says so, with the overall verdict.
    """
    ctx = _Context(
        report=report,
        metadata=_metadata(report, metadata),
        evaluations=tuple(evaluations),
        projects=tuple(projects),
    )
    recs: list[Recommendation] = [rec for rule in _RULES for rec in rule(ctx)]
    if not any(r.action_kind in ("correct", "reprocess", "design") for r in recs):
        recs.append(
            _rec(
                "none",
                "No batch correction needed",
                f"No feature group needs a correction: {report.overall_reason or 'nothing was measured'}. Grades use "
                f"median eps2 cut-offs {'/'.join(f'{t:g}' for t in report.rubric.eps2)} and classifier-skill cut-offs "
                f"{'/'.join(f'{t:g}' for t in report.rubric.classifier_skill)}; edit the rubric to change them.",
                "none",
                evidence={"overall_grade": report.overall_grade, "overall_group": report.overall_group},
            )
        )
    return tuple(recs)


__all__ = [
    "BIOLOGY_TOLERANCE",
    "COMMAND_SHELL",
    "MIXING_TOLERANCE",
    "TECHNICAL_ATTRIBUTIONS",
    "WORSENED_EPS2_DELTA",
    "CorrectionCandidate",
    "CorrectionEvaluation",
    "batch_correct_command",
    "batch_qc_command",
    "command_shell_label",
    "correction_candidates",
    "do_not_correct",
    "protected_covariates",
    "evaluate_corrections",
    "group_label",
    "recommend",
    "shell_quote",
]
