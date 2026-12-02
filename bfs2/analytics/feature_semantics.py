"""Column semantics for BFS feature tables: what a column measures and how to name it.

One name parser serves the three consumers that used to guess separately:

- the Data Viewer's feature pickers (grouped options, short labels, token search),
- dimensionality reduction (which columns are object measurements),
- the in-app assistant (families, the repeated preprocessing suffix, stem lookup,
  scene-name tokens, the data type).

It is pure and name-based: no duckdb, pandas or Dash, so it imports in milliseconds.
A name the grammar does not recognise is classified ``other`` and labelled with its
raw name rather than guessed into a family. That keeps a missed feature visible: the
name-marker heuristic in ``classification.multi_project.split_feature_groups`` files
every unmatched column under morphology, cp Haralick texture included.

Grammars, as written by ``bfs2/features`` and ``analytics.track_data``:

- ``gpu_<metric>_C<n>_<compartment>[_<image chain>]`` (``batch_processor._postprocess_gpu_df``)
- ``cp_<Measure>[_<unit tag>]_C<n>[xC<m>]_<compartment>`` (``cp_measure_wrapper``)
- ``emb_<model>_<i>`` (``features.embeddings``)
- ``<compartment>_C<a>_C<b>_<ratio|normdiff|log2ratio>`` (``features.dual_nuclei``)
- ``trk_<stat>`` merged from ``tracking_statistics.csv`` (``track_data``)
"""

from __future__ import annotations

import difflib
import functools
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal, cast

__all__ = [
    "DATA_TYPES",
    "FAMILIES",
    "MEASUREMENT_FAMILIES",
    "PROFILE_FAMILIES",
    "ColumnInfo",
    "ColumnResolutionError",
    "DataType",
    "Family",
    "SceneTokens",
    "Source",
    "classify_column",
    "common_suffix",
    "group_features",
    "grouped_select_data",
    "infer_data_type",
    "measurement_columns",
    "plottable_columns",
    "resolve_column",
    "scene_tokens",
    "search_features",
]

Family = Literal[
    "morphology",
    "intensity",
    "texture",
    "location",
    "neighbors",
    "tracking",
    "classifier",
    "embedding",
    "id",
    "metadata",
    "other",
]
Source = Literal["gpu", "cp", "emb", "other"]
DataType = Literal[
    "timelapse_tracked",
    "timelapse_untracked",
    "plate",
    "single_timepoint_multiscene",
    "single_timepoint",
]

FAMILIES: tuple[Family, ...] = (
    "morphology",
    "intensity",
    "texture",
    "neighbors",
    "location",
    "tracking",
    "embedding",
    "classifier",
    "metadata",
    "id",
    "other",
)
DATA_TYPES: tuple[DataType, ...] = (
    "timelapse_tracked",
    "timelapse_untracked",
    "plate",
    "single_timepoint_multiscene",
    "single_timepoint",
)
# Families whose columns are per-object measurements (as opposed to keys, labels and annotations).
MEASUREMENT_FAMILIES: frozenset[Family] = frozenset(
    {"morphology", "intensity", "texture", "neighbors", "location", "tracking", "embedding"}
)
# Default feature set for a phenotypic profile / dimensionality reduction. Location is left out
# (where an object sits is not what it looks like), and so are tracking stats and embeddings,
# which are a different kind of input; pass ``families`` to include them.
PROFILE_FAMILIES: tuple[Family, ...] = ("morphology", "intensity", "texture", "neighbors")

# Mirrors of analytics.track_data constants. track_data imports pandas, which this module must
# not; tests/test_analytics/test_feature_semantics.py pins the two copies together.
_PER_RUN_CLASS_PREFIX = "class__"
_PER_RUN_CONF_PREFIX = "conf__"
_TRACKING_STAT_PREFIX = "trk_"

_SOURCE_LABELS: dict[str, str] = {"gpu": "GPU", "cp": "CP", "emb": "Embedding", "other": "Derived"}
_FAMILY_LABELS: dict[str, str] = {
    "morphology": "Morphology",
    "intensity": "Intensity",
    "texture": "Texture",
    "neighbors": "Neighbors",
    "location": "Location",
    "tracking": "Tracking",
    "embedding": "Embedding",
    "classifier": "Classifier",
    "metadata": "Metadata",
    "id": "Identifiers",
    "other": "Other",
}
_SOURCE_RANK = {"gpu": 0, "cp": 1, "emb": 2, "other": 3}
_FAMILY_RANK = {family: rank for rank, family in enumerate(FAMILIES)}

# Row keys. True when the key itself is numeric.
_ID_COLUMNS: dict[str, bool] = {
    "scene_id": False,
    "scene_key": False,
    "scene": False,
    "position": False,
    "object_id": True,
    "timepoint": True,
    "track_id": True,
    "parent_id": True,
    "label_id": True,
}
_CLASSIFIER_COLUMNS: dict[str, bool] = {
    "predicted_class": False,
    "predicted_class_id": False,
    "confidence": True,
}
_METADATA_COLUMNS = frozenset({"dataset_id", "project"})

# ``(?P<measure>.+?)`` is lazy, so the channel token is the FIRST ``_C<n>`` that is followed by
# a compartment or the end; an image chain after the compartment may contain anything.
_CHANNEL_GRAMMAR = re.compile(
    r"^(?P<source>gpu|cp)_(?P<measure>.+?)_C(?P<ch>\d+)(?:xC(?P<ch2>\d+))?"
    r"(?:_(?P<comp>[A-Za-z][A-Za-z0-9]*)(?:_(?P<chain>.+))?)?$"
)
_DUAL_RATIO = re.compile(r"^(?P<comp>[A-Za-z]+)_C(?P<a>\d+)_C(?P<b>\d+)_(?P<kind>ratio|normdiff|log2ratio)$")
_EMBEDDING = re.compile(r"^emb_(?:(?P<model>.+?)_)?(?P<idx>\d+)$")
_UNIT_TAG = re.compile(r"_(?P<tag>voxels?|um[23]?|unitless)$")
_UNIT_SYMBOLS: dict[str, str | None] = {
    "um": "µm",
    "um2": "µm²",
    "um3": "µm³",
    "voxel": "voxel",
    "voxels": "voxel",
    "unitless": None,
}
# List-valued columns (a ";"-joined id list per object): not plottable, not a profile feature.
_NON_SCALAR = re.compile(r"NeighborLabelIDs")

_GPU_LABELS = {
    "volume": "Volume",
    "area": "Area",
    "voxels": "Volume",
    "int_mean": "Mean intensity",
    "int_std": "Intensity SD",
    "int_min": "Min intensity",
    "int_max": "Max intensity",
    "int_sum": "Integrated intensity",
    "int_median": "Median intensity",
    "min": "Min intensity",
    "max": "Max intensity",
}
_GPU_CENTROID = re.compile(r"^centroid_(?P<axis>[xyz])$")
_GPU_BBOX = re.compile(r"^bbox_(?P<axis>[xyz])(?P<end>min|max)$")

_CP_ID = re.compile(r"ObjectNumber|^Number_Object")
# Haralick texture is ``<Measure>_<scale>_<angle>_<levels>``; ``Correlation_3_00_64`` is texture,
# ``Correlation_Pearson`` is colocalization (intensity). Texture is matched first.
_CP_TEXTURE = re.compile(
    r"^(?:Texture_.+|Granularity_\d+|"
    r"(?:AngularSecondMoment|Contrast|Correlation|Variance|InverseDifferenceMoment|SumAverage|SumVariance"
    r"|SumEntropy|Entropy|DifferenceVariance|DifferenceEntropy|InfoMeas[12])_\d+_\d+(?:_\d+)?)$"
)
_CP_LOCATION = re.compile(r"^(?:Location_.+|Center_[XYZ]|BoundingBox(?:Minimum|Maximum)_[XYZ])$")
_CP_INTENSITY = re.compile(r"^(?:Intensity_.+|RadialDistribution_.+|Correlation_.+)$")
_CP_NEIGHBORS = re.compile(
    r"^(?:Neighbors_.+|NumberOfNeighbors|PercentTouching|FirstClosestDistance|SecondClosestDistance"
    r"|AngleBetweenNeighbors|NeighborLabelIDs)$"
)
_CP_MORPHOLOGY = re.compile(
    r"^(?:AreaShape_.+|Area|Volume|Perimeter(?:Crofton)?|ConvexArea|ConvexVolume|FilledArea|FilledVolume"
    r"|SurfaceArea|Eccentricity|Solidity|Extent|EulerNumber|FormFactor|Compactness|Orientation"
    r"|MajorAxisLength|MinorAxisLength|EquivalentDiameter|BoundingBox(?:Area|Volume)"
    r"|(?:Maximum|Median|Mean)Radius|(?:Min|Max)FeretDiameter(?:_[XYZ]{2})?|Sphericity"
    r"|Zernike_\d+_\d+(?:_[XYZ]{2})?|(?:Central|Normalized|Spatial)Moment_\d+_\d+|HuMoment_\d+"
    r"|InertiaTensor(?:Eigenvalues)?_.+)$"
)
# Module prefixes that only repeat what the measure name already says, and their label form.
_CP_LABEL_PREFIXES = {"Intensity_": "", "AreaShape_": "", "Texture_": "", "RadialDistribution_": "Radial "}

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEARCH_WORD_SPLIT = re.compile(r"[^0-9a-zµ²³]+")

_BARCODE = re.compile(r"^\d{10}$")
_DATE = re.compile(r"^\d{8}$")
_SCENE = re.compile(r"^S\d+$")
# Two or more letters then digits (Nikon1, Zeiss2). One letter would also take wells (B02),
# channel/time/z tokens (C1, T0100, Z00) and the scene token itself (S12).
_INSTRUMENT = re.compile(r"^[A-Za-z]{2,}\d+$")
_NOT_INSTRUMENT = re.compile(r"^(?:tp|TP|Tp)\d+$")
_DATE_YEARS = range(1990, 2100)


@dataclass(frozen=True)
class ColumnInfo:
    """What one feature-table column is, parsed from its name.

    ``family`` is the kind of column (morphology, intensity, ..., id, metadata). ``measurement``
    is the display name of what is measured ("Mean Intensity"). ``stem`` is the name without its
    image chain, the form the assistant quotes and :func:`resolve_column` accepts.
    ``numeric_hint`` is True when the name says numeric scalar, False when it says categorical
    or list-valued, and None when the name cannot tell (``Metadata_*``, unparsed names).
    """

    column: str
    source: Source
    family: Family
    measurement: str
    channel: str | None
    compartment: str | None
    image_chain: str | None
    unit: str | None
    numeric_hint: bool | None
    stem: str
    short_label: str
    group: str

    @property
    def is_measurement(self) -> bool:
        """True for a numeric scalar per-object measurement (not a key, label or list)."""
        return self.family in MEASUREMENT_FAMILIES and self.numeric_hint is True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SceneTokens:
    """Acquisition facts parsed from a scene name such as ``3500008161_20251118_Nikon1_25.23_40.6_S12``.

    ``date`` is the validated ``yyyymmdd`` text. ``extras`` keeps every other token in order.
    ``source`` records where the facts came from; this module only ever parses names.
    """

    barcode: str | None
    date: str | None
    instrument: str | None
    scene: str | None
    extras: tuple[str, ...] = ()
    source: str = "parsed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ColumnResolutionError(ValueError):
    """A column name matched no column, or more than one.

    ``candidates`` lists the columns an ambiguous name matched; ``suggestions`` the close
    matches for an unknown one. Both are empty when they do not apply.
    """

    def __init__(self, message: str, *, candidates: Sequence[str] = (), suggestions: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.candidates = tuple(candidates)
        self.suggestions = tuple(suggestions)


# --------------------------------------------------------------------------- parsing


def _humanize(text: str) -> str:
    """``MeanIntensityEdge`` -> ``Mean Intensity Edge``; ``final_age`` -> ``Final age``."""
    words = [_CAMEL_BOUNDARY.sub(" ", part) for part in text.split("_") if part]
    joined = " ".join(words)
    return joined[:1].upper() + joined[1:]


def _short_label(measurement: str, unit: str | None, channel: str | None, compartment: str | None) -> str:
    parts = [measurement]
    if unit:
        parts.append(unit)
    where = " ".join(p for p in (channel, compartment) if p)
    if where:
        parts.append(where)
    return " · ".join(parts)


def _group(source: str, family: str, channel: str | None, compartment: str | None) -> str:
    where = " ".join(p for p in (channel, compartment) if p)
    if source in ("gpu", "cp"):
        parts = [_SOURCE_LABELS[source], _FAMILY_LABELS[family]]
    else:
        parts = [_FAMILY_LABELS[family]]
    if where:
        parts.append(where)
    return " › ".join(parts)


def _split_unit(measure: str) -> tuple[str, str | None]:
    """Strip a trailing unit tag: ``Volume_um3`` -> (``Volume``, ``µm³``)."""
    match = _UNIT_TAG.search(measure)
    if not match or match.start() == 0:
        return measure, None
    return measure[: match.start()], _UNIT_SYMBOLS[match.group("tag")]


def _gpu_family_and_label(core: str) -> tuple[Family, str]:
    if core in ("volume", "area", "voxels"):
        return "morphology", _GPU_LABELS[core]
    if core.startswith("int_") or core in ("min", "max"):
        return "intensity", _GPU_LABELS.get(core, _humanize(core))
    centroid = _GPU_CENTROID.match(core)
    if centroid:
        return "location", f"Centroid {centroid.group('axis').upper()}"
    bbox = _GPU_BBOX.match(core)
    if bbox:
        return "location", f"BBox {bbox.group('axis').upper()} {bbox.group('end')}"
    return "other", _humanize(core)


def _cp_family(core: str) -> Family:
    if _CP_ID.search(core):
        return "id"
    if _CP_TEXTURE.match(core):
        return "texture"
    if _CP_LOCATION.match(core):
        return "location"
    if _CP_INTENSITY.match(core):
        return "intensity"
    if _CP_NEIGHBORS.match(core):
        return "neighbors"
    if _CP_MORPHOLOGY.match(core):
        return "morphology"
    return "other"


def _cp_label(core: str) -> str:
    for prefix, replacement in _CP_LABEL_PREFIXES.items():
        if core.startswith(prefix) and len(core) > len(prefix):
            return replacement + _humanize(core[len(prefix) :])
    return _humanize(core)


def _info(
    column: str,
    *,
    source: Source,
    family: Family,
    measurement: str,
    numeric_hint: bool | None,
    channel: str | None = None,
    compartment: str | None = None,
    image_chain: str | None = None,
    unit: str | None = None,
    label: str | None = None,
    group: str | None = None,
) -> ColumnInfo:
    stem = column[: -(len(image_chain) + 1)] if image_chain else column
    return ColumnInfo(
        column=column,
        source=source,
        family=family,
        measurement=measurement,
        channel=channel,
        compartment=compartment,
        image_chain=image_chain,
        unit=unit,
        numeric_hint=numeric_hint,
        stem=stem,
        short_label=label if label is not None else _short_label(measurement, unit, channel, compartment),
        group=group if group is not None else _group(source, family, channel, compartment),
    )


@functools.lru_cache(maxsize=16384)
def _classify(column: str) -> ColumnInfo:
    if column in _ID_COLUMNS:
        return _info(column, source="other", family="id", measurement=column, numeric_hint=_ID_COLUMNS[column])
    if column in _CLASSIFIER_COLUMNS or column.startswith(("prob_", _PER_RUN_CLASS_PREFIX, _PER_RUN_CONF_PREFIX)):
        numeric = _CLASSIFIER_COLUMNS.get(column, not column.startswith(_PER_RUN_CLASS_PREFIX))
        return _info(column, source="other", family="classifier", measurement=column, numeric_hint=numeric)
    if column.startswith("Metadata_") or column in _METADATA_COLUMNS:
        name = column.removeprefix("Metadata_") or column
        return _info(
            column,
            source="other",
            family="metadata",
            measurement=name,
            numeric_hint=None if column.startswith("Metadata_") else False,
            label=name,
        )
    if column.startswith(_TRACKING_STAT_PREFIX) and len(column) > len(_TRACKING_STAT_PREFIX):
        stat = column[len(_TRACKING_STAT_PREFIX) :]
        family: Family = "id" if stat.endswith("_number") else "tracking"
        return _info(column, source="other", family=family, measurement=_humanize(stat), numeric_hint=True)

    embedding = _EMBEDDING.match(column)
    if embedding:
        model = embedding.group("model")
        idx = embedding.group("idx")
        measurement = f"{model} {idx}" if model else f"Dim {idx}"
        group = f"Embedding › {model}" if model else "Embedding"
        return _info(
            column,
            source="emb",
            family="embedding",
            measurement=measurement,
            numeric_hint=True,
            label=measurement,
            group=group,
        )

    grammar = _CHANNEL_GRAMMAR.match(column)
    if grammar:
        source = cast("Source", grammar.group("source"))
        core, unit = _split_unit(grammar.group("measure"))
        if source == "gpu":
            family, measurement = _gpu_family_and_label(core)
            if core == "voxels":
                unit = "voxel"
        else:
            family, measurement = _cp_family(core), _cp_label(core)
        ch2 = grammar.group("ch2")
        channel = f"C{grammar.group('ch')}" + (f"xC{ch2}" if ch2 is not None else "")
        return _info(
            column,
            source=source,
            family=family,
            measurement=measurement,
            numeric_hint=not _NON_SCALAR.search(core),
            channel=channel,
            compartment=grammar.group("comp"),
            image_chain=grammar.group("chain"),
            unit=unit,
        )

    ratio = _DUAL_RATIO.match(column)
    if ratio:
        measurement = {
            "ratio": "Intensity ratio",
            "normdiff": "Normalized intensity difference",
            "log2ratio": "Log2 intensity ratio",
        }[ratio.group("kind")]
        return _info(
            column,
            source="other",
            family="intensity",
            measurement=measurement,
            numeric_hint=True,
            channel=f"C{ratio.group('a')}xC{ratio.group('b')}",
            compartment=ratio.group("comp"),
        )

    return _info(column, source="other", family="other", measurement=column, numeric_hint=None, label=column)


def classify_column(name: object) -> ColumnInfo:
    """Parse one column name into a :class:`ColumnInfo` (cached; never raises).

    An unrecognised name is family ``other`` with its raw name as ``short_label``.
    """
    return _classify(str(name))


def _unique_infos(columns: Iterable[object]) -> list[ColumnInfo]:
    return [_classify(c) for c in dict.fromkeys(str(c) for c in columns)]


# --------------------------------------------------------------------------- column sets


def common_suffix(columns: Iterable[object]) -> str:
    """The repeated image-chain suffix, with its leading underscore, or ``""``.

    Only ``gpu_*`` columns carry the chain (``_BROffsetCorrected_AttenuationCorrected_Denoised_Crop``),
    so this is the most common chain among the columns that have one, provided at least two
    share it. A table built from two chains returns the more common one.
    """
    counts = Counter(info.image_chain for info in _unique_infos(columns) if info.image_chain)
    if not counts:
        return ""
    chain, n = counts.most_common(1)[0]
    return f"_{chain}" if n >= 2 else ""


def _validate_families(families: Iterable[str]) -> frozenset[str]:
    wanted = frozenset(families)
    unknown = sorted(wanted - set(FAMILIES))
    if unknown:
        raise ValueError(f"Unknown feature families {unknown}. Valid families: {list(FAMILIES)}.")
    return wanted


def measurement_columns(columns: Iterable[object], families: Iterable[str] = PROFILE_FAMILIES) -> list[str]:
    """Numeric scalar measurement columns of the given families, in input order.

    The default (morphology, intensity, texture, neighbors) is the feature set for a profile or
    a dimensionality reduction: no keys, class labels, metadata, positions or list columns.
    """
    wanted = _validate_families(families)
    return [info.column for info in _unique_infos(columns) if info.family in wanted and info.numeric_hint is True]


def plottable_columns(
    columns: Iterable[object],
    *,
    non_null_counts: Mapping[str, int] | None = None,
    distinct_counts: Mapping[str, int] | None = None,
) -> list[str]:
    """Drop the columns a feature picker should not offer.

    Removes list-valued columns (``cp_NeighborLabelIDs_*``) by name, and, given the column
    facts, every all-NULL column (``non_null_counts[c] == 0``) and every constant one (at most
    one distinct non-NULL value). A column missing from the facts is kept: unknown is not empty.
    """
    out: list[str] = []
    for column in dict.fromkeys(str(c) for c in columns):
        if _NON_SCALAR.search(column):
            continue
        if non_null_counts is not None and column in non_null_counts and non_null_counts[column] <= 0:
            continue
        if distinct_counts is not None and column in distinct_counts and distinct_counts[column] <= 1:
            continue
        out.append(column)
    return out


def resolve_column(name: str, columns: Sequence[object]) -> str:
    """Return the one column ``name`` refers to.

    Accepts the exact column, or any ``_``-bounded prefix of exactly one column -- which
    includes its stem, the name without the image chain (``gpu_volume_um3_C0_nuclei``). Case is
    ignored only when the case-sensitive lookup finds nothing.

    Raises:
        ColumnResolutionError: listing the candidates when ``name`` matches several columns,
            or close-match suggestions when it matches none.
    """
    names = list(dict.fromkeys(str(c) for c in columns))
    query = str(name).strip()
    if query in names:
        return query

    def lookup(fold: bool) -> list[str]:
        q = query.lower() if fold else query
        keyed = [(c.lower() if fold else c, c) for c in names]
        exact = [c for key, c in keyed if key == q]
        return exact or [c for key, c in keyed if key.startswith(q + "_")]

    matches = lookup(fold=False) or lookup(fold=True)
    if len(matches) == 1:
        return matches[0]
    if matches:
        shown = ", ".join(matches[:10]) + (f", ... ({len(matches)} in total)" if len(matches) > 10 else "")
        raise ColumnResolutionError(
            f"Column {query!r} is ambiguous: it matches {len(matches)} columns ({shown}). Pass one of them exactly.",
            candidates=matches,
        )
    pool = list(dict.fromkeys([*names, *(_classify(c).stem for c in names)]))
    suggestions = difflib.get_close_matches(query, pool, n=5, cutoff=0.6)
    hint = (
        f" Did you mean: {', '.join(suggestions)}?" if suggestions else f" No close match among {len(names)} columns."
    )
    raise ColumnResolutionError(f"Unknown column {query!r}.{hint}", suggestions=suggestions)


# --------------------------------------------------------------------------- grouping and search


def group_features(columns: Iterable[object]) -> dict[str, list[ColumnInfo]]:
    """Group columns by :attr:`ColumnInfo.group` (Source › Family › Channel compartment).

    Groups are ordered GPU, CP, embeddings, then derived/tracking/classifier/metadata/id/other,
    and by family within a source (morphology, intensity, texture, neighbors, location, ...);
    columns keep their input order inside a group.
    """
    groups: dict[str, list[ColumnInfo]] = {}
    rank: dict[str, tuple[int, int, int]] = {}
    for idx, info in enumerate(_unique_infos(columns)):
        if info.group not in groups:
            groups[info.group] = []
            rank[info.group] = (_SOURCE_RANK[info.source], _FAMILY_RANK[info.family], idx)
        groups[info.group].append(info)
    return {key: groups[key] for key in sorted(groups, key=rank.__getitem__)}


def _distinct_labels(infos: Sequence[ColumnInfo]) -> dict[str, str]:
    """``short_label`` per column, extended only where two columns would read the same.

    A clash first gains the source ("· GPU" / "· CP"), then the image chain, then falls back to
    the raw column name, so every option in a picker is distinguishable once selected.
    """
    labels = {info.column: info.short_label for info in infos}
    refinements = (
        lambda info, label: f"{label} · {_SOURCE_LABELS[info.source]}" if info.source in ("gpu", "cp") else label,
        lambda info, label: f"{label} · {info.image_chain}" if info.image_chain else label,
        lambda info, label: info.column,
    )
    for refine in refinements:
        counts = Counter(labels.values())
        clashing = [info for info in infos if counts[labels[info.column]] > 1]
        if not clashing:
            break
        for info in clashing:
            labels[info.column] = refine(info, labels[info.column])
    return labels


def grouped_select_data(columns: Iterable[object]) -> list[dict[str, Any]]:
    """Grouped options for a DMC ``Select``/``MultiSelect``: ``[{"group", "items": [{"value", "label"}]}]``.

    Values are the raw column names; labels are short labels, disambiguated where two would
    otherwise read the same.
    """
    groups = group_features(columns)
    labels = _distinct_labels([info for members in groups.values() for info in members])
    return [
        {"group": group, "items": [{"value": info.column, "label": labels[info.column]} for info in members]}
        for group, members in groups.items()
    ]


@functools.lru_cache(maxsize=16384)
def _search_keys(column: str) -> tuple[frozenset[str], tuple[str, ...], str]:
    info = _classify(column)
    fields = frozenset(f.lower() for f in (info.channel, info.compartment, info.source, info.family) if f)
    words = tuple(w for w in _SEARCH_WORD_SPLIT.split(f"{info.short_label} {info.measurement}".lower()) if w)
    haystack = f"{info.column} {info.short_label} {info.group}".lower()
    return fields, words, haystack


def _match_score(column: str, tokens: Sequence[str]) -> int:
    fields, words, haystack = _search_keys(column)
    total = 0
    for token in tokens:
        if token in fields:
            total += 3
        elif any(word.startswith(token) for word in words):
            total += 2
        elif token in haystack:
            total += 1
        else:
            return 0
    return total


def search_features(query: str, columns: Iterable[object], *, limit: int | None = None) -> list[ColumnInfo]:
    """Columns matching every whitespace-separated token of ``query``, best first.

    Case-insensitive. A token scores 3 when it equals the channel, compartment, source or family
    ("C0", "nuclei", "cp", "texture"), 2 when it starts a word of the label ("mean" in "Mean
    Intensity"), 1 when it occurs anywhere in the column name, label or group; a column missing
    any token is dropped. Ties keep input order, and an exact column name ranks first. An
    empty query returns every column.
    """
    infos = _unique_infos(columns)
    tokens = str(query).lower().split()
    if not tokens:
        return infos[:limit] if limit is not None else infos
    exact = str(query).strip()
    scored: list[tuple[int, int, ColumnInfo]] = []
    for idx, info in enumerate(infos):
        score = 1000 if info.column == exact else _match_score(info.column, tokens)
        if score:
            scored.append((-score, idx, info))
    scored.sort(key=lambda item: (item[0], item[1]))
    ranked = [info for _, _, info in scored]
    return ranked[:limit] if limit is not None else ranked


# --------------------------------------------------------------------------- scenes and data type


def _valid_date(token: str) -> bool:
    if not _DATE.match(token):
        return False
    try:
        parsed = datetime.strptime(token, "%Y%m%d")
    except ValueError:
        return False
    return parsed.year in _DATE_YEARS


def scene_tokens(scene_id: object) -> SceneTokens:
    """Split a BFS scene name on ``_`` into barcode, date, instrument and scene.

    - barcode: the first 10-digit token (a plate barcode);
    - date: the first ``yyyymmdd`` token that is a real calendar date (1990-2099);
    - instrument: the first token of two or more letters then digits (``Nikon1``), which
      excludes the scene token, wells and ``tp<n>``;
    - scene: the last ``S<n>`` token.

    Everything else lands in ``extras``, in order. Names without these tokens give None fields.
    """
    tokens = [t for t in ("" if scene_id is None else str(scene_id)).split("_") if t]
    barcode = date = instrument = scene = None
    scene_idx = next((i for i in range(len(tokens) - 1, -1, -1) if _SCENE.match(tokens[i])), None)
    extras: list[str] = []
    for idx, token in enumerate(tokens):
        if idx == scene_idx:
            scene = token
        elif barcode is None and _BARCODE.match(token):
            barcode = token
        elif date is None and _valid_date(token):
            date = token
        elif instrument is None and _INSTRUMENT.match(token) and not _NOT_INSTRUMENT.match(token):
            instrument = token
        else:
            extras.append(token)
    return SceneTokens(barcode=barcode, date=date, instrument=instrument, scene=scene, extras=tuple(extras))


def infer_data_type(n_timepoints: int, n_tracked_rows: int, n_scenes: int, has_well_ids: bool) -> DataType:
    """Classify a dataset for the assistant from a few counts.

    More than one timepoint makes it a timelapse, tracked when any row has a track id. A single
    timepoint is a plate when wells are known, otherwise multi-scene or single by scene count.
    Whether the data is 3-D is an orthogonal flag and does not change the type.
    """
    if n_timepoints > 1:
        return "timelapse_tracked" if n_tracked_rows > 0 else "timelapse_untracked"
    if has_well_ids:
        return "plate"
    return "single_timepoint_multiscene" if n_scenes > 1 else "single_timepoint"
