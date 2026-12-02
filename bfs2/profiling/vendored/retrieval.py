# Vendored from DeepCellMorpho `profiling/retrieval.py` (Derek Thirstrup's fork of the Abdelmoula et al. code,
# commit fc8715c, Apache-2.0). BFS imports `deepcellmorpho.profiling` when it is installed and falls
# back to this copy; tests/test_profiling/test_vendored_parity.py checks the two agree.
# Edit only to keep BFS's ruff/mypy gates green -- behaviour must stay identical to the fork.
"""copairs retrieval tasks of Abdelmoula et al., Nature Methods 2026.

Three tasks, each run on well-level profiles that are first aggregated (median by default)
to one profile per group:

- **PNSB** (reproducibility): a compound must retrieve its own profiles from OTHER
  experimental batches. Profiles are batch-level medians per compound; positives share the
  compound and differ in batch; negatives are every profile of another compound.
- **PNSBW**: PNSB plus well-position exclusion. Profiles are medians per (compound, batch,
  well) and positives must differ in batch AND well, so only compounds plated at two or more
  well positions qualify (on Target-2 these are the 14 ``poscon_diverse`` compounds).
- **NSCB** (biological relevance): a compound must retrieve OTHER compounds sharing its gene
  target, from other batches. Profiles are medians per (compound, batch, target); positives
  share the target and differ in compound and batch; negatives have another target and
  come from another batch too ("not same compound or batch": the whole candidate list is
  cross-batch). Similarity is the absolute cosine.

AP is computed per profile, mAP per group (compound or target) with copairs'
``mean_average_precision`` (100,000-draw null, Benjamini-Hochberg correction, seed 0).
The paper's "accuracy" column is the fraction of query profiles whose most similar
candidate (among that query's positives and negatives) is a positive.

Two AP engines give identical numbers: ``"copairs"`` (the paper's tool, used for Target-2)
and ``"dense"`` (exact AP from chunked similarity rows, for tables such as the full
94,464-well source 6 set where copairs would materialise ~10^9 pairs).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

FEATURE_KEY = "RAW_VALUE"
COMPOUND_COL = "broad_sample"
BATCH_COL = "Metadata_batch_id"
TARGET_COL = "target"
WELL_COL = "Metadata_Well"
NEGATIVE_CONTROLS = ("DMSO",)

Engine = Literal["copairs", "dense"]
Distance = Literal["cosine", "abs_cosine"]


@dataclass(frozen=True)
class RetrievalTask:
    """A copairs pair definition plus the aggregation that precedes it."""

    name: str
    group_col: str
    aggregate_by: tuple[str, ...] | None
    pos_sameby: tuple[str, ...]
    pos_diffby: tuple[str, ...]
    neg_sameby: tuple[str, ...]
    neg_diffby: tuple[str, ...]
    distance: Distance = "cosine"

    @property
    def columns(self) -> list[str]:
        cols = (
            self.group_col,
            *self.pos_sameby,
            *self.pos_diffby,
            *self.neg_sameby,
            *self.neg_diffby,
        )
        return list(dict.fromkeys(cols))


@dataclass(frozen=True)
class RetrievalSettings:
    null_size: int = 100_000
    threshold: float = 0.05
    seed: int = 0
    # "copied" is copairs' original per-(n_pos, n_total) AP null, the one the paper's
    # copairs version used; copairs >= 0.6 defaults to a permutation null instead.
    null: str = "copied"
    engine: Engine = "copairs"
    aggregation: Literal["median", "mean"] = "median"
    exclude_queries: tuple[str, ...] = NEGATIVE_CONTROLS


@dataclass
class RetrievalResult:
    task: RetrievalTask
    profiles: pd.DataFrame = field(repr=False)
    ap: pd.DataFrame = field(repr=False)
    map: pd.DataFrame = field(repr=False)

    @property
    def mean_map(self) -> float:
        return float(self.map["mean_average_precision"].mean())

    @property
    def accuracy(self) -> float:
        """Fraction of query profiles whose top-ranked candidate is a positive."""
        return float(self.ap["top1_is_positive"].mean())

    @property
    def fraction_retrieved(self) -> float:
        """Fraction of groups whose mAP is significant after BH correction."""
        return float(self.map["below_corrected_p"].mean())

    def retrieved(self, map_threshold: float) -> pd.Index:
        m = self.map.set_index(self.task.group_col)["mean_average_precision"]
        return m.index[m >= map_threshold]


def pnsb_task(compound_col: str = COMPOUND_COL, batch_col: str = BATCH_COL) -> RetrievalTask:
    return RetrievalTask(
        name="PNSB",
        group_col=compound_col,
        aggregate_by=(compound_col, batch_col),
        pos_sameby=(compound_col,),
        pos_diffby=(batch_col,),
        neg_sameby=(),
        neg_diffby=(compound_col,),
    )


def pnsbw_task(
    compound_col: str = COMPOUND_COL,
    batch_col: str = BATCH_COL,
    well_col: str = WELL_COL,
) -> RetrievalTask:
    return RetrievalTask(
        name="PNSBW",
        group_col=compound_col,
        aggregate_by=(compound_col, batch_col, well_col),
        pos_sameby=(compound_col,),
        pos_diffby=(batch_col, well_col),
        neg_sameby=(),
        neg_diffby=(compound_col,),
    )


def nscb_task(
    target_col: str = TARGET_COL,
    compound_col: str = COMPOUND_COL,
    batch_col: str = BATCH_COL,
    negatives_differ_in_batch: bool = True,
) -> RetrievalTask:
    """NSCB. ``negatives_differ_in_batch=False`` keeps same-batch negatives, which reproduces
    the paper's top-1 accuracy markedly worse (see REPRODUCTION.md)."""
    neg_diffby = (target_col, batch_col) if negatives_differ_in_batch else (target_col,)
    return RetrievalTask(
        name="NSCB",
        group_col=target_col,
        aggregate_by=(compound_col, batch_col, target_col),
        pos_sameby=(target_col,),
        pos_diffby=(batch_col, compound_col),
        neg_sameby=(),
        neg_diffby=neg_diffby,
        distance="abs_cosine",
    )


def feature_columns(df: pd.DataFrame, key: str = FEATURE_KEY) -> list[str]:
    cols = [c for c in df.columns if key in str(c)]
    if not cols:
        raise ValueError(f"No feature columns containing {key!r}; columns are {list(df.columns)[:10]}...")
    return cols


def aggregate_profiles(
    df: pd.DataFrame, by: Sequence[str], features: Sequence[str], how: str = "median"
) -> pd.DataFrame:
    """One profile per group of ``by``; rows with a missing key are dropped."""
    missing = [c for c in by if c not in df.columns]
    if missing:
        raise KeyError(f"Aggregation columns {missing} not in the table")
    return df.groupby(list(by), as_index=False, dropna=True, observed=True)[list(features)].agg(how)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def _codes(meta: pd.DataFrame, cols: Sequence[str]) -> list[np.ndarray]:
    return [pd.factorize(meta[c], use_na_sentinel=True)[0] for c in cols]


def _dense_average_precision(
    meta: pd.DataFrame,
    feats: np.ndarray,
    task: RetrievalTask,
    queries: np.ndarray | None = None,
    chunk: int = 256,
) -> pd.DataFrame:
    """Exact AP per query row from similarity rows, with copairs' pair semantics.

    ``sameby`` requires equality in every listed column, ``diffby`` inequality in every listed
    column, and a profile is never paired with itself. Similarity ties are broken against the
    positive (a negative tied with a positive ranks above it). Rows outside ``queries`` get NaN
    AP but still serve as candidates.
    """
    from copairs.map.normalization import normalize_ap

    x = _unit_rows(feats)
    n = len(x)
    queries = np.arange(n) if queries is None else np.asarray(queries)
    ps, pd_, ns, nd = (_codes(meta, c) for c in (task.pos_sameby, task.pos_diffby, task.neg_sameby, task.neg_diffby))
    ap = np.full(n, np.nan)
    n_pos = np.zeros(n, dtype=np.int64)
    n_neg = np.zeros(n, dtype=np.int64)
    top1 = np.zeros(n, dtype=bool)
    every = np.arange(n)
    for start in range(0, len(queries), chunk):
        rows = queries[start : start + chunk]
        sim = x[rows] @ x.T
        if task.distance == "abs_cosine":
            sim = np.abs(sim)
        not_self = rows[:, None] != every[None, :]
        pos = not_self.copy()
        for c in ps:
            pos &= c[rows, None] == c[None, :]
        for c in pd_:
            pos &= c[rows, None] != c[None, :]
        neg = not_self.copy()
        for c in ns:
            neg &= c[rows, None] == c[None, :]
        for c in nd:
            neg &= c[rows, None] != c[None, :]
        neg &= ~pos
        for k, i in enumerate(rows):
            sp = sim[k, pos[k]]
            sn = sim[k, neg[k]]
            n_pos[i], n_neg[i] = sp.size, sn.size
            if sp.size == 0 or sn.size == 0:
                continue
            sp = np.sort(sp)[::-1]
            sn_sorted = np.sort(sn)
            # negatives ranked at or above each positive
            above = sn.size - np.searchsorted(sn_sorted, sp, side="left")
            ranks = np.arange(1, sp.size + 1)
            ap[i] = float(np.mean(ranks / (ranks + above)))
            top1[i] = sp[0] > sn_sorted[-1]
    out = meta.reset_index(drop=True).copy()
    out["average_precision"] = ap
    scored = (n_pos > 0) & (n_neg > 0)
    nap = np.full(n, np.nan)
    nap[scored] = normalize_ap(ap[scored], n_pos[scored], n_neg[scored])
    out["normalized_average_precision"] = nap
    out["n_pos_pairs"] = n_pos
    out["n_total_pairs"] = n_pos + n_neg
    out["top1_is_positive"] = top1
    if len(queries) < n:
        out = out.iloc[np.sort(queries)]
    return out


def _copairs_average_precision(meta: pd.DataFrame, feats: np.ndarray, task: RetrievalTask) -> pd.DataFrame:
    from copairs.map import average_precision
    from copairs.matching import UnpairedException

    meta = meta.reset_index(drop=True)
    try:
        ap, pairs = average_precision(
            meta,
            np.asarray(feats, dtype=np.float64),
            list(task.pos_sameby),
            list(task.pos_diffby),
            list(task.neg_sameby),
            list(task.neg_diffby),
            distance=task.distance,
            progress_bar=False,
            return_pairs=True,
        )
    except UnpairedException as exc:
        raise ValueError(
            f"{task.name}: no query profile has a positive pair ({exc}). Positives need the same "
            f"{list(task.pos_sameby)} and a different {list(task.pos_diffby)}."
        ) from exc
    n = len(meta)
    best = {}
    for kind in ("pos", "neg"):
        p = np.asarray(pairs[kind])
        top = np.full(n, -np.inf)
        if len(p):
            s = np.asarray(pairs["similarity"](p), dtype=np.float64)
            np.maximum.at(top, p[:, 0], s)
            np.maximum.at(top, p[:, 1], s)
        best[kind] = top
    ap.attrs.pop("copairs_pairs", None)
    ap["top1_is_positive"] = best["pos"][ap.index.to_numpy()] > best["neg"][ap.index.to_numpy()]
    return ap


def average_precision(
    meta: pd.DataFrame,
    feats: np.ndarray,
    task: RetrievalTask,
    engine: Engine = "copairs",
    queries: np.ndarray | None = None,
) -> pd.DataFrame:
    """AP per profile: ``meta`` plus ``average_precision``, ``n_pos_pairs``, ``n_total_pairs``
    and ``top1_is_positive``. ``queries`` (row positions, dense engine only) limits which rows
    are scored; every row remains a candidate."""
    missing = [c for c in task.columns if c not in meta.columns]
    if missing:
        raise KeyError(f"{task.name} needs columns {missing}")
    if engine == "copairs":
        if queries is not None:
            raise ValueError("queries= needs engine='dense'; copairs scores every row")
        return _copairs_average_precision(meta[task.columns], feats, task)
    if engine == "dense":
        return _dense_average_precision(meta[task.columns], feats, task, queries)
    raise ValueError(f"engine must be 'copairs' or 'dense', got {engine!r}")


def mean_average_precision(ap: pd.DataFrame, group_col: str, settings: RetrievalSettings) -> pd.DataFrame:
    from copairs.map import mean_average_precision as copairs_map

    valid = ap[ap["n_pos_pairs"] > 0].dropna(subset=["average_precision"])
    out = copairs_map(
        valid,
        [group_col],
        null_size=settings.null_size,
        threshold=settings.threshold,
        seed=settings.seed,
        null=settings.null,
        progress_bar=False,
    )
    return out.reset_index(drop=True)


def run_task(df: pd.DataFrame, task: RetrievalTask, settings: RetrievalSettings | None = None) -> RetrievalResult:
    """Aggregate ``df`` per ``task``, compute AP and mAP, drop control queries."""
    settings = settings or RetrievalSettings()
    feats = feature_columns(df)
    table = df.dropna(subset=task.columns)
    if task.aggregate_by is not None:
        table = aggregate_profiles(table, task.aggregate_by, feats, settings.aggregation)
    table = table.reset_index(drop=True)
    is_query = ~table[task.group_col].isin(settings.exclude_queries).to_numpy()
    queries = np.flatnonzero(is_query) if settings.engine == "dense" else None
    ap = average_precision(table, table[feats].to_numpy(), task, settings.engine, queries)
    ap = ap[~ap[task.group_col].isin(settings.exclude_queries)]
    ap = ap[ap["n_pos_pairs"] > 0].reset_index(drop=True)
    if ap.empty:
        raise ValueError(f"{task.name}: no query profile has a positive pair")
    maps = mean_average_precision(ap, task.group_col, settings)
    return RetrievalResult(task=task, profiles=table.drop(columns=feats), ap=ap, map=maps)


def per_group_map(result: RetrievalResult) -> pd.Series:
    return result.map.set_index(result.task.group_col)["mean_average_precision"]
