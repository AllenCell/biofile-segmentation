"""Turn a published DeepCellMorpho well-embedding pickle into a BFS feature table.

The pickles under ``embeddings/JUMP_CP/<stage>/<model>/jump_cp_<source>.pkl`` hold one row per
well: feature columns ``"<i> RAW_VALUE"`` and JUMP metadata. This writes them in BFS's schema so
``bfs profile`` can score them like any project's features:

- features become ``emb_<model>_<i>`` (the embedding family);
- ``Metadata_Plate``, ``Metadata_Well`` and ``Metadata_Source`` keep their names,
  ``Metadata_batch_id`` becomes ``Metadata_Batch`` and the target becomes ``Metadata_paper_target``
  (the plate join's names);
- ``broad_sample``, ``compoundNumber``, ``pert_iname``, ``pert_type`` and ``control_type`` gain the
  ``Metadata_`` prefix (the pickle's own, empty ``Metadata_control_type`` is replaced);
- each well becomes one object of scene ``<plate>_<well>_site1_S0``, so profiling's
  object -> site -> well aggregation leaves its vector unchanged.

Usage (from the repository root):
    python scripts/import_published_embeddings.py <pickle> <project>/features/features.parquet --model dinov2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RENAMES = {
    "Metadata_batch_id": "Metadata_Batch",
    "target": "Metadata_paper_target",
    "broad_sample": "Metadata_broad_sample",
    "compoundNumber": "Metadata_compoundNumber",
    "pert_iname": "Metadata_pert_iname",
    "pert_type": "Metadata_pert_type",
    "control_type": "Metadata_control_type",
}
KEPT = ("Metadata_Source", "Metadata_Plate", "Metadata_Well")


def convert(table: pd.DataFrame, model: str) -> pd.DataFrame:
    features = [c for c in table.columns if "RAW_VALUE" in str(c)]
    if not features:
        raise ValueError("No '<i> RAW_VALUE' feature columns; is this a DeepCellMorpho embedding pickle?")
    meta = table[[c for c in (*KEPT, *RENAMES) if c in table.columns]].rename(columns=RENAMES)
    meta = meta.astype("string")
    out = pd.DataFrame(
        {
            "scene_id": (meta["Metadata_Plate"] + "_" + meta["Metadata_Well"] + "_site1_S0").to_numpy(),
            "timepoint": 1,
            "object_id": 1,
        }
    )
    out = pd.concat([out, meta.reset_index(drop=True)], axis=1)
    emb = table[features].astype("float64").reset_index(drop=True)
    emb.columns = [f"emb_{model}_{str(c).split()[0]}" for c in features]
    return pd.concat([out, emb], axis=1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", type=Path)
    ap.add_argument("out", type=Path, help="feature table to write (.parquet)")
    ap.add_argument("--model", default="dinov2", help="embedding name in the emb_<model>_<i> columns")
    args = ap.parse_args(argv)
    table = pd.read_pickle(args.pickle)
    out = convert(table, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"{args.out}: {len(out)} wells, {out.columns.str.startswith('emb_').sum()} emb_ columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
