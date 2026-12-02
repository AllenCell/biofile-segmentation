# Analytics: Cross-Run Feature Catalog and Training Sets

BFS2 ships with a DuckDB-backed analytics layer (`bfs2.analytics`) for
querying and pooling feature tables across **multiple processing runs**, even
when those runs produced different feature columns. It is exposed via:

- **Auto-registration**: every successful `bfs features` run is registered in a
  global catalog on completion.
- **Streamlit Classification page**: a "Pool runs from feature catalog" panel
  lets you select multiple registered runs and build a single pooled training
  table for the existing classifier.
- **CLI**: `bfs analytics …` (and the original `bfs query`).
- **REST**: endpoints under `/api/v1/catalog/…`.

## Concept

A **feature run** is a directory of Parquet files (the output of feature
extraction). Each run is identified by a `run_id`. The **catalog**
(`_catalog.json`) tracks all registered runs. **Tags** group runs into named
collections (e.g., `cohort:hela`, `experiment:2026-05-12`). A **training set**
is just "all runs carrying tag X" plus a union mode that controls how schema
differences are reconciled.

## Catalog location

The global catalog is resolved in this order (highest first):

1. Explicit `--catalog-dir` flag (CLI/REST) or `FeatureCatalog.from_global(catalog_dir=...)`
2. CSV parameter `analytics_catalog_dir`
3. Environment variable `BFS2_CATALOG_DIR`
4. Default `~/.bfs2/catalog`

The directory is created lazily on first write. In container/Beaker runs,
point `BFS2_CATALOG_DIR` at a network-mounted location so all replicas write
into the same catalog.

## Auto-registration

When `bfs2.api.run_features()` finishes successfully, it calls
`_auto_register_features` to register the run in the global catalog with
metadata pulled from the run manifest (`config_hash`, `git_commit`, channels).
The hook is a no-op if:

- The run failed (`result.success is False`),
- DuckDB is not installed,
- `analytics_auto_register` is set to `False` in CSV,
- The output directory has no `*.parquet` files.

To disable, set the CSV parameter:

```csv
analytics_auto_register,False,analytics,...
```

## CLI

```bash
# List everything
bfs analytics list
bfs analytics list --tag cohort:hela --output json

# Manual registration (when auto-register is disabled or for legacy runs)
bfs analytics register run_001 /path/to/output_dir/features --tags cohort:hela

# Tagging
bfs analytics tag run_001 cohort:hela,batch:2026-05
bfs analytics tags                     # list all tags and members
bfs analytics untag run_001 batch:2026-05

# Remove a run from the catalog (its Parquet files are left in place)
bfs analytics unregister run_001

# Export a pooled training set for ML
bfs analytics export-training-set \
    --output train.parquet \
    --tag cohort:hela \
    --union-mode by_name \
    --columns area,intensity_mean,sphericity
```

The original `bfs query` command (per-project SQL) is unchanged.

## Streamlit Classification Page

The Classification page's "Training Data" tab has a new collapsible **"Pool
runs from feature catalog (cross-run training)"** panel:

1. Multi-select the registered runs you want to pool. Tag-filter narrows the
   list when the catalog has many runs.
2. Choose a **Schema mode**:
   - **by_name** (default): keep every column; rows from runs missing a column
     get NaN. Most classifiers handle this with a `SimpleImputer`.
   - **intersect**: keep only columns that exist in every selected run.
   - **all**: assume identical schemas. Fails on column-count mismatch.
3. Click **Build pooled training set**. The pooled DataFrame is written to
   `{project_root}/classification/pooled_training.parquet` and the pipeline's
   "Train Model" / "Predict" tabs automatically use it.
4. (Optional) Type a tag name in **Save selection as tag** and apply it so the
   same group can be reloaded later via the tag filter.

While a pool is active, the single-file features selectbox is disabled. Click
**Disable pool** to revert to the legacy single-file workflow.

## Union modes (schema reconciliation)

| Mode | Behavior | When to use |
|------|----------|-------------|
| `by_name` | DuckDB `UNION ALL BY NAME` — fills missing columns with NULL | Default. Runs have overlapping but not identical schemas |
| `intersect` | Reduces to columns present in every run | Strict schema; you'd rather lose columns than impute |
| `all` | Plain `UNION ALL` — positional | Identical schemas only; fastest |

## REST API

All endpoints accept `?catalog_dir=...` to override the catalog location:

```http
GET    /api/v1/catalog/runs                 # list (optional ?tag=...)
GET    /api/v1/catalog/runs/{run_id}        # info + summary stats
POST   /api/v1/catalog/runs                 # register (RegisterRunModel body)
POST   /api/v1/catalog/runs/{run_id}/tags   # apply tags
DELETE /api/v1/catalog/runs/{run_id}/tags   # remove tags
GET    /api/v1/catalog/tags                 # all tags → run_ids
POST   /api/v1/catalog/training-sets/export # pooled training set
```

The export endpoint guards against path traversal: `output_path` must resolve
inside the catalog directory.

```bash
# List runs
curl http://localhost:8000/api/v1/catalog/runs | jq

# Export a training set
curl -X POST http://localhost:8000/api/v1/catalog/training-sets/export \
  -H 'content-type: application/json' \
  -d '{
        "output_path": "~/.bfs2/catalog/training_sets/hela.parquet",
        "tag": "cohort:hela",
        "union_mode": "by_name",
        "format": "parquet"
      }'
```

## Python API

```python
from bfs2.analytics import FeatureCatalog, FeatureQuery

catalog = FeatureCatalog.from_global()
for run in catalog.list_runs(tag="cohort:hela"):
    print(run.run_id, run.path, run.tags)

query = FeatureQuery(catalog)
result = query.export_training_set(
    output_path="/tmp/train.parquet",
    tag="cohort:hela",
    union_mode="by_name",
)
print(result.num_rows, result.columns)
```

## Troubleshooting

**`501 DuckDB not installed`** — install with `pip install duckdb` (also
exposed as the `analytics` extra).

**`No common columns across selected runs`** — using `union_mode="intersect"`
on runs whose feature sets do not overlap. Switch to `by_name` (NaN-fills) or
broaden the column set.

**`run_id '...' is already registered with ...`** — two runs share an ID
across projects. Pass `--force` (CLI) or `force=true` (API) to overwrite, or
re-run with a different `run_id`.

**Tag rejected as invalid** — tags must match `^[a-zA-Z0-9_\-:]+$`. Spaces and
slashes are not allowed; use `:` for namespacing (`cohort:hela`).
