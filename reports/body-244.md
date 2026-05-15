## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/244
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-14T18:54:31Z
- **Merge commit:** `9bce2389fe9c25c0e5b9ebbfa2f185832d39cb70`

---

## Original PR description

# Pull Request

## Description

This PR adds a comprehensive cross-run feature catalog system to BFS2, enabling users to:
- Register feature runs from multiple analyses into a shared global catalog
- Tag runs to define training sets (e.g., `cohort:hela`, `batch:2026-05`)
- Pool runs with different schemas into unified training files for ML
- Auto-register successful feature extraction runs
- Query and manage the catalog via CLI, REST API, and Streamlit UI

The catalog is backed by DuckDB and stored in `~/.bfs2/catalog` (configurable), with support for three union modes to handle schema differences: `by_name` (fill NULLs), `intersect` (common columns only), and `all` (strict schema match).

## Type of Change

- [x] New feature (non-breaking change which adds functionality)
- [x] Documentation update

## Changes Made

### Core Analytics Module
- **`bfs2/analytics/catalog.py`**: New `FeatureCatalog` class with:
  - `from_global()` class method for shared catalog access
  - `register_run()`, `unregister_run()` for dataset management
  - `tag_run()`, `untag_run()`, `list_tags()` for tagging
  - `get_all_features()` with union mode support (`by_name`, `intersect`, `all`)
  - Catalog versioning (1.1) with backward compatibility for 1.0
  - `resolve_catalog_dir()` function with precedence: explicit arg > config > env var > default

- **`bfs2/analytics/query.py`**: Extended `FeatureQuery` with:
  - `export_training_set()` method to materialize pooled features to Parquet/CSV
  - `TrainingSetExportResult` dataclass for export metadata
  - Support for filtering by tag or explicit run IDs

### Auto-Registration Hook
- **`bfs2/api.py`**: New `_auto_register_features()` function that:
  - Registers successful feature runs automatically
  - Extracts metadata (channels, git commit, config hash) from manifest
  - Respects `analytics_auto_register` config flag
  - No-op if DuckDB missing or run failed

### CLI Commands
- **`bfs2/cli.py`**: New `AnalyticsCommands` class with subcommands:
  - `bfs analytics list [--tag TAG] [--output json]`
  - `bfs analytics register RUN_ID PATH [--tags TAGS] [--force]`
  - `bfs analytics unregister RUN_ID`
  - `bfs analytics tag RUN_ID TAGS [--replace]`
  - `bfs analytics untag RUN_ID TAGS`
  - `bfs analytics tags` (list all tags and members)
  - `bfs analytics export-training-set [--tag TAG | --run-ids IDS] [--output PATH] [--union-mode MODE]`

### REST API Endpoints
- **`bfs2/service/app.py`**: New catalog endpoints:
  - `GET /api/v1/catalog/runs` (list with optional `?tag=` filter)
  - `GET /api/v1/catalog/runs/{run_id}` (info + stats)
  - `POST /api/v1/catalog/runs` (register)
  - `POST /api/v1/catalog/runs/{run_id}/tags` (tag/untag)
  - `POST /api/v1/catalog/export-training-set` (export)
  - New Pydantic models: `RegisterRunModel`, `TagRunModel`, `ExportTrainingSetModel`

### Streamlit UI Integration
- **`bfs2/ui/streamlit_app/pages/classification.py`**: New "Pool runs from feature catalog" panel:
  - Multi-select registered runs with tag filtering
  - Schema mode selector (by_name/intersect/all)
  - Automatic pooled training set generation to `classification/pooled_training.parquet`
  - Save selection as

https://claude.ai/code/session_012rysc6XprBT3fXFgGcDu6Z

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **New Features**
  * Global cross-run feature catalog with CLI, REST API, and UI support: register/tag runs, list/filter by tag, pool runs, and export pooled training sets with export metadata.

* **Automation**
  * Optional automatic registration of successful feature runs into the global catalog.

* **Configuration**
  * New analytics parameters: catalog directory, auto-register toggle, and default union/merge mode.

* **Documentation**
  * Added analytics workflow, CLI, and parameter guide pages.

* **Tests**
  * Extensive unit and integration tests covering catalog, CLI, REST, UI pooling, export, and auto-registration.

* **Bug Fixes**
  * Output path traversal guard and strengthened input validations.

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/244)

<!-- review_stack_entry_end -->
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-13T22:15:46Z)

**Actionable comments posted: 16**

> [!CAUTION]
> Some comments are outside the diff and can’t be posted inline due to platform limitations.
> 
> 
> 
> <details>
> <summary>⚠️ Outside diff range comments (1)</summary><blockquote>
> 
> <details>
> <summary>bfs2/service/app.py (1)</summary><blockquote>
> 
> `360-368`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Fix pipeline progress base calculation (currently non-sequential).**
> 
> The current `base` formula compares weights and can move progress backward/incorrectly across stages.
> 
>  
> 
> <details>
> <summary>Proposed fix</summary>
> 
> ```diff
>                  stage_weights = {
>                      "preprocessing": 0.1,
>                      "segmentation": 0.5,
>                      "tracking": 0.2,
>                      "features": 0.2,
>                  }
> -                base = sum(w for s, w in stage_weights.items() if stage_weights.get(stage, 0) > w)
> +                stage_order = ["preprocessing", "segmentation", "tracking", "features"]
> +                stage_idx = stage_order.index(stage) if stage in stage_order else 0
> +                base = sum(stage_weights[s] for s in stage_order[:stage_idx])
>                  weight = stage_weights.get(stage, 0.1)
>                  job.progress = base + (current / total) * weight
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/service/app.py` around lines 360 - 368, The base progress is computed
> incorrectly by comparing numeric weights; change it to sum weights of stages
> that come before the current stage in a defined pipeline order. Introduce an
> ordered list like ordered_stages =
> ["preprocessing","segmentation","tracking","features"], compute base =
> sum(stage_weights[s] for s in ordered_stages if s comes before the current
> stage) (handle unknown stage by treating it as last or defaulting base=0), then
> keep weight = stage_weights.get(stage, 0.1) and job.progress = base +
> (current/total)*weight so progress advances monotonically across stages (use the
> symbols stage_weights, ordered_stages, stage, base, weight, current, total,
> job.progress).
> ```
> 
> </details>
> 
> </blockquote></details>
> 
> </blockquote></details>

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>bfs2/config/parameter_schema.py (1)</summary><blockquote>

`712-719`: _⚡ Quick win_

**Add config-time validation for `analytics_default_union_mode`.**

The new field is typed, but CSV/manual values can still be invalid at runtime. Add an explicit check in `BFS2Configuration.validate()` with valid options to fail early.  
 

<details>
<summary>💡 Proposed fix</summary>

```diff
         if not 0.0 <= self.tracking.phenotype_split_confidence <= 1.0:
             messages.append(
                 f"ERROR: tracking.phenotype_split_confidence={self.tracking.phenotype_split_confidence} is out of range. "
                 "Set a value between 0.0 and 1.0 inclusive."
             )
+
+        valid_union_modes = {"all", "by_name", "intersect"}
+        if self.analytics.analytics_default_union_mode not in valid_union_modes:
+            messages.append(
+                "ERROR: analytics.analytics_default_union_mode is invalid. "
+                "Set analytics.analytics_default_union_mode to one of: all, by_name, intersect."
+            )
```
</details>

As per coding guidelines: `Functions must have specific, actionable error messages including what's wrong AND how to fix it. Include context like paths, ranges, and valid options`.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@bfs2/config/parameter_schema.py` around lines 712 - 719,
BFS2Configuration.validate() must explicitly validate
AnalyticsParameters.analytics_default_union_mode against the allowed set
{"all","by_name","intersect"} and raise a clear, actionable ValueError if
invalid; update BFS2Configuration.validate() to read the value (e.g.,
config.analytics.analytics_default_union_mode), check membership against the
valid options, and if not present raise an error message that names the invalid
value, lists the valid options and how to fix it (for example: "Invalid
analytics_default_union_mode: '<value>' — allowed values are: all, by_name,
intersect. Set analytics_default_union_mode to one of these in your config or
CSV"), including any config path or field name for context.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

````
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@bfs2/analytics/catalog.py`:
- Around line 198-215: The _save_catalog function performs a read-modify-write
of self.catalog_path without inter-process locking, so wrap the entire sequence
(read/current-state merge, creation of the temp file, json.dump, and os.replace)
in a cross-process lock to prevent concurrent writers from clobbering each
other; create or use a lock file (e.g., self.catalog_path.with_suffix(".lock"))
and acquire an exclusive file lock (fcntl.flock or a safe library like
portalocker) before accessing self._datasets and writing the temp file, ensure
the lock is released in a finally block and that cleanup (unlinking tmp_path)
and re-raise behavior remain unchanged so the atomic rename still occurs under
the held lock.
- Around line 195-196: The code is silently swallowing JSON/schema errors in the
except (json.JSONDecodeError, KeyError) block which can lead to overwriting a
corrupted catalog; change that block to catch the exception as e, log a clear
error (including the catalog file path and exception), move/rename the corrupted
file to a safe backup name (e.g., append .corrupt.<timestamp>), and either raise
a specific CatalogCorrupted exception or reinitialize the in-memory catalog
while setting a flag to prevent immediate overwrite on save; update the load
routine (the function containing the except) so callers can handle the error
rather than letting subsequent saves silently destroy data.
- Around line 428-430: The code builds SQL identifiers from manifest column
names in col_list and queries and currently interpolates them unsafely; fix by
validating or escaping identifiers before assembly: for each name in common
(used to build col_list) either enforce a strict identifier regex (e.g.
^[A-Za-z_][A-Za-z0-9_]*$) and raise on mismatch, or reliably escape quotes by
replacing any double-quote with two double-quotes and then wrap the result in
double-quotes; update the generator that builds col_list and queries (and keep
run_ids usage) so only validated/escaped identifiers are inserted before calling
self.connection.execute(" UNION ALL ".join(queries)).
- Around line 412-414: The code currently silently drops unknown run_ids by
filtering against self._datasets; change this to fail fast: compute the set/list
of missing IDs (e.g. missing = [r for r in run_ids if r not in self._datasets])
and if missing is non-empty raise a clear exception (ValueError or KeyError)
that includes the missing IDs, otherwise proceed with the existing filtering
logic and return behavior; update the block that references run_ids and
self._datasets accordingly so callers are alerted to mistyped/unknown run IDs
instead of getting an empty or partial export.

In `@bfs2/analytics/query.py`:
- Around line 736-741: The code currently filters requested columns silently by
building keep = [c for c in columns if c in df.columns] and dropping missing
ones; instead, detect missing = [c for c in columns if c not in df.columns]
before slicing and raise a clear error (or processLogger.warning + raise)
listing the missing column names so callers know their input is invalid; then
proceed to build keep (including "_run_id" when present) and set df = df[keep].
Update the selection block that uses variables columns, keep, df and the
"_run_id" handling to perform this validation and raise/abort when requested
columns are absent.

In `@bfs2/api.py`:
- Around line 184-192: The code treats result.features_path as a directory and
skips auto-registration when it points to a parquet file; update the logic
around result.features_path (the features_path handling block) to detect file vs
directory: if features_path is a file and has a parquet extension (e.g.,
.parquet), consider it present for auto-registration; if it's a directory, keep
the existing any(features_path.glob("*.parquet")) check; maintain Path(...)
wrapping and only return None when the path doesn't exist and contains no
parquet files. Ensure you handle both absolute and relative paths and use
features_path.is_file()/is_dir() and features_path.suffix checks rather than
assuming a directory.

In `@bfs2/cli.py`:
- Around line 3258-3288: In export_training_set validate selector exclusivity
and option values before calling FeatureQuery: ensure exactly one of tag or
run_ids is provided (if run_ids was parsed into rid_list require non-empty); if
the condition fails raise/exit with a clear actionable message telling the user
to pass either --tag or --run-ids (example: "Provide exactly one of --tag or
--run-ids; currently none/both supplied"). Also validate union_mode against
allowed values (e.g. "by_name", "by_position") and format against allowed values
(e.g. "parquet", "csv") and if invalid raise/exit with a message that lists the
valid options and how to fix it (include the provided value and the output
path/catalog_dir context for clarity). Ensure these checks occur in
export_training_set before constructing/query.export_training_set so errors are
deterministic at the CLI boundary.

In `@bfs2/service/app.py`:
- Around line 563-565: The ImportError handler that currently raises
HTTPException(status_code=501, detail="DuckDB not installed") should be replaced
with a more actionable message: update the except ImportError block (the DuckDB
import failure handling) to raise an HTTPException whose detail explains that
DuckDB/Python bindings are missing and how to install them (e.g., "DuckDB Python
package not installed; install with `pip install duckdb` or `pip install
'duckdb==<version>'` and restart"), so callers get precise remediation steps;
keep the same 501 status code and maintain the separate except Exception as e
handler for other errors.

In `@bfs2/ui/streamlit_app/_analytics_pool.py`:
- Around line 24-37: open_global_catalog currently returns generic failure
messages; update the error strings returned from the ImportError and the
Exception in FeatureCatalog.from_global() to be actionable: for the ImportError
include which package/import failed and a pip install suggestion and verify
PYTHONPATH, for the non-DuckDB branch keep the existing pip hint, and for the
FeatureCatalog.from_global() exception include the catalog path or env/config
keys to check (e.g., CATALOG_PATH or BFS2_CATALOG_*), steps to verify
permissions, and a retry suggestion; reference the symbols open_global_catalog,
FeatureCatalog, HAS_DUCKDB and ensure the returned error text combines the
original exception message with these remediation hints.

In `@bfs2/ui/streamlit_app/pages/classification.py`:
- Around line 64-73: The tag-filter selectbox can break if Streamlit session
state holds a stale value; before creating the selectbox for "Filter runs by
tag" ensure st.session_state['cls_pool_tag_filter'] is present and its value is
in the current options list (["(no filter)", *existing_tags]) — if not, reset it
to a safe default (e.g. "(no filter)"). Apply this guard immediately prior to
building the selectbox in classification.py so the widget key
"cls_pool_tag_filter" is validated against existing_tags and subsequent logic
that sets run_ids from catalog.list_runs(tag=tag_filter) remains safe.
- Around line 103-116: The current logic uses save_tag and selected to call
catalog.tag_run on every rerun; change it so tagging only happens on an explicit
submit action: add a dedicated action control (e.g., a "Save tag" button or wrap
the input in a st.form) and move the catalog.tag_run loop into the button/form
submit handler, checking that save_tag is non-empty and selected is truthy
before calling catalog.tag_run; after success, clear the input state
(set_state("cls_pool_save_tag", "") or equivalent) and/or provide feedback via
st.success to avoid repeated writes on subsequent reruns.

In `@docs/BFS2_Parameter_Guide.md`:
- Line 1922: The new Analytics section uses fourth-level headings (e.g., "####
`analytics_catalog_dir` (str)") which breaks the hierarchy under the "## 11A"
section; change those parameter headings to third-level (###) so entries like
`analytics_catalog_dir` are "### `analytics_catalog_dir` (str)" and similarly
adjust any other parameter headings in the Analytics block to restore proper
markdown hierarchy under "## 11A".

In `@docs/cli.md`:
- Around line 680-682: Add an explicit precedence sentence describing which
source wins when multiple catalog locations are provided: state that the
command-line flag (--catalog-dir) overrides the CSV parameter
(analytics_catalog_dir), which in turn overrides the environment variable
(BFS2_CATALOG_DIR), and all of those override the default (~/.bfs2/catalog);
update the paragraph that currently lists the three mechanisms to include this
precedence order and an example showing that --catalog-dir takes top priority.

In `@docs/workflows/analytics.md`:
- Around line 113-121: The fenced code block containing the HTTP endpoint list
(e.g., lines with "GET /api/v1/catalog/runs", "POST
/api/v1/catalog/runs/{run_id}/tags", etc.) is missing a fence language; update
the opening triple-backtick to include a language token (for example ```http or
```text) so the block passes markdown lint and renders consistently across
tooling. Locate the block surrounding those endpoints and change the first ```
to ```http (or your chosen language) and keep the rest unchanged.

In `@tests/test_analytics_extensions.py`:
- Around line 46-443: The test module lacks a module-level pytest marker; add a
module-level variable named pytestmark = pytest.mark.unit at the top of the file
(ensure pytest is imported) so all tests in this module are marked as unit tests
per guidelines; place the assignment at module scope (not inside a class or
function) so pytest recognizes it.
- Around line 99-443: Rename the test functions that don't follow the
test_<function>_<scenario>_<outcome> pattern (e.g.,
test_default_when_nothing_set, test_env_var_wins_over_default,
test_csv_config_wins_over_env, test_explicit_wins_over_everything,
test_from_global_creates_dir_lazily, and other Test* methods) to conform to that
convention and add a one-line docstring at the top of each test explaining what
it verifies (for example: "Verifies resolve_catalog_dir returns
DEFAULT_CATALOG_HOME when no env/config/explicit is set"). Update names
consistently for tag, register_run, union mode, export, auto-register and
pooling tests (referencing functions FeatureCatalog.from_global,
resolve_catalog_dir, _normalize_tags, FeatureCatalog.register_run,
FeatureQuery.export_training_set, _auto_register_features,
safe_multiselect_default, load_pooled_features, open_global_catalog) and keep
behavior unchanged. Ensure tests still run by keeping parameters and fixtures
intact after renaming.

---

Outside diff comments:
In `@bfs2/service/app.py`:
- Around line 360-368: The base progress is computed incorrectly by comparing
numeric weights; change it to sum weights of stages that come before the current
stage in a defined pipeline order. Introduce an ordered list like ordered_stages
= ["preprocessing","segmentation","tracking","features"], compute base =
sum(stage_weights[s] for s in ordered_stages if s comes before the current
stage) (handle unknown stage by treating it as last or defaulting base=0), then
keep weight = stage_weights.get(stage, 0.1) and job.progress = base +
(current/total)*weight so progress advances monotonically across stages (use the
symbols stage_weights, ordered_stages, stage, base, weight, current, total,
job.progress).

---

Nitpick comments:
In `@bfs2/config/parameter_schema.py`:
- Around line 712-719: BFS2Configuration.validate() must explicitly validate
AnalyticsParameters.analytics_default_union_mode against the allowed set
{"all","by_name","intersect"} and raise a clear, actionable ValueError if
invalid; update BFS2Configuration.validate() to read the value (e.g.,
config.analytics.analytics_default_union_mode), check membership against the
valid options, and if not present raise an error message that names the invalid
value, lists the valid options and how to fix it (for example: "Invalid
analytics_default_union_mode: '<value>' — allowed values are: all, by_name,
intersect. Set analytics_default_union_mode to one of these in your config or
CSV"), including any config path or field name for context.
````

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `5e071f6b-a9c6-4506-a1e2-39b8094b5b7b`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 4335b3b7653d32d69e84bb73946df5163cdfc470 and 308fb318cdee46a719f2c3e66c3bd5a9dedd6338.

</details>

<details>
<summary>⛔ Files ignored due to path filters (1)</summary>

* `bfs2/config/processing_parameters.csv` is excluded by `!**/*.csv`

</details>

<details>
<summary>📒 Files selected for processing (16)</summary>

* `bfs2/analytics/__init__.py`
* `bfs2/analytics/catalog.py`
* `bfs2/analytics/query.py`
* `bfs2/api.py`
* `bfs2/cli.py`
* `bfs2/config/_default_params.py`
* `bfs2/config/parameter_manager.py`
* `bfs2/config/parameter_schema.py`
* `bfs2/service/app.py`
* `bfs2/ui/streamlit_app/_analytics_pool.py`
* `bfs2/ui/streamlit_app/pages/classification.py`
* `docs/BFS2_Parameter_Guide.md`
* `docs/cli.md`
* `docs/workflows/analytics.md`
* `mkdocs.yml`
* `tests/test_analytics_extensions.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-13T22:28:48Z)

**Actionable comments posted: 2**

<details>
<summary>🧹 Nitpick comments (2)</summary><blockquote>

<details>
<summary>tests/test_service_analytics.py (1)</summary><blockquote>

`63-197`: _⚡ Quick win_

**Align new test names and docstrings with repo pytest conventions.**

Most methods in this class don’t follow `test_<function>_<scenario>_<outcome>()`, and most are missing a short docstring describing verification. Please normalize these for consistency and discoverability.

As per coding guidelines `tests/**/*.py`: “Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies”.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/test_service_analytics.py` around lines 63 - 197, The test functions in
tests/test_service_analytics.py (e.g., test_list_runs_empty,
test_register_then_get_and_list, test_get_unknown_run_returns_404,
test_register_missing_path_returns_404, test_tag_and_untag_run,
test_tag_unknown_run_returns_404, test_tag_invalid_string_returns_400,
test_list_tags, test_export_training_set_writes_inside_catalog,
test_export_path_traversal_rejected, test_register_invalid_run_id_returns_400,
test_untag_unknown_run_returns_404, test_untag_invalid_tag_returns_400,
test_export_unknown_tag_returns_400) do not follow the required pytest name
convention and lack docstrings; rename each to the pattern
test_<function>_<scenario>_<outcome>() (for example rename test_list_runs_empty
-> test_list_runs_when_no_runs_returns_200) and add a one-line docstring to each
describing what the test verifies, keeping the existing assertions and
references to helpers like _register and fixtures (client, two_run_paths,
tmp_path) unchanged; ensure any test markers or external references to these
names are updated accordingly.
```

</details>

</blockquote></details>
<details>
<summary>tests/test_cli_analytics.py (1)</summary><blockquote>

`55-149`: _⚡ Quick win_

**Standardize CLI test method names/docstrings to match repository rules.**

The added tests are valuable, but most names and docstrings don’t match the required `test_<function>_<scenario>_<outcome>()` + docstring pattern. Please normalize them in this module.

As per coding guidelines `tests/**/*.py`: “Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies”.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/test_cli_analytics.py` around lines 55 - 149, Several test functions in
this file (e.g., test_bfs2cli_exposes_analytics,
test_list_empty_catalog_prints_no_runs, test_register_and_list_table,
test_list_json_output, test_tag_untag_and_filter, test_unregister_existing_run,
test_unregister_missing_run_exits, test_export_training_set_by_tag,
test_export_training_set_invalid_union_mode_exits,
test_export_training_set_invalid_format_exits,
test_export_training_set_requires_exactly_one_selector,
test_no_duckdb_exits_cleanly) do not follow the required test naming/docstring
convention; rename each to the pattern test_<function>_<scenario>_<outcome>()
and add a one-line docstring describing what the test verifies (for example
reference BFS2CLI and AnalyticsCommands where relevant), ensuring names reflect
the tested behavior (e.g.,
test_bfs2cli_initializes_analytics_attribute_successfully,
test_analytics_list_when_empty_prints_no_runs,
test_analytics_register_creates_entry_and_list_shows_it,
test_analytics_list_outputs_json_contains_run_id,
test_analytics_tag_untag_and_filter_behaves_correctly,
test_analytics_unregister_existing_succeeds,
test_analytics_unregister_missing_exits,
test_analytics_export_training_set_by_tag_writes_file,
test_analytics_export_training_set_invalid_union_mode_exits,
test_analytics_export_training_set_invalid_format_exits,
test_analytics_export_requires_single_selector_exits,
test_analytics_list_exits_when_no_duckdb); update docstrings to a single concise
sentence per test and run the test suite to confirm naming changes are accepted.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@bfs2/analytics/catalog.py`:
- Around line 296-307: The registration currently allows a features_path that
contains zero *.parquet files, creating broken catalog entries; update the
method that handles features_path (use the features_path variable and nearby
logic around self._datasets.get(run_id), existing, and force) to first normalize
input (if features_path is a file, use its parent directory), then collect
parquet_files = list(features_path.glob("*.parquet")) and if parquet_files is
empty raise a ValueError (e.g., "no parquet files found in {features_path}")
before computing total_bytes or registering the dataset; apply the same
normalization and empty-parquet check to the other analogous registration blocks
referenced near the parquet handling code (the blocks that compute total_bytes
and list parquet_files).
- Around line 373-376: The KeyError raised when a run_id is missing (checks
against self._datasets for run_id) is unhelpful; change the error message to
include the list of valid run IDs (e.g., sorted(self._datasets.keys())) and a
suggested corrective action (for example, "call list_runs()" or the appropriate
list-runs API) so callers know available options and next steps; update both
occurrences around the run_id checks (the blocks referencing self._datasets and
the subsequent tag-API check) to raise a KeyError with that actionable message.

---

Nitpick comments:
In `@tests/test_cli_analytics.py`:
- Around line 55-149: Several test functions in this file (e.g.,
test_bfs2cli_exposes_analytics, test_list_empty_catalog_prints_no_runs,
test_register_and_list_table, test_list_json_output, test_tag_untag_and_filter,
test_unregister_existing_run, test_unregister_missing_run_exits,
test_export_training_set_by_tag,
test_export_training_set_invalid_union_mode_exits,
test_export_training_set_invalid_format_exits,
test_export_training_set_requires_exactly_one_selector,
test_no_duckdb_exits_cleanly) do not follow the required test naming/docstring
convention; rename each to the pattern test_<function>_<scenario>_<outcome>()
and add a one-line docstring describing what the test verifies (for example
reference BFS2CLI and AnalyticsCommands where relevant), ensuring names reflect
the tested behavior (e.g.,
test_bfs2cli_initializes_analytics_attribute_successfully,
test_analytics_list_when_empty_prints_no_runs,
test_analytics_register_creates_entry_and_list_shows_it,
test_analytics_list_outputs_json_contains_run_id,
test_analytics_tag_untag_and_filter_behaves_correctly,
test_analytics_unregister_existing_succeeds,
test_analytics_unregister_missing_exits,
test_analytics_export_training_set_by_tag_writes_file,
test_analytics_export_training_set_invalid_union_mode_exits,
test_analytics_export_training_set_invalid_format_exits,
test_analytics_export_requires_single_selector_exits,
test_analytics_list_exits_when_no_duckdb); update docstrings to a single concise
sentence per test and run the test suite to confirm naming changes are accepted.

In `@tests/test_service_analytics.py`:
- Around line 63-197: The test functions in tests/test_service_analytics.py
(e.g., test_list_runs_empty, test_register_then_get_and_list,
test_get_unknown_run_returns_404, test_register_missing_path_returns_404,
test_tag_and_untag_run, test_tag_unknown_run_returns_404,
test_tag_invalid_string_returns_400, test_list_tags,
test_export_training_set_writes_inside_catalog,
test_export_path_traversal_rejected, test_register_invalid_run_id_returns_400,
test_untag_unknown_run_returns_404, test_untag_invalid_tag_returns_400,
test_export_unknown_tag_returns_400) do not follow the required pytest name
convention and lack docstrings; rename each to the pattern
test_<function>_<scenario>_<outcome>() (for example rename test_list_runs_empty
-> test_list_runs_when_no_runs_returns_200) and add a one-line docstring to each
describing what the test verifies, keeping the existing assertions and
references to helpers like _register and fixtures (client, two_run_paths,
tmp_path) unchanged; ensure any test markers or external references to these
names are updated accordingly.
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `014d2cd1-c47d-4d3c-895b-f805585e62d3`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 308fb318cdee46a719f2c3e66c3bd5a9dedd6338 and fd0439a3f6b79593812f68adc3ab815150a84625.

</details>

<details>
<summary>📒 Files selected for processing (14)</summary>

* `bfs2/analytics/catalog.py`
* `bfs2/analytics/query.py`
* `bfs2/api.py`
* `bfs2/cli.py`
* `bfs2/config/parameter_schema.py`
* `bfs2/service/app.py`
* `bfs2/ui/streamlit_app/_analytics_pool.py`
* `bfs2/ui/streamlit_app/pages/classification.py`
* `docs/BFS2_Parameter_Guide.md`
* `docs/cli.md`
* `docs/workflows/analytics.md`
* `tests/test_analytics_extensions.py`
* `tests/test_cli_analytics.py`
* `tests/test_service_analytics.py`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (1)</summary>

* docs/workflows/analytics.md

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (10)</summary>

* bfs2/config/parameter_schema.py
* bfs2/cli.py
* docs/BFS2_Parameter_Guide.md
* bfs2/api.py
* bfs2/ui/streamlit_app/_analytics_pool.py
* docs/cli.md
* bfs2/analytics/query.py
* tests/test_analytics_extensions.py
* bfs2/ui/streamlit_app/pages/classification.py
* bfs2/service/app.py

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @derekthirstrup (2026-05-13T23:36:13Z)

_(no review body)_

### COMMENTED — @derekthirstrup (2026-05-13T23:36:16Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-13T23:36:37Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-13T23:36:40Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-14T18:40:18Z)

**Actionable comments posted: 2**

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@bfs2/analytics/catalog.py`:
- Line 484: Update the ValueError raised when intersect-mode finds no common
columns to include actionable context: mention the selected run_ids variable and
suggest next steps (e.g., retry with union_mode='by_name' or select runs with
overlapping columns), and format the message to include the run_ids list and
recommended options; modify the raise in the intersect handling (the line
raising ValueError("No common columns across selected runs")) so it produces a
descriptive error string that includes run_ids and the two concrete recovery
suggestions.
- Around line 195-216: The except block that handles corrupt catalog parsing
currently only catches json.JSONDecodeError and KeyError and may leave
self._datasets partially populated if DatasetInfo.from_dict throws
ValueError/TypeError; change the load flow to (1) parse and construct all
DatasetInfo objects into a temporary local dict/structure (use
DatasetInfo.from_dict when building this temp), (2) catch json.JSONDecodeError,
KeyError, ValueError, and TypeError around the parse/construct step, performing
the same backup/rename of self.catalog_path on any of those exceptions, and (3)
only assign the fully-built temp dict to self._datasets after successful
construction so partial state is never retained by the class; keep the existing
backup logging/rename behavior for failures.
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `e2eaec43-b25c-4c83-bdf5-5146f3de2d2d`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 0ddaa4ba3c70e48ed0766ebba266ef8c9513ef70 and 77be6e9a577b6442b9179b2b5cbc84924b63bc83.

</details>

<details>
<summary>⛔ Files ignored due to path filters (1)</summary>

* `bfs2/config/processing_parameters.csv` is excluded by `!**/*.csv`

</details>

<details>
<summary>📒 Files selected for processing (18)</summary>

* `bfs2/analytics/__init__.py`
* `bfs2/analytics/catalog.py`
* `bfs2/analytics/query.py`
* `bfs2/api.py`
* `bfs2/cli.py`
* `bfs2/config/_default_params.py`
* `bfs2/config/parameter_manager.py`
* `bfs2/config/parameter_schema.py`
* `bfs2/service/app.py`
* `bfs2/ui/streamlit_app/_analytics_pool.py`
* `bfs2/ui/streamlit_app/pages/classification.py`
* `docs/BFS2_Parameter_Guide.md`
* `docs/cli.md`
* `docs/workflows/analytics.md`
* `mkdocs.yml`
* `tests/test_analytics_extensions.py`
* `tests/test_cli_analytics.py`
* `tests/test_service_analytics.py`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (2)</summary>

* mkdocs.yml
* bfs2/analytics/__init__.py

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (14)</summary>

* bfs2/config/parameter_manager.py
* docs/cli.md
* docs/BFS2_Parameter_Guide.md
* bfs2/config/_default_params.py
* bfs2/ui/streamlit_app/_analytics_pool.py
* tests/test_cli_analytics.py
* bfs2/config/parameter_schema.py
* bfs2/ui/streamlit_app/pages/classification.py
* tests/test_service_analytics.py
* bfs2/analytics/query.py
* bfs2/cli.py
* bfs2/service/app.py
* tests/test_analytics_extensions.py
* bfs2/api.py

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Inline review comments

**`bfs2/analytics/catalog.py` L196** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Do not silently ignore corrupted catalog files.**
> 
> At Line 195–Line 196, JSON/schema load failures are swallowed. A later save can overwrite a broken catalog with partial/empty state, causing silent data loss.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -            except (json.JSONDecodeError, KeyError):
> -                pass
> +            except (json.JSONDecodeError, KeyError) as e:
> +                raise ValueError(
> +                    f"Failed to load catalog at {self.catalog_path}: invalid catalog JSON/schema. "
> +                    "Fix or restore the catalog file, then retry."
> +                ) from e
> ```
> </details>
> 
> <!-- suggestion_start -->
> 
> <details>
> <summary>📝 Committable suggestion</summary>
> 
> > ‼️ **IMPORTANT**
> > Carefully review the code before committing. Ensure that it accurately replaces the highlighted code, contains no missing lines, and has no issues with indentation. Thoroughly test & benchmark the code to ensure it meets the requirements.
> 
> ```suggestion
>             except (json.JSONDecodeError, KeyError) as e:
>                 raise ValueError(
>                     f"Failed to load catalog at {self.catalog_path}: invalid catalog JSON/schema. "
>                     "Fix or restore the catalog file, then retry."
>                 ) from e
> ```
> 
> </details>
> 
> <!-- suggestion_end -->
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/analytics/catalog.py` around lines 195 - 196, The code is silently
> swallowing JSON/schema errors in the except (json.JSONDecodeError, KeyError)
> block which can lead to overwriting a corrupted catalog; change that block to
> catch the exception as e, log a clear error (including the catalog file path and
> exception), move/rename the corrupted file to a safe backup name (e.g., append
> .corrupt.<timestamp>), and either raise a specific CatalogCorrupted exception or
> reinitialize the in-memory catalog while setting a flag to prevent immediate
> overwrite on save; update the load routine (the function containing the except)
> so callers can handle the error rather than letting subsequent saves silently
> destroy data.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/analytics/catalog.py` L245** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _🏗️ Heavy lift_
> 
> **Atomic rename is not enough for multi-writer safety.**
> 
> Line 198–Line 215 performs read-modify-write without an inter-process lock. Concurrent writers can still lose updates (last write wins), which is likely for a shared global catalog.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/analytics/catalog.py` around lines 198 - 215, The _save_catalog function
> performs a read-modify-write of self.catalog_path without inter-process locking,
> so wrap the entire sequence (read/current-state merge, creation of the temp
> file, json.dump, and os.replace) in a cross-process lock to prevent concurrent
> writers from clobbering each other; create or use a lock file (e.g.,
> self.catalog_path.with_suffix(".lock")) and acquire an exclusive file lock
> (fcntl.flock or a safe library like portalocker) before accessing self._datasets
> and writing the temp file, ensure the lock is released in a finally block and
> that cleanup (unlinking tmp_path) and re-raise behavior remain unchanged so the
> atomic rename still occurs under the held lock.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated reply by CodeRabbit -->

**`bfs2/analytics/catalog.py` L414** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Fail on unknown run IDs instead of silently dropping them.**
> 
> At Line 412, unknown `run_ids` are filtered out silently. This can export incomplete datasets without user awareness when IDs are mistyped.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -        run_ids = [r for r in run_ids if r in self._datasets]
> +        missing = [r for r in run_ids if r not in self._datasets]
> +        if missing:
> +            raise ValueError(
> +                f"Unknown run_ids: {missing}. "
> +                f"Valid run_ids: {list(self._datasets.keys())}"
> +            )
> ```
> </details>
> 
> <!-- suggestion_start -->
> 
> <details>
> <summary>📝 Committable suggestion</summary>
> 
> > ‼️ **IMPORTANT**
> > Carefully review the code before committing. Ensure that it accurately replaces the highlighted code, contains no missing lines, and has no issues with indentation. Thoroughly test & benchmark the code to ensure it meets the requirements.
> 
> ```suggestion
>         missing = [r for r in run_ids if r not in self._datasets]
>         if missing:
>             raise ValueError(
>                 f"Unknown run_ids: {missing}. "
>                 f"Valid run_ids: {list(self._datasets.keys())}"
>             )
>         if not run_ids:
>             return self.connection.execute("SELECT 1 WHERE FALSE")
> ```
> 
> </details>
> 
> <!-- suggestion_end -->
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/analytics/catalog.py` around lines 412 - 414, The code currently
> silently drops unknown run_ids by filtering against self._datasets; change this
> to fail fast: compute the set/list of missing IDs (e.g. missing = [r for r in
> run_ids if r not in self._datasets]) and if missing is non-empty raise a clear
> exception (ValueError or KeyError) that includes the missing IDs, otherwise
> proceed with the existing filtering logic and return behavior; update the block
> that references run_ids and self._datasets accordingly so callers are alerted to
> mistyped/unknown run IDs instead of getting an empty or partial export.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/analytics/catalog.py` L430** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Escape/validate intersect-mode column identifiers before SQL assembly.**
> 
> At Line 428–Line 430, manifest-derived column names are interpolated into quoted identifiers without escaping embedded quotes. A crafted column name can break query generation or inject SQL tokens.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -                col_list = ", ".join(f'"{c}"' for c in common)
> +                col_list = ", ".join('"' + c.replace('"', '""') + '"' for c in common)
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/analytics/catalog.py` around lines 428 - 430, The code builds SQL
> identifiers from manifest column names in col_list and queries and currently
> interpolates them unsafely; fix by validating or escaping identifiers before
> assembly: for each name in common (used to build col_list) either enforce a
> strict identifier regex (e.g. ^[A-Za-z_][A-Za-z0-9_]*$) and raise on mismatch,
> or reliably escape quotes by replacing any double-quote with two double-quotes
> and then wrap the result in double-quotes; update the generator that builds
> col_list and queries (and keep run_ids usage) so only validated/escaped
> identifiers are inserted before calling self.connection.execute(" UNION ALL
> ".join(queries)).
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/analytics/query.py` L744** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Don’t silently ignore requested columns that don’t exist.**
> 
> At Line 736–Line 741, unknown columns are dropped silently. This can generate incorrect training files without signaling input mistakes.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
>          if columns:
> -            keep = [c for c in columns if c in df.columns]
> +            missing = [c for c in columns if c not in df.columns]
> +            if missing:
> +                raise ValueError(
> +                    f"Requested columns not found: {missing}. "
> +                    f"Available columns: {list(df.columns)}"
> +                )
> +            keep = list(columns)
>              if "_run_id" in df.columns and "_run_id" not in keep:
>                  keep.append("_run_id")
>              df = df[keep]
> ```
> </details>
> 
> <!-- suggestion_start -->
> 
> <details>
> <summary>📝 Committable suggestion</summary>
> 
> > ‼️ **IMPORTANT**
> > Carefully review the code before committing. Ensure that it accurately replaces the highlighted code, contains no missing lines, and has no issues with indentation. Thoroughly test & benchmark the code to ensure it meets the requirements.
> 
> ```suggestion
>         if columns:
>             missing = [c for c in columns if c not in df.columns]
>             if missing:
>                 raise ValueError(
>                     f"Requested columns not found: {missing}. "
>                     f"Available columns: {list(df.columns)}"
>                 )
>             keep = list(columns)
>             if "_run_id" in df.columns and "_run_id" not in keep:
>                 keep.append("_run_id")
>             df = df[keep]
> ```
> 
> </details>
> 
> <!-- suggestion_end -->
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/analytics/query.py` around lines 736 - 741, The code currently filters
> requested columns silently by building keep = [c for c in columns if c in
> df.columns] and dropping missing ones; instead, detect missing = [c for c in
> columns if c not in df.columns] before slicing and raise a clear error (or
> processLogger.warning + raise) listing the missing column names so callers know
> their input is invalid; then proceed to build keep (including "_run_id" when
> present) and set df = df[keep]. Update the selection block that uses variables
> columns, keep, df and the "_run_id" handling to perform this validation and
> raise/abort when requested columns are absent.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/api.py` L192** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Handle file-path outputs when detecting parquet artifacts.**
> 
> When `result.features_path` is a parquet file, this check incorrectly treats it like a directory and skips auto-registration.
> 
>  
> 
> <details>
> <summary>Proposed fix</summary>
> 
> ```diff
>          features_path = getattr(result, "features_path", None)
> @@
> -        if not features_path.exists() or not any(features_path.glob("*.parquet")):
> +        register_path = features_path
> +        if features_path.is_file():
> +            has_parquet = features_path.suffix.lower() == ".parquet"
> +            register_path = features_path.parent
> +        else:
> +            has_parquet = any(features_path.glob("*.parquet"))
> +
> +        if not features_path.exists() or not has_parquet:
>              log.debug("Skipping auto-register: no parquet output at %s", features_path)
>              return None
> @@
> -            features_path=features_path,
> +            features_path=register_path,
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/api.py` around lines 184 - 192, The code treats result.features_path as
> a directory and skips auto-registration when it points to a parquet file; update
> the logic around result.features_path (the features_path handling block) to
> detect file vs directory: if features_path is a file and has a parquet extension
> (e.g., .parquet), consider it present for auto-registration; if it's a
> directory, keep the existing any(features_path.glob("*.parquet")) check;
> maintain Path(...) wrapping and only return None when the path doesn't exist and
> contains no parquet files. Ensure you handle both absolute and relative paths
> and use features_path.is_file()/is_dir() and features_path.suffix checks rather
> than assuming a directory.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/cli.py` L3301** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Validate selector exclusivity and option values before export.**
> 
> `export_training_set` currently allows invalid combinations (`--tag` + `--run-ids`, or neither) and forwards unchecked `--union-mode`/`--format`. Add explicit validation so failures are deterministic and actionable at the CLI boundary.  
>  
> 
> <details>
> <summary>💡 Proposed fix</summary>
> 
> ```diff
>      query = FeatureQuery(catalog)
>      rid_list = [r.strip() for r in run_ids.split(",") if r.strip()] if run_ids else None
>      col_list = [c.strip() for c in columns.split(",") if c.strip()] if columns else None
> +    tag_value = tag.strip()
> +
> +    if bool(tag_value) == bool(rid_list):
> +        print(
> +            "Error: specify exactly one selector: --tag <name> OR --run-ids <id1,id2>. "
> +            "Example: bfs analytics export-training-set --tag cohort:hela --output train.parquet"
> +        )
> +        sys.exit(1)
> +
> +    valid_union_modes = {"by_name", "intersect", "all"}
> +    if union_mode not in valid_union_modes:
> +        print(
> +            f"Error: invalid --union-mode {union_mode!r}. "
> +            "Valid options: by_name, intersect, all."
> +        )
> +        sys.exit(1)
> +
> +    valid_formats = {"parquet", "csv"}
> +    if format not in valid_formats:
> +        print(
> +            f"Error: invalid --format {format!r}. "
> +            "Valid options: parquet, csv."
> +        )
> +        sys.exit(1)
>  
>      result = query.export_training_set(
>          output_path=output,
>          run_ids=rid_list,
> -        tag=tag or None,
> +        tag=tag_value or None,
>          columns=col_list,
>          union_mode=union_mode,  # type: ignore[arg-type]
>          format=format,  # type: ignore[arg-type]
>          drop_na=drop_na,
>      )
> ```
> </details>
> 
> As per coding guidelines: `Functions must have specific, actionable error messages including what's wrong AND how to fix it. Include context like paths, ranges, and valid options`.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/cli.py` around lines 3258 - 3288, In export_training_set validate
> selector exclusivity and option values before calling FeatureQuery: ensure
> exactly one of tag or run_ids is provided (if run_ids was parsed into rid_list
> require non-empty); if the condition fails raise/exit with a clear actionable
> message telling the user to pass either --tag or --run-ids (example: "Provide
> exactly one of --tag or --run-ids; currently none/both supplied"). Also validate
> union_mode against allowed values (e.g. "by_name", "by_position") and format
> against allowed values (e.g. "parquet", "csv") and if invalid raise/exit with a
> message that lists the valid options and how to fix it (include the provided
> value and the output path/catalog_dir context for clarity). Ensure these checks
> occur in export_training_set before constructing/query.export_training_set so
> errors are deterministic at the CLI boundary.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/service/app.py` L567** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Return actionable install guidance for DuckDB import failures.**
> 
> This error message regressed from actionable guidance used elsewhere in this file.
> 
>  
> 
> As per coding guidelines, "Functions must have specific, actionable error messages including what's wrong AND how to fix it."
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/service/app.py` around lines 563 - 565, The ImportError handler that
> currently raises HTTPException(status_code=501, detail="DuckDB not installed")
> should be replaced with a more actionable message: update the except ImportError
> block (the DuckDB import failure handling) to raise an HTTPException whose
> detail explains that DuckDB/Python bindings are missing and how to install them
> (e.g., "DuckDB Python package not installed; install with `pip install duckdb`
> or `pip install 'duckdb==<version>'` and restart"), so callers get precise
> remediation steps; keep the same 501 status code and maintain the separate
> except Exception as e handler for other errors.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/ui/streamlit_app/_analytics_pool.py` L37** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Make catalog-open failures actionable for users.**
> 
> At Line 29 and Line 37, returned errors explain what failed but not how to recover (except the DuckDB branch at Line 32). Please include remediation hints (e.g., install dependency, verify catalog path/env/config, and retry).
> 
>  
> 
> <details>
> <summary>Suggested improvement</summary>
> 
> ```diff
> -    except ImportError as e:
> -        return None, f"analytics module unavailable: {e}"
> +    except ImportError as e:
> +        return (
> +            None,
> +            "Analytics catalog module is unavailable. "
> +            "Install analytics dependencies (e.g., `pip install duckdb`) and verify BFS2 installation. "
> +            f"Import error: {e}",
> +        )
> @@
> -    except Exception as e:
> -        return None, f"failed to open catalog: {e}"
> +    except Exception as e:
> +        return (
> +            None,
> +            "Failed to open global catalog. Verify catalog directory resolution "
> +            "(explicit path, config.analytics.analytics_catalog_dir, BFS2_CATALOG_DIR, or ~/.bfs2/catalog), "
> +            f"then retry. Error: {e}",
> +        )
> ```
> </details>
> 
> As per coding guidelines, `bfs2/**/*.py`: Functions must have specific, actionable error messages including what's wrong AND how to fix it. Include context like paths, ranges, and valid options.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/_analytics_pool.py` around lines 24 - 37,
> open_global_catalog currently returns generic failure messages; update the error
> strings returned from the ImportError and the Exception in
> FeatureCatalog.from_global() to be actionable: for the ImportError include which
> package/import failed and a pip install suggestion and verify PYTHONPATH, for
> the non-DuckDB branch keep the existing pip hint, and for the
> FeatureCatalog.from_global() exception include the catalog path or env/config
> keys to check (e.g., CATALOG_PATH or BFS2_CATALOG_*), steps to verify
> permissions, and a retry suggestion; reference the symbols open_global_catalog,
> FeatureCatalog, HAS_DUCKDB and ensure the returned error text combines the
> original exception message with these remediation hints.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/ui/streamlit_app/pages/classification.py` L80** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Add state-option guard before building the tag filter selectbox.**
> 
> This options list is dynamic; without validating stored state against current options first, stale values can break widget state when catalog tags change.
> 
>  
> 
> As per coding guidelines, "Always validate Streamlit session state against current options before creating selectbox/multiselect widgets - guard pattern: `if key not in st.session_state or st.session_state[key] not in options:`".
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/classification.py` around lines 64 - 73, The
> tag-filter selectbox can break if Streamlit session state holds a stale value;
> before creating the selectbox for "Filter runs by tag" ensure
> st.session_state['cls_pool_tag_filter'] is present and its value is in the
> current options list (["(no filter)", *existing_tags]) — if not, reset it to a
> safe default (e.g. "(no filter)"). Apply this guard immediately prior to
> building the selectbox in classification.py so the widget key
> "cls_pool_tag_filter" is validated against existing_tags and subsequent logic
> that sets run_ids from catalog.list_runs(tag=tag_filter) remains safe.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`bfs2/ui/streamlit_app/pages/classification.py` L116** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Prevent implicit tag writes on every rerun.**
> 
> `save_tag` + `selected` currently triggers writes without a submit action, so typing in the input can repeatedly mutate catalog tags (including partial/incomplete tags).
> 
>  
> 
> <details>
> <summary>Proposed fix</summary>
> 
> ```diff
>          with col_b:
>              save_tag = st.text_input("Save selection as tag", key="cls_pool_save_tag")
> +            apply_tag = st.button("Apply tag", key="cls_pool_apply_tag")
> @@
> -        if save_tag and selected:
> +        if apply_tag:
> +            if not save_tag.strip():
> +                st.warning("Enter a tag name before applying.")
> +            elif not selected:
> +                st.warning("Select at least one run before applying a tag.")
> +            else:
>              try:
>                  for rid in selected:
> -                    catalog.tag_run(rid, save_tag)
> -                st.success(f"Tagged {len(selected)} run(s) with '{save_tag}'.")
> +                    catalog.tag_run(rid, save_tag.strip())
> +                st.success(f"Tagged {len(selected)} run(s) with '{save_tag.strip()}'.")
>              except Exception as e:
>                  st.error(f"Could not tag runs: {e}")
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/classification.py` around lines 103 - 116, The
> current logic uses save_tag and selected to call catalog.tag_run on every rerun;
> change it so tagging only happens on an explicit submit action: add a dedicated
> action control (e.g., a "Save tag" button or wrap the input in a st.form) and
> move the catalog.tag_run loop into the button/form submit handler, checking that
> save_tag is non-empty and selected is truthy before calling catalog.tag_run;
> after success, clear the input state (set_state("cls_pool_save_tag", "") or
> equivalent) and/or provide feedback via st.success to avoid repeated writes on
> subsequent reruns.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit fd0439a

**`docs/BFS2_Parameter_Guide.md` L1922** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Fix heading-level increment in the new Analytics section.**
> 
> This jumps from section text to `####`, which breaks markdown heading hierarchy and triggers lint failures. Use `###` for the parameter entries under `## 11A`.
> 
> <details>
> <summary>🧰 Tools</summary>
> 
> <details>
> <summary>🪛 markdownlint-cli2 (0.22.1)</summary>
> 
> [warning] 1922-1922: Heading levels should only increment by one level at a time
> Expected: h3; Actual: h4
> 
> (MD001, heading-increment)
> 
> </details>
> 
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@docs/BFS2_Parameter_Guide.md` at line 1922, The new Analytics section uses

---

_AllenCell PR body truncated at ~65 KiB (personal PR had 140463 chars of metadata + comments). See the Source PR link above for the full conversation._