# BFS2 State Management Audit (Phase 0)

## Executive Summary

The BFS2 Streamlit app has **~544 widgets** across 10 page files. **~70% exhibit the double-binding anti-pattern** (using both `value=` and `key=` together), which is the root cause of the "every other interaction is lost" desync bug.

## Current Architecture

### Data Flow (Current - Broken)
```
CSV on disk
    → load_params_csv() → dict[str, str] stored in st.session_state["params"]
    → sync_widget_state_from_params() → flat st.session_state[key] for each param
    → widgets read via value=get_param(params, key, default) AND key="param_name"
    → return value captured, compared to CSV, set_param() called if changed
    → set_param() updates st.session_state["params"][key] AND writes CSV
```

**Problem**: Widgets use `value=` (from params dict) AND `key=` (Streamlit-managed). On rerun, Streamlit's internal widget state and the `value=` parameter fight each other.

### CSV Format
- **Path**: `{project_root}/configs/processing_parameters.csv`
- **Columns**: `Parameter, Value, Stage, Description`
- **Row-oriented**: One parameter per row
- **~400+ parameters** defined in `DEFAULT_PARAMS` list in `params.py`
- **All values stored as strings** - type coercion happens at read time via `get_param()`

### State Stores (Current - Too Many)
1. **`st.session_state["params"]`** - dict[str, str] mirror of CSV (string values)
2. **`st.session_state[key]`** - flat keys hydrated by `sync_widget_state_from_params()` (typed values)
3. **Widget internal state** - managed by Streamlit via `key=` parameter
4. **`processing_parameters.csv`** - persistent file on disk
5. **`AppState` dataclass defaults** - in `state.py`, used by `init_state()`

### Initialization Flow
1. `main()` calls `init_state()` → sets AppState defaults into session_state
2. `main()` calls `get_params()` → `init_params()` → loads CSV into `st.session_state["params"]`
3. `main()` calls `sync_widget_state_from_params()` → hydrates flat `st.session_state[key]` from params
4. Pages render widgets with `value=get_param(params, key, default)` AND `key="param_name"`

### Anti-Pattern Details

#### The Double-Bind (segment.py example, lines 478-483)
```python
run_nuclei = st.checkbox(
    "Run nuclei segmentation",
    value=get_param(params, "seg_run_nuclei", True),  # ← reads from dict
    key="seg_run_nuclei"                               # ← Streamlit also manages
)
if run_nuclei != get_param(params, "seg_run_nuclei", True):
    set_param("seg_run_nuclei", str(run_nuclei).lower(), save=True)  # ← writes back
```

This pattern repeats ~380 times across all page files.

#### The Selectbox Index Pattern (segment.py example, lines 408-416)
```python
nuclei_input_source = st.selectbox(
    "Nuclei Input Source",
    options=input_sources,
    index=input_sources.index(current_nuclei_source),  # ← computed index
    key="seg_nuclei_input_source",
)
if nuclei_input_source != get_param(params, "seg_nuclei_input_source", ...):
    set_param("seg_nuclei_input_source", nuclei_input_source, save=True)
```

### Save Buttons
Every page has a "Save Parameters" button that:
1. Calls `collect_*_widgets()` from `widget_collectors.py`
2. Passes result to `batch_update_params(widget_values, save=True)`
3. This reads from `st.session_state[key]` for each known parameter key
4. Writes all values to CSV in one operation

The sidebar also has save functionality via `save_params_csv_simple()`.

### Widget Collectors (`widget_collectors.py`)
- Each stage has a collector: `collect_segment_widgets()`, `collect_preprocess_widgets()`, etc.
- Collectors maintain hardcoded lists of parameter keys (~100-300 per stage)
- `_collect_from_session()` reads from `st.session_state[key]` with fallback to `st.session_state["params"]`
- Special handling for pipe-delimited lists, channel checkboxes, and alias keys

### Key Functions in `params.py`
| Function | Purpose |
|----------|---------|
| `load_params_csv()` | Read CSV → dict[str, str] |
| `save_params_csv()` | Write list[dict] → CSV (with backup) |
| `get_param()` | Type-converting getter from params dict |
| `set_param()` | Update single param in dict + CSV |
| `batch_update_params()` | Update multiple params atomically |
| `init_params()` | Load CSV, store in session_state["params"] |
| `get_params()` | Get params dict (lazy init) |
| `sync_widget_state_from_params()` | Hydrate st.session_state[key] from params |

### Key Functions in `state.py`
| Function | Purpose |
|----------|---------|
| `init_state()` | Set AppState defaults into session_state |
| `get_state()` / `set_state()` | Simple session_state accessors |
| `init_widget_state_from_params()` | Init single widget key from params |
| `sync_widget_state_from_params()` | Bulk hydrate widget keys from CSV |

### CLI Parity
- CLI imports `load_params_csv` from `bfs2.api` which delegates to `bfs2.ui.streamlit_app.params.load_params_csv`
- Same CSV parsing logic for both GUI and CLI
- CLI reads params, constructs typed Request objects, runs pipeline
- **Parity is maintained as long as CSV is the source of truth**

## Files to Modify

| File | Widgets | Priority |
|------|---------|----------|
| `bfs2/ui/streamlit_app/state.py` | State management core | Phase 1 |
| `bfs2/ui/streamlit_app/params.py` | CSV I/O, DEFAULT_PARAMS | Phase 1 |
| `bfs2/ui/streamlit_app/pages/segment.py` | ~216 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/preprocessing.py` | ~102 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/track.py` | ~74 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/visualize.py` | ~74 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/features.py` | ~64 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/postprocessing.py` | ~60 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/load_data.py` | ~54 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/pipeline.py` | ~37 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/pages/classification.py` | ~23 widgets | Phase 2 |
| `bfs2/ui/streamlit_app/app.py` | ~9 widgets + main flow | Phase 2 |
| `bfs2/ui/streamlit_app/widget_collectors.py` | Collector functions | Phase 3-4 |
