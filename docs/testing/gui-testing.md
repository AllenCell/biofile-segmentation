# GUI Testing Guide

How the BFS2 test suite actually exercises its user interfaces.

There are two GUIs and they are tested differently:

| Surface | Where | How it is tested |
|---------|-------|------------------|
| Streamlit app (`bfs2/ui/streamlit_app/`) | `tests/test_ui/` (17 test modules) | Direct unit tests of page helpers, plus `streamlit.testing.v1.AppTest` driven from a source string |
| Napari / Qt widgets (`bfs2/visualization/`) | `tests/test_visualization/`, `tests/test_utils/` | Offscreen Qt widget tests and AST assertions, marked `@pytest.mark.gui` |

**There are no Selenium tests in this repository.** `selenium` and
`webdriver-manager` exist only as an optional `[gui]` extra in
`pyproject.toml`; nothing under `tests/` imports either one, and no CI job
installs them. If you add browser tests, you are starting that layer from
scratch — do not expect fixtures or a running server to be there for you.

---

## Testing the Streamlit App

### Most UI tests do not start Streamlit

The majority of `tests/test_ui/` imports the helper under test directly and
patches what it reads. This is the cheapest and most durable approach, because
it does not depend on a page's widget layout:

```python
from __future__ import annotations

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402


@pytest.mark.unit
def test_completion_hook_runs_once(tmp_path):
    """Test a finished job's hook is applied exactly once."""
    job = bj.JobState(key="k", stage="tracking", project_root=tmp_path)
    job._finish("completed", result={})

    seen: list[str] = []
    job.on_complete = lambda j: seen.append(j.status)

    assert stage_jobs.apply_completion(job) is True
    assert stage_jobs.apply_completion(job) is False
    assert seen == ["completed"]
```

Two conventions matter here:

- **`pytest.importorskip("streamlit")` at module scope.** The page modules
  import Streamlit at import time, so without the guard the whole module
  errors out in an environment that lacks it. Imports after the guard carry a
  `# noqa: E402`.
- **Stub Streamlit rather than run it** when a helper only needs to *emit*
  widgets. `tests/test_ui/test_sidebar_jobs.py` passes a small recording
  object in place of the `st` module and then asserts on the calls it
  captured — which is how the sidebar's job notices are tested without a
  browser or a server.

### AppTest, driven from a string

When you need the real Streamlit runtime — rerun semantics, `session_state`,
widget values — use `AppTest.from_string` against a **single page render
function**:

```python
import pytest

pytest.importorskip("streamlit")  # CI installs it, but keep the guard: a bare
from streamlit.testing.v1 import AppTest  # module-scope import fails collection

def test_examples_filters_without_changing_the_project(tmp_path):
    at = AppTest.from_string(
        "from bfs2.ui.streamlit_app.examples import render_examples_page\n"
        "render_examples_page()"
    )
    at.session_state["params"] = {"voxel_xy_um": "0.1625"}
    at.session_state["project_root"] = str(tmp_path)
    at.run()

    at.selectbox(key="examples_audience").select("Run pretrained models").run()
    assert not at.exception
```

Seeding `session_state` before `at.run()` is how the page gets its project and
parameters; the app's own bootstrap does not run in this mode.

### Do not use `AppTest.from_file("BFS.py")`

`BFS.py` is the launcher for a multi-page app. It loads, but the page it lands
on carries only the shell — the sidebar's "Project Root" text input — and none
of the stage widgets, so every `at.text_input("raw_path")` /
`at.button("Save Parameters")` lookup raises `KeyError`. Target the page's
render function instead.

### Patching a page's parameter access

A render function usually calls `get_params()`, which reads the real project
CSV. Patch it and hand the page a dict you control:

```python
HOME_APP = """
from unittest.mock import patch
import streamlit as st
from bfs2.ui.streamlit_app.app import render_home_page
with patch("bfs2.ui.streamlit_app.app.get_params", return_value=st.session_state["params"]):
    render_home_page()
"""

at = AppTest.from_string(HOME_APP)
at.session_state["project_root"] = str(tmp_path)
at.session_state["params"] = {"raw": "sample.nd2", "debug_mode": "False"}
at.run()
```

### Asserting on rendered elements

`AppTest` exposes the elements a run produced as lists, which is usually a
better assertion target than session state:

```python
metrics = {metric.label: metric.value for metric in at.metric}
assert metrics == {"Input file": "sample.nd2", "Stages marked complete": "2/8"}

assert [heading.value for heading in at.subheader] == expected_titles
assert not at.exception
```

`assert not at.button` belongs with the **examples-page** test above, not here:
`render_examples_page()` renders no buttons, while `render_home_page()` renders
four navigation buttons, so the same assertion fails against `HOME_APP`.

`.button(key=...)`, `.selectbox(key=...)` and friends take the widget's `key`,
which is the stable identifier — labels change with copy edits.

### An AppTest test must prove it changed nothing else

The Streamlit pages share one parameters dict and one project root, and the
classic UI bug is a page quietly rewriting a value it only meant to read.
Snapshot and compare:

```python
params = at.session_state["params"].copy()
project = at.session_state["project_root"]
at.button(key="home_pipeline").click().run()
assert at.session_state["params"] == params
assert at.session_state["project_root"] == project
```

### Markers

`tests/test_ui/` uses `@pytest.mark.unit` for the direct helper tests and
`@pytest.mark.integration` for the `AppTest` ones (an `AppTest.run()` starts a
real script run and is far slower than a unit test). The `gui` marker is
declared in `pytest.ini` for Napari/Streamlit GUI components and is in practice
used by the Qt/Napari suites below.

---

## Testing Napari / Qt Widgets

Qt widget tests run headless by setting the offscreen platform *before*
importing anything Qt:

```python
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
```

Two complementary styles are used in `tests/test_visualization/`:

- **Functional widget tests**, marked `@pytest.mark.gui`, which build the real
  widget and assert on its runtime state (`native.selectionMode()`,
  `native.selectionBehavior()`). These need a Qt binding and are the local gate.
- **AST assertions**, marked `@pytest.mark.unit`, which parse the widget module
  and assert a forbidden call is absent. These run everywhere, including CI
  without a Qt binding. Parsing the AST rather than grepping the source text
  matters: the module's own docstring mentions the forbidden call in prose.

```python
@pytest.mark.unit
def test_predictions_table_never_calls_setmodel():
    """No setModel() call survives in the widget module."""
    tree = ast.parse(WIDGET_SOURCE.read_text(encoding="utf-8"))
    ...
```

---

## Best Practices

**DO:**

- Extract UI logic into a plain function and unit-test that function. Anything
  too coupled to Streamlit to test directly should be refactored, not skipped.
- Guard Streamlit and Qt imports (`pytest.importorskip`, `QT_QPA_PLATFORM`).
- Address widgets by `key`, not by label.
- Assert that an action left the rest of the session state untouched.
- Reproduce a suspected widget bug in a test before editing the handler — the
  handler is often not where the defect is.

**DON'T:**

- Load the whole multi-page app and hunt for widgets by label.
- Assert on session-state keys you did not seed and the page does not set.
- Add a browser-automation test without also adding the server fixture,
  driver management and CI wiring it needs — none of that exists today.

---

## Troubleshooting

**`AppTest` raises `KeyError` for a widget you can see in the browser.**
You are probably running the launcher instead of the page. Use
`AppTest.from_string` against the page's `render_*` function, and address the
widget by `key`.

**The page reads the wrong parameters.**
`get_params()` reads the project CSV. Patch it inside the app string (see
above) so the page sees your dict.

**Session state is not updating.**
Every widget interaction needs a rerun. Chain it: `at.button(key="k").click().run()`.

**A Qt test segfaults or hangs on a headless machine.**
`QT_QPA_PLATFORM=offscreen` must be set before the first Qt import. If the
binding is missing entirely, prefer an AST-level assertion so the check still
runs in CI.

---

## Next Steps

- See [Examples](examples.md) for more code templates
- Check [Running Tests](running-tests.md) for execution commands
- Review [Troubleshooting](troubleshooting.md) for common issues
- Read [Writing Tests](writing-tests.md) for contribution guidelines
