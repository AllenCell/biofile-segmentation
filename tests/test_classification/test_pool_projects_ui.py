"""Pool Projects tab: discovery, persistence, and rerun survival.

A free-text box made every typo a runtime error and left no record of which
projects a model was pooled from. The selection now comes from what is
actually poolable and is written to the processing-parameters CSV.
"""

from __future__ import annotations

import inspect

import pytest

from bfs2.classification.multi_project import discover_poolable_projects
from bfs2.ui.streamlit_app.pages import classification


def _project(root, with_features=True, with_annotations=True):
    root.mkdir(parents=True, exist_ok=True)
    if with_features:
        (root / "features").mkdir(exist_ok=True)
        (root / "features" / "features.csv").write_text("object_id\n1\n")
    if with_annotations:
        (root / "annotations").mkdir(exist_ok=True)
        (root / "annotations" / "a.json").write_text("{}")
    return root


@pytest.mark.unit
def test_only_projects_with_both_artifacts_are_offered(tmp_path):
    _project(tmp_path / "good_a")
    _project(tmp_path / "good_b")
    _project(tmp_path / "no_annotations", with_annotations=False)
    _project(tmp_path / "no_features", with_features=False)
    (tmp_path / "not_a_project").mkdir()

    found = [p.name for p in discover_poolable_projects(tmp_path)]

    assert found == ["good_a", "good_b"], "offering a project that cannot load moves the error away from the choice"


@pytest.mark.unit
def test_csv_annotations_count_as_annotations(tmp_path):
    root = _project(tmp_path / "csv_project", with_annotations=False)
    (root / "annotations").mkdir(exist_ok=True)
    (root / "annotations" / "a.csv").write_text("object_id,timepoint,class_label\n1,1,x\n")

    assert [p.name for p in discover_poolable_projects(tmp_path)] == ["csv_project"]


@pytest.mark.unit
def test_discovery_is_sorted_so_the_picker_order_is_stable(tmp_path):
    for name in ("zeta", "alpha", "mu"):
        _project(tmp_path / name)

    assert [p.name for p in discover_poolable_projects(tmp_path)] == ["alpha", "mu", "zeta"]


@pytest.mark.unit
def test_a_missing_search_directory_yields_nothing_rather_than_raising(tmp_path):
    assert discover_poolable_projects(tmp_path / "does_not_exist") == []
    assert discover_poolable_projects(tmp_path / "does_not_exist" / "deeper") == []


@pytest.mark.unit
def test_a_file_passed_as_the_search_dir_is_not_scanned(tmp_path):
    target = tmp_path / "a_file.txt"
    target.write_text("x")

    assert discover_poolable_projects(target) == []


@pytest.mark.unit
def test_the_selection_is_written_to_the_parameters_csv():
    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification.render_pool_projects_tab)
    assert 'set_param("cls_pool_project_roots"' in source, (
        "which projects a model was pooled from must be recoverable from the run config"
    )
    assert 'set_param("cls_pool_search_dir"' in source
    assert "st.multiselect(" in source
    assert "st.text_area(" not in source, "the free-text box made every typo a runtime error"


@pytest.mark.unit
def test_the_pooled_roots_are_registered_as_real_parameters():
    from bfs2.config.parameter_schema import BFS2Configuration
    from bfs2.ui.streamlit_app.widget_collectors import __file__ as collectors_file

    # They live on the classification sub-config, alongside cls_n_top_features.
    classification = BFS2Configuration().classification
    assert hasattr(classification, "cls_pool_project_roots")
    assert hasattr(classification, "cls_pool_search_dir")

    from pathlib import Path

    collectors = Path(collectors_file).read_text()
    assert '"cls_pool_project_roots"' in collectors, "unregistered keys never reach the CSV"


@pytest.mark.unit
def test_the_default_params_carry_the_new_keys():
    from bfs2.config._default_params import DEFAULT_PARAMS

    names = {row["Parameter"] for row in DEFAULT_PARAMS}
    assert {"cls_pool_project_roots", "cls_pool_search_dir"} <= names


@pytest.mark.unit
def test_evaluation_results_survive_a_rerun():
    """Clicking Download ranked features must not erase the evaluation above it."""
    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification.render_train_model_tab)
    assert 'set_state("cls_show_evaluation", True)' in source
    assert 'get_state("cls_show_evaluation")' in source
    assert "if evaluate_button:\n        show_evaluation_popup" not in source, (
        "rendering off the click means any other widget interaction erases it"
    )


@pytest.mark.unit
def test_feature_groups_split_shape_from_intensity():
    from bfs2.classification.multi_project import split_feature_groups

    groups = split_feature_groups(["volume", "zernike_0", "feret_max", "int_mean", "texture_glcm_1", "granularity_2"])

    assert groups["morphology"] == ["volume", "zernike_0", "feret_max"]
    assert groups["intensity_texture"] == ["int_mean", "texture_glcm_1", "granularity_2"]


@pytest.mark.unit
def test_an_all_shape_table_yields_only_one_group():
    from bfs2.classification.multi_project import split_feature_groups

    assert list(split_feature_groups(["volume", "area"])) == ["morphology"]
    assert list(split_feature_groups(["int_mean"])) == ["intensity_texture"]
    assert split_feature_groups([]) == {}


@pytest.mark.unit
def test_the_group_comparison_reaches_the_ui_and_the_cli():
    from bfs2.classification import multi_project
    from bfs2.ui.streamlit_app.pages import classification

    run = inspect.getsource(multi_project.run_multi_project_training)
    assert "feature_group_comparison(" in run
    assert '"feature_groups": groups' in run
    assert "Which features travel?" in inspect.getsource(classification._render_pool_result)
    assert "by feature group" in inspect.getsource(multi_project.summarize_run)


@pytest.mark.unit
def test_the_batch_effect_tiles_show_the_score_the_gap_is_computed_from():
    """The Gap tile is baseline minus the POOLED leave-one-plate-out score.

    Showing the plate mean next to it gave three tiles that do not subtract
    (two real plates: 0.877 - 0.825 = 0.052 against a Gap tile reading 0.079).
    The plate mean stays, on its own tile, labelled as a plate mean.
    """
    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification._render_pool_result)

    assert "\"Leave-one-plate-out (pooled)\", f\"{effect['leave_one_plate_out']['pooled_accuracy']:.3f}\"" in source
    assert "\"Leave-one-plate-out (plate mean)\", f\"{effect['leave_one_plate_out']['mean_accuracy']:.3f}\"" in source
    assert 'col2.metric("Leave-one-plate-out",' not in source, (
        "an unlabelled plate mean beside a pooled-derived gap reads as a wrong Gap tile"
    )


@pytest.mark.unit
def test_evaluation_reports_are_named_after_the_model():
    """`reports/classifier` was a second, anonymous copy of the run's report.

    Training writes `reports/<model_stem>`; the Evaluate button defaulted to
    the literal name "classifier" whenever the trainer was already in session
    state — which is always, right after training. Two folders, same content,
    and the anonymous one overwritten by the next model evaluated.
    """
    from bfs2.ui.streamlit_app.pages import classification

    train = inspect.getsource(classification.run_training)
    popup = inspect.getsource(classification.show_evaluation_popup)

    assert 'set_state("cls_trained_model_name", model_path.stem)' in train
    assert 'get_state("cls_trained_model_name")' in popup
    assert '    model_name = "classifier"\n' not in popup, "the hardcoded default is what created the second folder"


@pytest.mark.unit
def test_no_set_param_call_passes_the_params_dict():
    """`set_param` does NOT take the params dict; `get_param` does.

        get_param(params, name, default)
        set_param(name, value, save=True)

    Assuming they were symmetric put a dict in the `name` slot, so
    `params[{...}] = ...` raised "TypeError: unhashable type: 'dict'" and
    crashed the whole Classify page on render.

    Two things this test had to learn the hard way:

    * Its previous version asserted the BROKEN call text, which locked the
      bug in rather than catching it.
    * Binding against `inspect.signature` does NOT catch it either — checked:
      `set_param(params, "k", "v")` binds happily, because `save` accepts a
      third positional. Arity is not the discriminator; the identity of the
      first argument is.
    """
    import ast
    from pathlib import Path

    page = Path(inspect.getfile(classification))
    tree = ast.parse(page.read_text(encoding="utf-8"), filename=str(page))

    problems = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id != "set_param" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Name) and first.id == "params":
            problems.append(f"{page.name}:{node.lineno}: set_param(params, ...) — it fetches params itself")

    assert not problems, "\n".join(problems)
