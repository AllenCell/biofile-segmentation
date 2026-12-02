"""The classifier benchmark: identical scene-grouped folds for every feature set.

The comparison is only meaningful if no scene is split across train and test, if every
set sees exactly the same folds and rows, and if ``gold`` is exactly the gold pickle's
features. Each of those is pinned here on a small synthetic plate.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")

from bfs2.classification.annotations import AnnotationClass, AnnotationManager, AnnotationTemplate  # noqa: E402
from bfs2.classification.benchmark import (  # noqa: E402
    DEFAULT_MERGE_CLASSES,
    make_folds,
    parse_merge_classes,
    parse_train_fractions,
    resolve_feature_sets,
    run_classifier_benchmark,
    subsample_training_fold,
)
from bfs2.classification.classifier_trainer import ClassifierTrainer  # noqa: E402

CLASSES = ["interphase", "prophase", "metaphase", "apoptotic"]


def _plate(n_scenes: int = 10, per_scene: int = 16, seed: int = 0):
    """Features with class signal in gpu_* and noise in cp_*, annotations, and an embedding table."""
    rng = np.random.default_rng(seed)
    rows, annotations = [], []
    for s in range(n_scenes):
        scene = f"plate_A{s:02d}_S0"
        for obj in range(1, per_scene + 1):
            label = CLASSES[(s + obj) % len(CLASSES)]
            k = CLASSES.index(label)
            rows.append(
                {
                    "scene_id": scene,
                    "timepoint": 1,
                    "object_id": obj,
                    "gpu_volume_um3_C0_nuclei": k * 3.0 + rng.normal(0, 0.3),
                    "gpu_int_mean_C1_nuclei": rng.normal(0, 1),
                    "cp_AreaShape_Solidity_C0_nuclei": rng.normal(0, 1),
                    "cp_Intensity_MeanIntensity_C1_nuclei": rng.normal(0, 1),
                    "Metadata_Well": f"A{s:02d}",
                }
            )
            annotations.append((scene, obj, label))
        # An unlabelled object, which must never enter the benchmark.
        rows.append({**rows[-1], "object_id": per_scene + 1})
    features = pd.DataFrame(rows)
    embeddings = features[["scene_id", "timepoint", "object_id"]].copy()
    for i in range(3):
        embeddings[f"emb_toy_{i}"] = rng.normal(0, 1, len(embeddings))
    embeddings["emb_other_0"] = rng.normal(0, 1, len(embeddings))
    return features, annotations, embeddings


def _annotation_file(tmp_path, annotations, extra=()):
    template = AnnotationTemplate(name="toy", classes=[AnnotationClass(name=c) for c in CLASSES])
    manager = AnnotationManager(template=template)
    for scene, obj, label in [*annotations, *extra]:
        manager.add_annotation(object_id=obj, timepoint=1, label=label, scene_id=scene)
    path = tmp_path / "annotations.json"
    manager.save(path)
    return path


def _gold_pickle(tmp_path, features, names):
    trainer = ClassifierTrainer(
        model_type="random_forest", model_params={"n_estimators": 7, "class_weight": "balanced"}
    )
    X = features[names].to_numpy()
    trainer.fit(X, np.arange(len(X)) % 2, class_names=["a", "b"], feature_names=names, compute_cv=False)
    path = tmp_path / "gold.pkl"
    trainer.save(path)
    with open(path, "rb") as handle:
        bundle = pickle.load(handle)
    bundle["training_result"] = {"accuracy": 0.9, "balanced_accuracy": 0.6, "n_samples": 10}
    with open(path, "wb") as handle:
        pickle.dump(bundle, handle)
    return path


@pytest.mark.unit
def test_make_folds_never_splits_a_scene_and_reshuffles_per_repeat():
    y = np.tile([0, 1, 2], 40)
    groups = np.repeat([f"s{i}" for i in range(12)], 10)
    splits = make_folds(y, groups, folds=4, repeats=3, seed=5)

    assert len(splits) == 12
    for repeat in range(3):
        tests = [test for r, _, _, test in splits if r == repeat]
        assert sorted(np.concatenate(tests).tolist()) == list(range(len(y)))
    for _, _, train, test in splits:
        assert not set(groups[train]) & set(groups[test])
    first = [frozenset(groups[t]) for r, _, _, t in splits if r == 0]
    second = [frozenset(groups[t]) for r, _, _, t in splits if r == 1]
    assert set(first) != set(second)


@pytest.mark.unit
def test_make_folds_refuses_fewer_scenes_than_folds():
    with pytest.raises(ValueError, match="at least 5 scenes"):
        make_folds(np.array([0, 1, 0, 1]), np.array(["a", "a", "b", "b"]), folds=5, repeats=1, seed=0)


@pytest.mark.unit
def test_resolve_feature_sets_families_unions_and_model_scoped_embeddings():
    columns = ["gpu_a", "cp_b", "emb_toy_0", "emb_toy_1", "emb_toy_big_0", "emb_other_0", "cp_c"]
    sets = resolve_feature_sets(["gpu", "cp", "gpu+cp", "emb", "emb:toy", "all"], columns)

    assert sets["gpu"] == ["gpu_a"]
    assert sets["cp"] == ["cp_b", "cp_c"]
    assert sets["gpu+cp"] == ["gpu_a", "cp_b", "cp_c"]
    assert sets["emb"] == ["emb_toy_0", "emb_toy_1", "emb_toy_big_0", "emb_other_0"]
    assert sets["emb:toy"] == ["emb_toy_0", "emb_toy_1"]
    assert sets["all"] == columns


@pytest.mark.unit
def test_resolve_feature_sets_rejects_unknown_empty_and_ungrounded_gold():
    with pytest.raises(ValueError, match="Unknown feature set"):
        resolve_feature_sets(["texture"], ["gpu_a"])
    with pytest.raises(ValueError, match="matches no feature column"):
        resolve_feature_sets(["emb"], ["gpu_a"])
    with pytest.raises(ValueError, match="gold model pickle"):
        resolve_feature_sets(["gold"], ["gpu_a"])
    with pytest.raises(ValueError, match="not in the feature table"):
        resolve_feature_sets(["gold"], ["gpu_a"], gold_features=["gpu_a", "cp_gone"])


@pytest.mark.unit
def test_parse_merge_classes_default_text_and_fire_tuple():
    assert parse_merge_classes("default") == DEFAULT_MERGE_CLASSES
    assert parse_merge_classes(None) is None
    assert parse_merge_classes("a=x, b=y") == {"a": "x", "b": "y"}
    assert parse_merge_classes(("a=x", "b=y")) == {"a": "x", "b": "y"}
    with pytest.raises(ValueError, match="class=coarse_class"):
        parse_merge_classes("a")


@pytest.mark.unit
def test_benchmark_writes_every_output_and_scores_identical_folds(tmp_path):
    features, annotations, embeddings = _plate()
    ann = _annotation_file(tmp_path, annotations, extra=[("no_such_scene", 1, "interphase")])
    gold_names = ["gpu_volume_um3_C0_nuclei", "cp_AreaShape_Solidity_C0_nuclei"]
    gold = _gold_pickle(tmp_path, features, gold_names)
    out = tmp_path / "bench"

    result = run_classifier_benchmark(
        ann,
        features,
        feature_sets="gold,gpu,cp,gpu+cp,emb:toy,all",
        folds=3,
        repeats=2,
        seed=1,
        extra_tables=[embeddings],
        out_dir=out,
        gold_model=gold,
        n_bootstrap=200,
    )

    expected = [
        "summary.csv",
        "folds.csv",
        "pairwise.csv",
        "predictions.parquet",
        "report.md",
        *[f"confusion_{name}.png" for name in ("gold", "gpu", "cp", "gpu+cp", "emb_toy", "all")],
    ]
    for name in expected:
        assert (out / name).stat().st_size > 0, name

    # The gold set is exactly the pickle's feature names; Metadata_ never becomes a feature.
    assert result.feature_sets["gold"] == gold_names
    assert result.feature_sets["emb:toy"] == ["emb_toy_0", "emb_toy_1", "emb_toy_2"]
    assert not any(c.startswith("Metadata_") for c in result.feature_sets["all"])
    assert "emb_other_0" in result.feature_sets["all"]

    # Only labelled objects that have a feature row are scored.
    assert result.n_objects == len(annotations)
    assert result.n_unmatched_annotations == 1
    assert result.class_names == CLASSES

    # Identical folds and rows for every set and model, and no scene on both sides.
    predictions = pd.read_parquet(out / "predictions.parquet")
    keyed = predictions.set_index(["repeat", "scene_id", "timepoint", "object_id"])["fold"]
    reference = None
    for (_, _), group in predictions.groupby(["feature_set", "model"]):
        assignment = group.set_index(["repeat", "scene_id", "timepoint", "object_id"])["fold"].sort_index()
        assert len(assignment) == 2 * len(annotations)
        if reference is None:
            reference = assignment
        pd.testing.assert_series_equal(assignment, reference)
    assert keyed.groupby(["repeat", "scene_id"]).nunique().max() == 1

    # gpu carries the class signal; the per-class recalls and three models are reported.
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["model"]) == {"random_forest", "linear_probe", "knn"}
    assert {f"recall_{c}" for c in CLASSES} <= set(summary["metric"])
    gpu = summary[(summary.feature_set == "gpu") & (summary.model == "random_forest")]
    cp = summary[(summary.feature_set == "cp") & (summary.model == "random_forest")]
    gpu_bacc = gpu[gpu.metric == "balanced_accuracy"]["mean"].iloc[0]
    assert gpu_bacc > cp[cp.metric == "balanced_accuracy"]["mean"].iloc[0] + 0.3

    pairwise = pd.read_csv(out / "pairwise.csv")
    assert len(pairwise) == 3 * 15 * 3  # models x set pairs x headline metrics
    row = pairwise[
        (pairwise.model == "random_forest")
        & (pairwise.set_a == "gpu")
        & (pairwise.set_b == "cp")
        & (pairwise.metric == "balanced_accuracy")
    ].iloc[0]
    assert row.ci_low > 0 and row.mcnemar_p < 0.05

    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Gold model check" in report and "0.900" in report
    assert "per-dimension standardisation, both fitted on each training fold only" in report


@pytest.mark.unit
def test_benchmark_extra_table_join_drops_uncovered_rows_from_every_set(tmp_path):
    features, annotations, embeddings = _plate(n_scenes=6, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)
    # Two labelled objects have no embedding row.
    partial = embeddings.iloc[2:]
    path = tmp_path / "emb.parquet"
    partial.to_parquet(path)

    result = run_classifier_benchmark(
        ann,
        features,
        feature_sets=["gpu", "emb"],
        folds=3,
        repeats=1,
        extra_tables=[path],
        out_dir=tmp_path / "bench",
        n_bootstrap=50,
    )

    assert result.n_objects == len(annotations) - 2
    counts = result.predictions.groupby(["feature_set", "model"]).size()
    assert set(counts) == {len(annotations) - 2}


@pytest.mark.unit
def test_benchmark_extra_table_rejects_duplicate_keys_and_clashing_columns(tmp_path):
    features, annotations, embeddings = _plate(n_scenes=4, per_scene=4)
    ann = _annotation_file(tmp_path, annotations)
    with pytest.raises(ValueError, match="duplicate"):
        run_classifier_benchmark(
            ann,
            features,
            "emb",
            folds=2,
            repeats=1,
            extra_tables=[pd.concat([embeddings, embeddings.head(1)])],
            out_dir=tmp_path / "a",
        )
    clash = features[["scene_id", "timepoint", "object_id", "gpu_int_mean_C1_nuclei"]]
    with pytest.raises(ValueError, match="repeats column"):
        run_classifier_benchmark(ann, features, "gpu", folds=2, repeats=1, extra_tables=[clash], out_dir=tmp_path / "b")


@pytest.mark.unit
def test_benchmark_merge_classes_scores_the_coarse_scheme(tmp_path):
    features, annotations, _ = _plate(n_scenes=6, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)

    result = run_classifier_benchmark(
        ann, features, "gpu", folds=3, repeats=1, merge_classes="default", out_dir=tmp_path / "m", n_bootstrap=50
    )

    assert result.class_names == ["interphase", "mitotic", "apoptotic"]
    truth = result.predictions.drop_duplicates(["scene_id", "object_id"]).set_index(["scene_id", "object_id"])
    original = {(s, o): label for s, o, label in annotations}
    for (scene, obj), label in truth["truth_label"].items():
        assert label == DEFAULT_MERGE_CLASSES[original[(scene, obj)]]
    assert "merge_classes" in (tmp_path / "m" / "report.md").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="does not map"):
        run_classifier_benchmark(
            ann, features, "gpu", folds=3, repeats=1, merge_classes="interphase=interphase", out_dir=tmp_path / "x"
        )


@pytest.mark.unit
def test_bfs_console_routes_classifier_benchmark_through_fire(tmp_path):
    """`bfs classifier-benchmark` reaches the benchmark through the console Fire actually dispatches."""
    import fire

    from bfs2.cli_entry import BFS2Console

    features, annotations, embeddings = _plate(n_scenes=6, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)
    table = tmp_path / "features.csv"
    features.to_csv(table, index=False)
    emb = tmp_path / "emb.parquet"
    embeddings.to_parquet(emb)
    out = tmp_path / "cli"

    code = fire.Fire(
        BFS2Console(),
        command=[
            "classifier-benchmark",
            str(ann),
            str(table),
            "--feature_sets=gpu,emb:toy",
            f"--extra_tables={emb}",
            "--merge_classes=default",
            f"--output_dir={out}",
            "--folds=3",
            "--repeats=1",
            "--n_bootstrap=50",
        ],
    )

    assert code == 0
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["feature_set"]) == {"gpu", "emb:toy"}
    assert (out / "confusion_emb_toy.png").exists()


def _rare_class_plate(n_scenes: int = 10):
    """Perfectly separable classes where 'apoptotic' lives in only 2 scenes."""
    rows, annotations = [], []
    for s in range(n_scenes):
        scene = f"plate_B{s:02d}_S0"
        labels = ["interphase", "metaphase"] * 4 + (["apoptotic"] * 4 if s < 2 else [])
        for obj, label in enumerate(labels, start=1):
            k = CLASSES.index(label)
            rows.append({"scene_id": scene, "timepoint": 1, "object_id": obj, "gpu_volume_um3": k * 10.0 + obj * 0.01})
            annotations.append((scene, obj, label))
    return pd.DataFrame(rows), annotations


@pytest.mark.unit
def test_benchmark_scores_a_class_absent_from_a_test_fold_as_missing_not_zero(tmp_path):
    features, annotations = _rare_class_plate()
    ann = _annotation_file(tmp_path, annotations)

    result = run_classifier_benchmark(
        ann, features, "gpu", folds=5, repeats=1, out_dir=tmp_path / "rare", n_bootstrap=50
    )

    rf = result.folds[result.folds.model == "random_forest"]
    # Three of the five test folds hold no apoptotic object: perfect folds, not 0.667.
    assert (rf["accuracy"] == 1.0).all()
    assert (rf["macro_f1"] == 1.0).all()
    assert rf["recall_apoptotic"].isna().sum() == 3
    summary = result.summary.set_index(["feature_set", "model", "metric"])
    row = summary.loc[("gpu", "random_forest", "recall_apoptotic")]
    assert row["mean"] == 1.0 and row["n_folds"] == 2
    assert summary.loc[("gpu", "random_forest", "macro_f1"), "mean"] == 1.0


@pytest.mark.unit
def test_model_specs_keep_stored_gold_params_and_refuse_a_probe_name():
    from bfs2.classification.benchmark import _model_specs

    stored = {"n_estimators": 7, "class_weight": None}
    assert _model_specs("random_forest", stored)["random_forest"][1] == stored
    assert _model_specs("random_forest", None)["random_forest"][1]["class_weight"] == "balanced"
    with pytest.raises(ValueError, match="collides"):
        _model_specs("knn", None)


@pytest.mark.unit
def test_fit_predict_encodes_a_fold_missing_a_class_contiguously(monkeypatch):
    """xgboost-style estimators refuse labels that are not 0..m-1; global codes must come back."""
    from sklearn.base import BaseEstimator, ClassifierMixin

    from bfs2.classification import classifier_trainer
    from bfs2.classification.benchmark import _fit_predict

    class Strict(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            if not np.array_equal(np.unique(y), np.arange(len(np.unique(y)))):
                raise ValueError(f"Invalid classes inferred from unique values of y: {np.unique(y)}")
            self.classes_ = np.unique(y)
            self.threshold_ = X[:, 0].mean()
            return self

        def predict(self, X):
            return (X[:, 0] > self.threshold_).astype(int)

    monkeypatch.setitem(classifier_trainer.AVAILABLE_CLASSIFIERS, "strict", {"class": Strict, "default_params": {}})
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    y = np.array([0, 0, 2, 2])  # class 1 absent from this training fold

    predicted = _fit_predict("strict", {}, 0, X, y, np.array([[0.05], [5.05]]), ["a", "b", "c"], ["f"])

    assert predicted.tolist() == [0, 2]


@pytest.mark.unit
def test_benchmark_intervals_account_for_repeats_resplitting_the_same_objects(tmp_path):
    features, annotations, _ = _plate(n_scenes=8, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)

    result = run_classifier_benchmark(
        ann, features, "gpu,cp", folds=4, repeats=3, out_dir=tmp_path / "ci", n_bootstrap=500
    )

    for frame in (result.summary, result.pairwise):
        corrected = frame["ci_high"] - frame["ci_low"]
        bootstrap = frame["bootstrap_ci_high"] - frame["bootstrap_ci_low"]
        assert (corrected[bootstrap > 0] > bootstrap[bootstrap > 0]).all()
    row = result.pairwise[
        (result.pairwise.model == "random_forest") & (result.pairwise.metric == "balanced_accuracy")
    ].iloc[0]
    assert row.p_corrected_t < 0.05 and row.ci_low > 0


@pytest.mark.unit
def test_bfs_console_accepts_none_for_optional_lists(tmp_path):
    import fire

    from bfs2.cli_entry import BFS2Console

    features, annotations, _ = _plate(n_scenes=6, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)
    table = tmp_path / "features.csv"
    features.to_csv(table, index=False)

    code = fire.Fire(
        BFS2Console(),
        command=[
            "classifier-benchmark",
            str(ann),
            str(table),
            "--feature_sets=gpu",
            "--merge_classes=None",
            "--extra_tables=None",
            f"--output_dir={tmp_path / 'none'}",
            "--folds=3",
            "--repeats=1",
            "--n_bootstrap=20",
        ],
    )

    assert code == 0


@pytest.mark.unit
def test_benchmark_refuses_a_missing_output_writer_before_any_work(tmp_path, monkeypatch):
    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "matplotlib" else real_find_spec(name, *args),
    )
    features, annotations, _ = _plate(n_scenes=6, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)
    out = tmp_path / "never"

    with pytest.raises(ImportError, match=r"matplotlib.*bfs2\[benchmark\]"):
        run_classifier_benchmark(ann, features, "gpu", folds=3, repeats=1, out_dir=out, n_bootstrap=20)

    assert not out.exists()


@pytest.mark.unit
def test_benchmark_writes_report_when_the_ungrouped_gold_reference_cannot_split(tmp_path):
    """Seven classes of 4 objects: scene-grouped 2-fold works, an ungrouped 5-fold split cannot."""
    classes = [f"stage{k}" for k in range(7)]
    rows, manager = (
        [],
        AnnotationManager(template=AnnotationTemplate(name="tiny", classes=[AnnotationClass(name=c) for c in classes])),
    )
    for s in range(14):
        for obj in (1, 2):
            k = (2 * s + obj - 1) % 7
            rows.append(
                {"scene_id": f"tiny_S{s}", "timepoint": 1, "object_id": obj, "gpu_volume_um3": k * 5.0 + s * 0.01}
            )
            manager.add_annotation(object_id=obj, timepoint=1, label=classes[k], scene_id=f"tiny_S{s}")
    features = pd.DataFrame(rows)
    ann = tmp_path / "annotations.json"
    manager.save(ann)
    gold = _gold_pickle(tmp_path, features, ["gpu_volume_um3"])
    out = tmp_path / "tiny"

    run_classifier_benchmark(
        ann, features, "gold,gpu", folds=2, repeats=1, out_dir=out, gold_model=gold, n_bootstrap=20
    )

    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Gold model check" in report
    assert "ungrouped 5-fold" not in report


def _scenes_with_a_rare_class(n_scenes: int = 20):
    """Codes and scenes: interphase everywhere, mitosis in most scenes, class 2 in two scenes only."""
    y, groups = [], []
    for s in range(n_scenes):
        labels = [0] * (6 + s % 5) + [1] * (s % 3) + ([2] * 3 if s in (4, 13) else [])
        y += labels
        groups += [f"s{s:02d}"] * len(labels)
    return np.array(y), np.array(groups)


@pytest.mark.unit
def test_subsample_training_fold_keeps_whole_training_scenes_and_never_a_test_object():
    y, groups = _scenes_with_a_rare_class()
    fractions = [0.1, 0.25, 0.5, 1.0]

    for repeat, fold, train, test in make_folds(y, groups, folds=4, repeats=2, seed=3):
        subsets = subsample_training_fold(y, groups, train, fractions, np.random.default_rng([3, repeat, fold]))

        # Fraction 1.0 is the training fold itself, row for row.
        assert np.array_equal(subsets[1.0], train)
        train_scenes = np.unique(groups[train])
        previous: set[int] = set()
        for fraction in fractions[:-1]:
            kept = subsets[fraction]
            assert set(kept) <= set(train) and not set(kept) & set(test)
            # Whole scenes: every training row of a kept scene is kept.
            kept_scenes = np.unique(groups[kept])
            assert set(kept) == set(train[np.isin(groups[train], kept_scenes)])
            # Every class the training fold holds keeps a scene, at 0.1 too.
            assert set(y[kept]) == set(y[train])
            assert len(kept_scenes) >= round(fraction * len(train_scenes))
            # Smaller fractions nest in larger ones.
            assert previous <= set(kept)
            previous = set(kept)
        assert len(subsets[0.5]) < len(train)


@pytest.mark.unit
def test_subsample_training_fold_is_deterministic_for_a_seed_and_varies_with_it():
    y, groups = _scenes_with_a_rare_class(n_scenes=30)
    train = np.flatnonzero(~np.isin(groups, ["s00", "s01", "s02"]))

    first = subsample_training_fold(y, groups, train, [0.25], np.random.default_rng([0, 0, 0]))[0.25]
    again = subsample_training_fold(y, groups, train, [0.25], np.random.default_rng([0, 0, 0]))[0.25]
    other = subsample_training_fold(y, groups, train, [0.25], np.random.default_rng([1, 0, 0]))[0.25]

    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.unit
def test_parse_train_fractions_text_fire_tuple_number_and_refusals():
    assert parse_train_fractions(None) == [1.0]
    assert parse_train_fractions("1.0,0.1, 0.25") == [0.1, 0.25, 1.0]
    assert parse_train_fractions((0.5, 1.0, 0.5)) == [0.5, 1.0]
    assert parse_train_fractions(0.5) == [0.5]
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        parse_train_fractions("0,0.5")
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        parse_train_fractions("1.5")
    with pytest.raises(ValueError, match="comma-separated"):
        parse_train_fractions("half")


@pytest.mark.unit
def test_benchmark_train_fraction_one_reproduces_the_plain_run_exactly(tmp_path):
    features, annotations, embeddings = _plate(n_scenes=8, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)
    kwargs = {"folds": 4, "repeats": 2, "seed": 2, "extra_tables": [embeddings], "n_bootstrap": 50}

    plain = run_classifier_benchmark(ann, features, "gpu,emb:toy", out_dir=tmp_path / "plain", **kwargs)
    curve = run_classifier_benchmark(
        ann, features, "gpu,emb:toy", out_dir=tmp_path / "curve", train_fractions="0.5,1.0", **kwargs
    )

    # A plain run writes no fraction columns, as before the option existed.
    for name in ("summary.csv", "folds.csv", "pairwise.csv"):
        assert "train_fraction" not in pd.read_csv(tmp_path / "plain" / name).columns
        assert "train_fraction" in pd.read_csv(tmp_path / "curve" / name).columns
    assert "train_fraction" not in pd.read_parquet(tmp_path / "plain" / "predictions.parquet").columns

    plain_folds = pd.read_csv(tmp_path / "plain" / "folds.csv")
    full = curve.folds[curve.folds.train_fraction == 1.0].reset_index(drop=True)
    pd.testing.assert_frame_equal(full[plain_folds.columns], plain.folds[plain_folds.columns])
    assert (full["train_nucleus_fraction"] == 1.0).all()
    columns = ["feature_set", "model", "metric", "mean", "sd", "ci_low", "ci_high", "n_folds"]
    pd.testing.assert_frame_equal(
        curve.summary[curve.summary.train_fraction == 1.0][columns].reset_index(drop=True),
        plain.summary[columns],
    )
    keys = ["feature_set", "model", "repeat", "scene_id", "timepoint", "object_id"]
    at_one = curve.predictions[curve.predictions.train_fraction == 1.0]
    pd.testing.assert_frame_equal(
        at_one.sort_values(keys).reset_index(drop=True), plain.predictions.sort_values(keys).reset_index(drop=True)
    )


@pytest.mark.unit
def test_benchmark_train_fractions_pair_identical_test_folds_and_report_the_realised_fraction(tmp_path):
    features, annotations, _ = _plate(n_scenes=12, per_scene=8)
    ann = _annotation_file(tmp_path, annotations)
    out = tmp_path / "curve"

    result = run_classifier_benchmark(
        ann, features, "gpu,cp", folds=3, repeats=2, seed=4, out_dir=out, train_fractions=(0.25, 1.0), n_bootstrap=50
    )

    folds = pd.read_csv(out / "folds.csv")
    small, full = folds[folds.train_fraction == 0.25], folds[folds.train_fraction == 1.0]
    assert (small["n_train"] < small["n_train_full"]).all()
    assert np.allclose(small["train_nucleus_fraction"], small["n_train"] / small["n_train_full"])
    assert (small["n_train_scenes"] == 2).all()  # round(0.25 * 8 training scenes)
    # The test folds are the same objects at every fraction.
    keys = ["feature_set", "model", "repeat", "fold", "scene_id", "timepoint", "object_id"]
    at = {
        fraction: result.predictions[result.predictions.train_fraction == fraction][keys]
        .sort_values(keys)
        .reset_index(drop=True)
        for fraction in (0.25, 1.0)
    }
    pd.testing.assert_frame_equal(at[0.25], at[1.0])
    assert small["n_test"].tolist() == full["n_test"].tolist()

    summary = pd.read_csv(out / "summary.csv")
    realised = summary[summary.train_fraction == 0.25]["train_nucleus_fraction"]
    assert realised.between(0.0, 1.0, inclusive="neither").all()

    pairwise = pd.read_csv(out / "pairwise.csv")
    within = pairwise[pairwise.train_fraction == pairwise.train_fraction_b]
    against_full = pairwise[pairwise.train_fraction != pairwise.train_fraction_b]
    assert len(within) == 3 * 2 * 3  # models x fractions x headline metrics, one set pair
    assert set(zip(against_full.set_a, against_full.set_b, strict=True)) == {("gpu", "gpu"), ("cp", "cp")}
    assert (against_full.train_fraction == 0.25).all() and (against_full.train_fraction_b == 1.0).all()

    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Training subsample" in report
    assert "## Training fraction 0.25" in report and "## Training fraction 1\n" in report
    assert "| gpu @ 1 |" in report
    assert (out / "confusion_gpu_train0.25.png").exists() and (out / "confusion_gpu.png").exists()


@pytest.mark.unit
def test_benchmark_train_fractions_run_is_deterministic(tmp_path):
    features, annotations, _ = _plate(n_scenes=10, per_scene=6)
    ann = _annotation_file(tmp_path, annotations)

    for i in range(2):
        run_classifier_benchmark(
            ann, features, "gpu", folds=3, repeats=2, seed=7, out_dir=tmp_path / f"r{i}", train_fractions="0.3,1"
        )

    for name in ("summary.csv", "folds.csv", "pairwise.csv"):
        assert (tmp_path / "r0" / name).read_bytes() == (tmp_path / "r1" / name).read_bytes()


@pytest.mark.unit
def test_bfs_console_routes_train_fractions_through_fire(tmp_path):
    import fire

    from bfs2.cli_entry import BFS2Console

    features, annotations, _ = _plate(n_scenes=8, per_scene=6)
    ann = _annotation_file(tmp_path, annotations)
    table = tmp_path / "features.csv"
    features.to_csv(table, index=False)
    out = tmp_path / "cli"

    code = fire.Fire(
        BFS2Console(),
        command=[
            "classifier-benchmark",
            str(ann),
            str(table),
            "--feature_sets=gpu",
            "--train_fractions=0.5,1.0",
            f"--output_dir={out}",
            "--folds=3",
            "--repeats=1",
            "--n_bootstrap=20",
        ],
    )

    assert code == 0
    assert set(pd.read_csv(out / "summary.csv")["train_fraction"]) == {0.5, 1.0}


@pytest.mark.unit
def test_benchmark_refuses_a_train_fraction_too_small_for_the_knn_probe_before_any_fit(tmp_path):
    features, annotations, _ = _plate(n_scenes=10, per_scene=4)
    ann = _annotation_file(tmp_path, annotations)

    with pytest.raises(ValueError, match="fewer than the kNN probe's 10 neighbours"):
        run_classifier_benchmark(
            ann, features, "gpu", folds=5, repeats=1, out_dir=tmp_path / "small", train_fractions="0.1,1.0"
        )

    assert not (tmp_path / "small" / "summary.csv").exists()
