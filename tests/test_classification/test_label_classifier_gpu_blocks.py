"""LabelClassifier's GPU predict uploads rows in blocks; the outputs equal one upload.

CI has no GPU or cuML, so the GPU branch runs against a stand-in ``cp`` that is
numpy and a scikit-learn forest in place of cuML's: what is under test is the
row blocking, which must not change any output.
"""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

import bfs2.classification.classifier as classifier_module
from bfs2.classification.classifier import LabelClassifier

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_gpu(monkeypatch):
    uploads: list[int] = []

    def asarray(x, dtype=None):
        array = np.asarray(x, dtype=dtype)
        uploads.append(len(array))
        return array

    fake = types.SimpleNamespace(asarray=asarray, asnumpy=np.asarray, nan_to_num=np.nan_to_num)
    monkeypatch.setattr(classifier_module, "cp", fake)
    return uploads


def _fitted(rng) -> tuple[LabelClassifier, pd.DataFrame]:
    frame = pd.DataFrame(rng.standard_normal((600, 5)), columns=[f"f{i}" for i in range(5)])
    frame.loc[3, "f1"] = np.nan
    labels = np.where(frame["f0"] > 0, "dividing", "interphase")
    clf = LabelClassifier(use_gpu=False, class_names=["dividing", "interphase"])
    clf.fit(frame, labels)
    clf._model.set_params(n_jobs=1)
    return clf, frame


def test_gpu_predict_uploads_in_blocks_and_matches_one_upload(monkeypatch, fake_gpu):
    rng = np.random.default_rng(0)
    clf, frame = _fitted(rng)
    test = pd.DataFrame(rng.standard_normal((1000, 5)), columns=frame.columns)

    clf._use_gpu = True
    monkeypatch.setattr(classifier_module, "GPU_PREDICT_BLOCK_BYTES", 10**9)
    whole_labels, whole_proba = clf.predict(test), clf.predict_proba(test)
    assert fake_gpu == [1000, 1000]

    fake_gpu.clear()
    monkeypatch.setattr(classifier_module, "GPU_PREDICT_BLOCK_BYTES", 4 * 5 * 300)  # 300 rows per upload
    np.testing.assert_array_equal(clf.predict(test), whole_labels)
    np.testing.assert_array_equal(clf.predict_proba(test.to_numpy()), whole_proba)
    assert fake_gpu == [300, 300, 300, 100] * 2


def test_cpu_predict_is_one_call(monkeypatch):
    rng = np.random.default_rng(1)
    clf, frame = _fitted(rng)
    calls: list[int] = []
    original = clf._model.predict_proba
    monkeypatch.setattr(clf._model, "predict_proba", lambda X: calls.append(len(X)) or original(X))
    monkeypatch.setattr(classifier_module, "GPU_PREDICT_BLOCK_BYTES", 1)
    clf.predict_proba(frame)
    assert calls == [600]
