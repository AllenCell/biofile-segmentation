"""Direct-CLI flags that were accepted and then written to keys no stage reads.

Every test drives the console surface Fire routes ``bfs`` through (``BFS2Console``), most
of them through ``fire.Fire`` itself so the flag spelling and Fire's value parsing are
part of what is checked.
"""

from __future__ import annotations

import csv
from types import SimpleNamespace

import fire
import pytest

from bfs2.cli_entry import BFS2Console

_CHANNEL_INDEX_KEYS = (
    "nuclei_channel_index",
    "seg_nuclei_channel_index",
    "seg_input_channel_index",
    "seg_roi_source_channel_index",
    "track_mask_channel_index",
)


@pytest.fixture
def captured(monkeypatch):
    """Stub the batch engine on the console class and return what it was handed."""
    seen: dict = {}

    def fake_run_batch_pipeline(self, **kwargs):
        seen.update(kwargs)
        return {"success": True}

    monkeypatch.setattr(BFS2Console, "_run_batch_pipeline", fake_run_batch_pipeline)
    return seen


def _bfs(*argv: str):
    return fire.Fire(BFS2Console, command=list(argv))


def _segment(tmp_path, *flags: str):
    return _bfs(
        "segment",
        "--input-path",
        str(tmp_path / "input.nd2"),
        "--output-dir",
        str(tmp_path / "project"),
        "--nogpu",
        *flags,
    )


@pytest.mark.unit
def test_classify_flags_reach_the_cls_keys_the_stage_reads(tmp_path, captured):
    """--model-path / --annotations-path / --classifier-type / --features-path set the cls_* keys."""
    saved = tmp_path / "saved.csv"
    rc = _bfs(
        "classify",
        "--features-path",
        str(tmp_path / "features.parquet"),
        "--model-path",
        str(tmp_path / "m.joblib"),
        "--annotations-path",
        str(tmp_path / "a.csv"),
        "--classifier-type",
        "logistic_regression",
        "--output-dir",
        str(tmp_path / "project"),
        "--save-params-csv",
        str(saved),
    )

    assert rc == 0
    params = captured["params"]
    assert params["cls_features_file"] == str(tmp_path / "features.parquet")
    assert params["cls_model_file"] == str(tmp_path / "m.joblib")
    assert params["cls_annotations_file"] == str(tmp_path / "a.csv")
    assert params["cls_model_type"] == "logistic_regression"
    # The CLI writes no classification_* key: any that exist are the untouched seed rows.
    from bfs2.cli_parity import _default_params

    defaults = _default_params()
    seeded = {key: value for key, value in params.items() if key.startswith("classification_")}
    assert seeded == {key: defaults[key] for key in seeded}
    with saved.open(encoding="utf-8", newline="") as handle:
        rows = {row["Parameter"]: row["Value"] for row in csv.DictReader(handle)}
    assert rows["cls_model_file"] == str(tmp_path / "m.joblib")
    assert rows["cls_model_type"] == "logistic_regression"


@pytest.mark.unit
def test_classify_rejects_a_classifier_type_the_trainer_does_not_know(tmp_path, captured):
    """An unknown --classifier-type fails before the run instead of at the trainer."""
    with pytest.raises(ValueError, match="not_a_classifier"):
        _bfs(
            "classify",
            "--features-path",
            str(tmp_path / "features.parquet"),
            "--classifier-type",
            "not_a_classifier",
        )
    assert captured == {}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (("--use-3d", "false"), "2d_stitched"),
        (("--nouse_3d",), "2d_stitched"),
        (("--use-3d", "true", "--seg-nuclei-method", "3d_flows"), "3d_flows"),
        (("--method", "2d_stitched"), "2d_stitched"),
    ],
)
def test_segment_method_flags_set_seg_nuclei_method(tmp_path, captured, flags, expected):
    """--use-3d and --method change seg_nuclei_method, which the registry seeds as 3d_flows."""
    rc = _segment(tmp_path, "--channel", "1", *flags)

    assert rc == 0
    assert captured["params"]["seg_nuclei_method"] == expected


@pytest.mark.unit
def test_pipeline_use_3d_false_sets_seg_nuclei_method(tmp_path, captured):
    """`bfs pipeline` maps --use-3d the same way as `bfs segment`."""
    rc = _bfs("pipeline", "--input-path", str(tmp_path / "in.nd2"), "--stages", "segment", "--use-3d", "false")

    assert rc == 0
    assert captured["params"]["seg_nuclei_method"] == "2d_stitched"


@pytest.mark.unit
def test_seg_nuclei_method_alone_is_not_overridden_by_the_use_3d_default(tmp_path, captured):
    """Guard (passes before the fix too): an absent --use-3d must not force 3d_flows."""
    rc = _segment(tmp_path, "--channel", "1", "--seg-nuclei-method", "2d_stitched")

    assert rc == 0
    assert captured["params"]["seg_nuclei_method"] == "2d_stitched"


@pytest.mark.unit
@pytest.mark.parametrize(
    "flags",
    [
        ("--use-3d", "true", "--seg-nuclei-method", "2d_stitched"),
        ("--use-3d", "false", "--method", "3d_flows"),
    ],
)
def test_conflicting_method_flags_raise_naming_both(tmp_path, captured, flags):
    """Two explicit method flags that disagree are an error, not a silent pick."""
    with pytest.raises(ValueError, match="Conflicting") as excinfo:
        _segment(tmp_path, "--channel", "1", *flags)
    message = str(excinfo.value)
    assert "--use-3d" in message
    assert ("--seg-nuclei-method" in message) or ("--method" in message)
    assert captured == {}


@pytest.mark.unit
@pytest.mark.parametrize("flags", [("--method", "3dflows"), ("--use-3d", "maybe")])
def test_invalid_method_values_raise(tmp_path, captured, flags):
    """A typo in the method no longer silently runs the registry default."""
    with pytest.raises(ValueError, match="is not"):
        _segment(tmp_path, "--channel", "1", *flags)
    assert captured == {}


@pytest.mark.unit
@pytest.mark.parametrize("name", ["DAPI", "dapi"])
def test_channel_name_resolves_through_ch_name(tmp_path, captured, name):
    """--channel DAPI with ch1_name=DAPI sets every channel-index key to 1."""
    rc = _segment(tmp_path, "--ch1-name", "DAPI", "--channel", name)

    assert rc == 0
    params = captured["params"]
    for key in _CHANNEL_INDEX_KEYS:
        assert params[key] == "1", key
    assert "seg_channel" not in params
    assert "seg_channel_name" not in params


@pytest.mark.unit
def test_channel_name_falls_back_to_the_input_files_channel_names(tmp_path, captured, monkeypatch):
    """With no ch{i}_name rows in direct mode, the name is looked up in the file's metadata."""
    from bfs2.io import metadata_extractor

    monkeypatch.setattr(
        metadata_extractor,
        "extract_metadata",
        lambda _path, *a, **k: SimpleNamespace(
            channel_names=["Brightfield", "H2B-mNeonGreen"], voxel_size_x_um=0.1, voxel_size_z_um=0.5
        ),
    )

    rc = _bfs(
        "pipeline", "--input-path", str(tmp_path / "in.nd2"), "--stages", "segment", "--channel", "h2b-mneongreen"
    )

    assert rc == 0
    for key in _CHANNEL_INDEX_KEYS:
        assert captured["params"][key] == "1", key


@pytest.mark.unit
def test_unknown_channel_name_raises_listing_the_known_names(tmp_path, captured):
    """A name that matches nothing raises and says which names exist and to pass an index."""
    with pytest.raises(ValueError) as excinfo:
        _segment(tmp_path, "--ch0-name", "BF", "--ch1-name", "DAPI", "--channel", "GFP")
    message = str(excinfo.value)
    assert "'GFP'" in message
    assert "0=BF" in message
    assert "1=DAPI" in message
    assert "index" in message
    # The input does not exist, so the metadata fallback failed; the message says so.
    assert "Could not read channel names from" in message
    assert captured == {}


@pytest.mark.unit
def test_channel_name_read_error_does_not_print_a_presigned_urls_credentials(tmp_path, captured, monkeypatch):
    """The metadata-read failure names the input without its query string, and scrubs the exception text."""
    from bfs2.io import metadata_extractor

    secret = "X-Amz-Signature=deadbeefcafe&X-Amz-Credential=AKIASECRETKEY"
    url = f"https://bucket.s3.amazonaws.com/run/a.nd2?{secret}"

    def failing_extract(path, *_a, **_k):
        raise OSError(f"403 Forbidden for url {path} (query {secret})")

    monkeypatch.setattr(metadata_extractor, "extract_metadata", failing_extract)

    with pytest.raises(ValueError) as excinfo:
        _bfs("segment", "--input-path", url, "--output-dir", str(tmp_path / "project"), "--nogpu", "--channel", "GFP")
    message = str(excinfo.value)
    assert "deadbeef" not in message
    assert "AKIASECRETKEY" not in message
    assert "Could not read channel names from https://bucket.s3.amazonaws.com/run/a.nd2: 403 Forbidden" in message
    assert captured == {}


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["--nuclei-channel-index", "--seg-nuclei-channel-index", "--seg-input-channel-index"])
def test_explicit_nuclei_channel_beats_channel_for_every_stage(tmp_path, captured, flag):
    """Any spelling of the nuclei channel wins over --channel, and on every channel-index key.

    The batch engine segments nuclei_channel_index and tracks track_mask_channel_index
    (bfs2/cli.py), so overriding only the key a flag names left segmentation, or tracking,
    on the --channel value.
    """
    rc = _segment(tmp_path, "--ch1-name", "DAPI", "--channel", "DAPI", flag, "2")

    assert rc == 0
    for key in _CHANNEL_INDEX_KEYS:
        assert captured["params"][key] == "2", key


@pytest.mark.unit
def test_explicit_track_mask_channel_still_beats_the_nuclei_channel(tmp_path, captured):
    """Tracking follows the nuclei channel only until --track-mask-channel-index says otherwise."""
    rc = _segment(tmp_path, "--channel", "1", "--nuclei-channel-index", "2", "--track-mask-channel-index", "3")

    assert rc == 0
    assert captured["params"]["nuclei_channel_index"] == "2"
    assert captured["params"]["track_mask_channel_index"] == "3"


@pytest.mark.unit
@pytest.mark.parametrize("channel_flags", [("--channel", "1"), ()])
def test_track_mask_channel_follows_an_explicit_nuclei_channel(tmp_path, captured, channel_flags):
    """bfs track --nuclei-channel-index 2 tracks channel 2, with or without --channel."""
    rc = _bfs(
        "track",
        "--masks-dir",
        str(tmp_path / "masks"),
        "--output-dir",
        str(tmp_path / "project"),
        "--nogpu",
        *channel_flags,
        "--nuclei-channel-index",
        "2",
    )

    assert rc == 0
    assert captured["params"]["nuclei_channel_index"] == "2"
    assert captured["params"]["track_mask_channel_index"] == "2"


@pytest.mark.unit
def test_two_nuclei_channel_spellings_that_disagree_raise(tmp_path, captured):
    """Only one channel can be segmented, so two spellings naming different ones is an error."""
    with pytest.raises(ValueError, match="Conflicting nuclei channel flags"):
        _segment(tmp_path, "--nuclei-channel-index", "1", "--seg-nuclei-channel-index", "2")
    assert captured == {}


@pytest.mark.unit
def test_python_api_segment_use_3d_selects_3d_flows(tmp_path, monkeypatch):
    """BFS2CLI.segment (not routed by Fire; Python callers only) must request 3d_flows for use_3d."""
    from bfs2 import cli

    seen: dict = {}

    def fake_run_segmentation(request, progress_callback=None):
        seen["request"] = request
        return SimpleNamespace(success=True)

    monkeypatch.setattr(cli, "run_segmentation", fake_run_segmentation)
    monkeypatch.setattr(cli, "_print_result", lambda *_a, **_k: None)

    rc = cli.BFS2CLI().segment(input_path=str(tmp_path / "in.tif"), channel="C0", output_dir=str(tmp_path), use_3d=True)

    assert rc == 0
    assert seen["request"].nuclei_method == "3d_flows"
    assert seen["request"].use_3d is True
