"""Regression tests for skip-check ordering in preprocessing workers.

These tests verify the contract documented after the PR fixing PR#168 / PR#171:
- Worker entry points reject relative output_dir with a clear ValueError.
- When skip_if_exists fires, none of the worker-config / tuning-guide / metadata
  logging runs — the function must return before any of that work.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Native-dep stubs (cv2 / _pylibCZIrw) are installed by the package conftest
# when the real wheels are unavailable on this interpreter.
from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff


def _finished_tiff(path) -> None:
    """Write a tiny finished TIFF stack: skip-if-exists now opens an existing output before trusting it."""
    import numpy as np
    import tifffile

    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))


@pytest.mark.unit
def test_extract_scenes_rejects_relative_output_dir(tmp_path, monkeypatch):
    """extract_scenes_to_tiff raises on a relative output_dir even if it would
    resolve to an existing directory under CWD."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="relative output_dir"):
        extract_scenes_to_tiff(
            raw_path=str(tmp_path / "sample.nd2"),
            output_dir=Path("out"),
            params={"io_workers": "4"},
        )


@pytest.mark.unit
def test_extract_scenes_skip_fires_before_worker_logs(tmp_path, caplog):
    """When outputs already exist with explicit channel list, skip fires before
    the ND2 pipeline/tuning logs would have been emitted."""
    output_dir = tmp_path / "out"
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir(parents=True)
    _finished_tiff(scene_dir / "sample_S0_C0_T0001.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        extract_scenes_to_tiff(
            raw_path=str(tmp_path / "sample.nd2"),
            output_dir=output_dir,
            # Pass explicit channel list so scenes='all' skip path can fire
            params={"io_workers": "4", "channels_to_process": "0"},
        )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Skip-if-exists triggered" in m for m in messages), messages
    # The worker-config and tuning-guide logs must not appear on the skip path.
    assert not any("ND2 extraction pipeline" in m for m in messages), messages
    assert not any("Extraction tuning guide" in m for m in messages), messages
    assert not any(m.startswith("Extracting scenes from:") for m in messages), messages


@pytest.mark.unit
def test_extract_scenes_skip_bypassed_for_all_scenes_unknown_channels(tmp_path, caplog):
    """When scenes='all' and channels_to_process is not set, the early skip is
    bypassed to avoid false-positives on partial multi-scene extractions."""
    output_dir = tmp_path / "out"
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir(parents=True)
    _finished_tiff(scene_dir / "sample_S0_C0_T0001.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        # skip_if_exists=True but channels_to_process not set — fall-through expected.
        # File does not exist so we expect a failure after the skip check.
        with pytest.raises((FileNotFoundError, OSError, ValueError, Exception)):
            extract_scenes_to_tiff(
                raw_path=str(tmp_path / "sample.nd2"),
                output_dir=output_dir,
                params={"io_workers": "4"},
            )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("bypassed" in m.lower() for m in messages), messages


@pytest.mark.unit
def test_extract_scenes_no_skip_still_logs_worker_config(tmp_path, caplog):
    """When skip is disabled and no outputs exist, the worker-config logs
    still run — confirming we hoisted the skip check without deleting setup."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    raw_path = str(tmp_path / "sample.nd2")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        # skip_if_exists=False forces fall-through past the skip block.
        # File does not actually exist, so we expect the function to fail once
        # it tries to read metadata — we only care that the worker-config logs
        # fired before that point, so suppress the inevitable failure.
        with pytest.raises((FileNotFoundError, OSError, ValueError)):
            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=output_dir,
                params={"io_workers": "4", "raw_skip_if_exists": "False"},
            )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("ND2 extraction pipeline" in m for m in messages), messages
    assert any("Extraction tuning guide" in m for m in messages), messages


@pytest.mark.unit
def test_denoise_cp3_rejects_relative_output_dir(tmp_path, monkeypatch):
    """denoise_cp3 raises ValueError on a relative output_dir."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "denoised").mkdir()
    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    from bfs2.preprocessing.denoise import denoise_cp3

    with pytest.raises(ValueError, match="relative output_dir"):
        denoise_cp3(
            raw_path=str(raw_file),
            output_dir=Path("denoised"),
            params={"denoise_method": "Dynamic Rescaling", "denoise_channels": "0"},
            cp3_env_name="cellpose3",
        )


@pytest.mark.unit
def test_denoise_cp3_skip_with_output_callback(tmp_path):
    """denoise_cp3 invokes output_callback when skip fires."""
    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    denoised_dir = tmp_path / "Denoised"
    denoised_dir.mkdir()
    _finished_tiff(denoised_dir / "test_C0_T0001.tif")

    callback_messages: list[str] = []

    from bfs2.preprocessing.denoise import denoise_cp3

    exit_code, _ = denoise_cp3(
        raw_path=str(raw_file),
        output_dir=tmp_path,
        # With a range: without one, the parallel runner checks each (channel, timepoint) itself.
        params={"denoise_channels": "0", "denoise_skip_if_exists": "True", "tp_range": "1-1"},
        cp3_env_name="cellpose3",
        output_callback=callback_messages.append,
    )

    assert exit_code == 0
    assert any("skip" in m.lower() for m in callback_messages), callback_messages


@pytest.mark.unit
def test_denoise_cp3_invalid_channel_count_falls_back_gracefully(tmp_path, monkeypatch):
    """denoise_cp3 handles a non-integer channel_count by treating it as None
    (expected_channel_count stays None) and proceeds without crashing."""
    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    import bfs2.preprocessing.denoise as denoise_mod

    captured: dict = {}

    def fake_check(output_dir, channels_spec, tp_range, *, expected_channel_count=None):
        captured["expected_channel_count"] = expected_channel_count
        return False  # don't skip

    monkeypatch.setattr(denoise_mod, "check_denoise_output_exists", fake_check)

    # Patch run_denoise_subprocess to avoid real subprocess execution
    monkeypatch.setattr(denoise_mod, "run_denoise_subprocess", lambda *a, **kw: (0, []))

    denoise_mod.denoise_cp3(
        raw_path=str(raw_file),
        output_dir=tmp_path,
        params={
            "denoise_channels": "0",
            "denoise_skip_if_exists": "True",
            "channel_count": "bad",
            "cp3_env_type": "conda",
        },
        cp3_env_name="cellpose3",
    )

    # "bad" channel_count should be caught by the except clause → expected_channel_count=None
    assert captured.get("expected_channel_count") is None


@pytest.mark.unit
def test_process_single_stage_rejects_relative_output_dir(tmp_path):
    """_process_single_stage raises ValueError on a relative output_dir."""
    import pandas as pd

    from bfs2.preprocessing.orchestrator import _process_single_stage

    row = pd.Series({"path": str(tmp_path / "test.nd2")})

    with pytest.raises(ValueError, match="relative output_dir"):
        _process_single_stage(
            row=row,
            path_col="path",
            output_dir=Path("relative/path"),
            params={},
            stage="save_raw",
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="denoise_cyto3",
        )


@pytest.mark.unit
def test_extract_scenes_skip_honors_tp_range_offset(tmp_path, caplog):
    """P16: skip-if-exists must check the requested timepoint indices.

    With tp_range='5-10' the expected outputs are T0005..T0010. Only those
    exist here, so skip MUST fire. The old code checked T0001..T0006 (range
    based on count, not start), which would NOT find T0001..T0004 and wrongly
    re-extract.
    """
    output_dir = tmp_path / "out"
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir(parents=True)
    for tp in range(5, 11):
        _finished_tiff(scene_dir / f"sample_S0_C0_T{tp:04d}.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        extract_scenes_to_tiff(
            raw_path=str(tmp_path / "sample.nd2"),
            output_dir=output_dir,
            scenes="0",
            params={"io_workers": "4", "channels_to_process": "0", "tp_range": "5-10"},
        )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Skip-if-exists triggered" in m for m in messages), messages


@pytest.mark.unit
def test_extract_scenes_skip_not_fired_when_offset_range_incomplete(tmp_path, caplog):
    """P16 counterpart: T0001..T0006 present but tp_range='5-10' wants
    T0005..T0010 — T0007..T0010 are missing so skip must NOT fire. The old
    count-based code would have checked T0001..T0006 and wrongly skipped.
    """
    output_dir = tmp_path / "out"
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir(parents=True)
    for tp in range(1, 7):
        _finished_tiff(scene_dir / f"sample_S0_C0_T{tp:04d}.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        with pytest.raises((FileNotFoundError, OSError, ValueError, Exception)):
            extract_scenes_to_tiff(
                raw_path=str(tmp_path / "sample.nd2"),
                output_dir=output_dir,
                scenes="0",
                params={"io_workers": "4", "channels_to_process": "0", "tp_range": "5-10"},
            )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Skip-if-exists NOT triggered" in m for m in messages), messages


@pytest.mark.unit
def test_extract_scenes_explicit_scene_skip_fires(tmp_path, caplog):
    """When scenes are specified explicitly and outputs exist, skip fires."""
    output_dir = tmp_path / "out"
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir(parents=True)
    _finished_tiff(scene_dir / "sample_S0_C0_T0001.tif")

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        extract_scenes_to_tiff(
            raw_path=str(tmp_path / "sample.nd2"),
            output_dir=output_dir,
            scenes="0",
            params={"io_workers": "4", "channels_to_process": "0"},
        )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Skip-if-exists triggered" in m for m in messages), messages


@pytest.mark.unit
def test_extract_scenes_explicit_scene_skip_not_fired_incomplete(tmp_path, caplog):
    """When scenes are explicit but scene dir is incomplete, skip does not fire."""
    output_dir = tmp_path / "out"
    # Create scene dir but no TIF files (incomplete)
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir(parents=True)

    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.raw_extraction"):
        with pytest.raises((FileNotFoundError, OSError, ValueError, Exception)):
            extract_scenes_to_tiff(
                raw_path=str(tmp_path / "sample.nd2"),
                output_dir=output_dir,
                scenes="0",
                params={"io_workers": "4", "channels_to_process": "0"},
            )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("Skip-if-exists NOT triggered" in m for m in messages), messages


@pytest.mark.unit
def test_denoise_cp3_second_chance_skip_via_metadata(tmp_path):
    """denoise_cp3 second-chance skip fires when file metadata reveals channel count."""
    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    # Create denoised outputs for 2 channels (check_denoise_output_exists looks in Denoised/)
    denoised_dir = tmp_path / "Denoised"
    denoised_dir.mkdir()
    _finished_tiff(denoised_dir / "test_C0_T0001.tif")
    _finished_tiff(denoised_dir / "test_C1_T0001.tif")

    callback_messages: list[str] = []

    # The count comes from extract_metadata, not BioImage: an ND2 must reach
    # RemoteND2Reader, or a file whose experiment record never finalized leaves
    # the count unresolved and the skip check silently never fires.
    from bfs2.io import metadata_extractor
    from bfs2.preprocessing.denoise import denoise_cp3

    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(
            metadata_extractor,
            "extract_metadata",
            lambda path, *a, **kw: SimpleNamespace(n_channels=2),
        )
        exit_code, _ = denoise_cp3(
            raw_path=str(raw_file),
            output_dir=tmp_path,
            # channels_spec="all" + no channel_count → first-chance skip skipped,
            # second-chance skip reads BioImage to get C=2 then checks outputs
            params={"denoise_channels": "all", "denoise_skip_if_exists": "True", "tp_range": "1-1"},
            cp3_env_name="cellpose3",
            output_callback=callback_messages.append,
        )

    assert exit_code == 0
    assert any("skip" in m.lower() for m in callback_messages), callback_messages


def _seed_scene(folder: Path, file_stem: str) -> None:
    scene = folder / f"{file_stem}_S0"
    scene.mkdir(parents=True)
    _finished_tiff(scene / f"{file_stem}_S0_C0_T0001.tif")


@pytest.mark.unit
def test_process_single_stage_z_attenuation_honors_input_source_override(tmp_path, monkeypatch):
    """Regression: standalone z_attenuation must honor zatt_input_source=br_corrected,
    not silently fall back to Raw just because black_reference isn't enabled in this run.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    raw = tmp_path / "sample.nd2"
    raw.touch()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    _seed_scene(out_dir / "Raw", "sample")
    _seed_scene(out_dir / "BROffsetCorrected", "sample")

    captured: dict = {}

    def fake_runner(*, scene_subdirs, za_output, stage, z_attenuation_model, file_params, gpu_device):
        captured["scene_subdirs"] = [str(p) for p in scene_subdirs]
        captured["za_output"] = str(za_output)

    monkeypatch.setattr(orchestrator, "_run_z_attenuation_or_passthrough", fake_runner)

    row = pd.Series({"path": str(raw)})

    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=out_dir.resolve(),
        params={"zatt_input_source": "br_corrected"},
        stage="z_attenuation",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=True,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="denoise_cyto3",
    )

    assert result == {"success": True, "stage": "z_attenuation"}
    assert any("BROffsetCorrected" in p for p in captured["scene_subdirs"]), captured
    assert not any("/Raw/" in p or "\\Raw\\" in p for p in captured["scene_subdirs"]), captured
    assert captured["za_output"].endswith("BROffsetCorrected_AttenuationCorrected")


@pytest.mark.unit
def test_process_single_stage_z_attenuation_skips_when_outputs_exist(tmp_path, monkeypatch):
    """Regression: the zatt stage must skip the whole step — including the gain-fit
    prepass — when every per-scene output already exists, mirroring the
    save_raw/black_reference orchestrator-level early-skip. Previously zatt had no
    such gate and re-ran the compute on every retry.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    raw = tmp_path / "sample.nd2"
    raw.touch()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    _seed_scene(out_dir / "BROffsetCorrected", "sample")
    # A complete zatt output already on disk -> the stage must skip entirely.
    _seed_scene(out_dir / "BROffsetCorrected_AttenuationCorrected", "sample")

    def _fail_runner(**kwargs):
        raise AssertionError("z_attenuation runner must NOT run when outputs already exist")

    monkeypatch.setattr(orchestrator, "_run_z_attenuation_or_passthrough", _fail_runner)

    row = pd.Series({"path": str(raw)})
    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=out_dir.resolve(),
        params={"zatt_skip_if_exists": "True"},
        stage="z_attenuation",
        black_reference=True,
        black_reference_mode="image",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=True,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="denoise_cyto3",
    )

    assert result == {"success": True, "stage": "z_attenuation"}


@pytest.mark.unit
def test_process_single_stage_z_attenuation_falls_back_when_override_missing(tmp_path, monkeypatch, caplog):
    """If zatt_input_source points at a non-existent folder, fall back to auto and warn."""
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    raw = tmp_path / "sample.nd2"
    raw.touch()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    _seed_scene(out_dir / "Raw", "sample")

    captured: dict = {}

    def fake_runner(*, scene_subdirs, za_output, stage, z_attenuation_model, file_params, gpu_device):
        captured["scene_subdirs"] = [str(p) for p in scene_subdirs]

    monkeypatch.setattr(orchestrator, "_run_z_attenuation_or_passthrough", fake_runner)

    row = pd.Series({"path": str(raw)})

    with caplog.at_level(logging.WARNING, logger="bfs2.preprocessing.orchestrator"):
        orchestrator._process_single_stage(
            row=row,
            path_col="path",
            output_dir=out_dir.resolve(),
            params={"zatt_input_source": "br_corrected"},
            stage="z_attenuation",
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=True,
            z_attenuation_model="exp",
            denoise=False,
            denoise_model="denoise_cyto3",
        )

    assert any("/Raw/" in p or "\\Raw\\" in p for p in captured["scene_subdirs"]), captured
    assert "falling back" in caplog.text.lower()


@pytest.mark.unit
def test_process_single_stage_denoise_honors_input_source_override(tmp_path, monkeypatch):
    """Regression: standalone denoise must honor denoise_input_source, not just upstream stage flags."""
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    raw = tmp_path / "sample.nd2"
    raw.touch()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    _seed_scene(out_dir / "Raw", "sample")
    _seed_scene(out_dir / "BROffsetCorrected_AttenuationCorrected", "sample")

    captured: dict = {}

    def fake_denoise(**kwargs):
        captured.update(kwargs)
        scene_entries = kwargs.get("scene_entries", [])
        outputs = []
        for e in scene_entries:
            out = Path(e["output_dir"])
            # Write an output file. Reporting exit code 0 while producing nothing
            # is now a stage failure, which is what the real runner would mean by
            # it; this stub is here to check the input_source override, not to
            # exercise the empty-output path.
            out.mkdir(parents=True, exist_ok=True)
            _finished_tiff(out / "denoised_T0001.tif")
            outputs.append((0, out))
        return outputs

    import bfs2.preprocessing.denoise as _dn_mod

    monkeypatch.setattr(_dn_mod, "denoise_cp3_batched", fake_denoise)

    row = pd.Series({"path": str(raw)})

    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=out_dir.resolve(),
        params={"denoise_input_source": "br_attenuationcorrected", "cp3_env_type": "conda"},
        stage="denoise",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=True,
        denoise_model="denoise_cyto3",
    )

    assert result == {"success": True, "stage": "denoise"}
    scene_entries = captured["scene_entries"]
    assert scene_entries, "denoise_cp3_batched was not called with scene_entries"
    raw_paths = [e["raw_path"] for e in scene_entries]
    assert any("BROffsetCorrected_AttenuationCorrected" in p for p in raw_paths), raw_paths
    assert not any(p.rstrip("/\\").endswith("Raw") for p in raw_paths), raw_paths


@pytest.mark.unit
def test_denoise_stage_reports_failure_instead_of_success(monkeypatch, tmp_path):
    """Test that a failed denoise scene fails the stage.

    The stage logged "Denoising failed for ..." and then returned
    ``{"success": True}``, so the pipeline continued with no denoised input.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    # Two scene folders for one file stem; the denoise stage discovers them from
    # the input tree, so they must exist on disk.
    src = tmp_path / "preprocessed" / "Raw"
    for scene in ("sample_S0", "sample_S1"):
        (src / scene).mkdir(parents=True)
        _finished_tiff(src / scene / "sample_C0_T0001.tif")

    def fake_denoise(**kwargs):
        # Non-zero exit for every scene, mirroring a failed CP3 subprocess.
        return [(1, Path(e["output_dir"])) for e in kwargs.get("scene_entries", [])]

    # Imported function-locally (`from .denoise import denoise_cp3_batched`), so
    # the source module is the patch target.
    import bfs2.preprocessing.denoise as _dn_mod

    monkeypatch.setattr(_dn_mod, "denoise_cp3_batched", fake_denoise)

    row = pd.Series({"path": str(tmp_path / "sample.nd2"), "scene_index": 0})
    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=tmp_path / "preprocessed",
        params={"denoise_skip_if_exists": "False", "channel_count": "1"},
        stage="denoise",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=True,
        denoise_model="denoise_cyto3",
    )

    # The point of the fix: a non-zero denoise exit must NOT report success.
    assert result["success"] is False, f"nonzero denoise exit reported success: {result}"
    assert "sample_S0" in result["error"]


@pytest.mark.unit
def test_denoise_failure_names_the_scene_that_failed_when_results_are_reordered(monkeypatch, tmp_path):
    """Test that a reordered result names its own scene, not the positional one.

    ``denoise_cp3_batched`` appends skipped scenes before processed ones, so
    ``results`` and ``scene_subdirs`` are the same length but in different
    orders whenever a run is partially cached — zipping them made every error
    name the wrong scene.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    src = tmp_path / "preprocessed" / "Raw"
    for scene in ("sample_S0", "sample_S1"):
        (src / scene).mkdir(parents=True)
        _finished_tiff(src / scene / "sample_C0_T0001.tif")

    captured: dict = {}

    def fake_denoise(**kwargs):
        entries = kwargs["scene_entries"]
        captured["entries"] = entries
        outputs = []
        for i, entry in enumerate(entries):
            out = Path(entry["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            # Only the LAST scene the orchestrator asked for fails.
            if i == len(entries) - 1:
                outputs.append((1, out))
            else:
                _finished_tiff(out / "denoised_T0001.tif")
                outputs.append((0, out))
        # The real batched runner returns skipped scenes before processed ones,
        # so the result order does not match the requested order.
        return list(reversed(outputs))

    import bfs2.preprocessing.denoise as _dn_mod

    monkeypatch.setattr(_dn_mod, "denoise_cp3_batched", fake_denoise)

    # No scene_index/scenes column: both discovered scenes get batched.
    row = pd.Series({"path": str(tmp_path / "sample.nd2")})
    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=tmp_path / "preprocessed",
        params={"denoise_skip_if_exists": "False", "channel_count": "1"},
        stage="denoise",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=True,
        denoise_model="denoise_cyto3",
    )

    entries = captured["entries"]
    assert len(entries) == 2, f"expected both scenes to be batched, got {entries}"
    failed_scene = Path(entries[-1]["output_dir"]).name
    passing_scene = Path(entries[0]["output_dir"]).name

    assert result["success"] is False, f"a failed scene reported success: {result}"
    assert failed_scene in result["error"], f"error names the wrong scene: {result['error']}"
    assert passing_scene not in result["error"], f"error names the scene that succeeded: {result['error']}"


@pytest.mark.unit
def test_denoise_stage_fails_when_a_requested_scene_has_no_result(monkeypatch, tmp_path):
    """Test that a scene the runner never reports on fails the stage.

    Exit-code and empty-output checks only inspect the results the runner
    returned. A scene that is silently dropped between the request and the
    result produced no output at all, yet the stage reported success and the
    pipeline carried on with a missing denoised scene.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    src = tmp_path / "preprocessed" / "Raw"
    for scene in ("sample_S0", "sample_S1"):
        (src / scene).mkdir(parents=True)
        _finished_tiff(src / scene / "sample_C0_T0001.tif")

    captured: dict = {}

    def fake_denoise(**kwargs):
        entries = kwargs["scene_entries"]
        captured["entries"] = entries
        # Report only the FIRST scene; the second is dropped without a result.
        out = Path(entries[0]["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        _finished_tiff(out / "denoised_T0001.tif")
        return [(0, out)]

    import bfs2.preprocessing.denoise as _dn_mod

    monkeypatch.setattr(_dn_mod, "denoise_cp3_batched", fake_denoise)

    row = pd.Series({"path": str(tmp_path / "sample.nd2")})
    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=tmp_path / "preprocessed",
        params={"denoise_skip_if_exists": "False", "channel_count": "1"},
        stage="denoise",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=True,
        denoise_model="denoise_cyto3",
    )

    entries = captured["entries"]
    assert len(entries) == 2, f"expected both scenes to be batched, got {entries}"
    dropped_scene = Path(entries[1]["output_dir"]).name
    reported_scene = Path(entries[0]["output_dir"]).name

    assert result["success"] is False, f"a scene with no result reported success: {result}"
    assert dropped_scene in result["error"], f"error does not name the dropped scene: {result['error']}"
    assert reported_scene not in result["error"], f"error names the scene that succeeded: {result['error']}"


@pytest.mark.unit
def test_denoise_stage_fails_when_no_scene_matches(monkeypatch, tmp_path):
    """Test that finding zero scenes to denoise fails the stage.

    ``denoise_cp3_batched`` returns ``[]`` for an empty scene list, so the
    result loop recorded no failures and the stage returned success having
    denoised nothing at all.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    # The input tree exists but holds only another file's scenes, so the
    # file-stem filter selects nothing.
    src = tmp_path / "preprocessed" / "Raw"
    (src / "other_S0").mkdir(parents=True)
    _finished_tiff(src / "other_S0" / "other_C0_T0001.tif")

    def fake_denoise(**kwargs):
        assert kwargs["scene_entries"] == [], "the runner should not be called with scenes"
        return []

    import bfs2.preprocessing.denoise as _dn_mod

    monkeypatch.setattr(_dn_mod, "denoise_cp3_batched", fake_denoise)

    row = pd.Series({"path": str(tmp_path / "sample.nd2")})
    result = orchestrator._process_single_stage(
        row=row,
        path_col="path",
        output_dir=tmp_path / "preprocessed",
        params={"denoise_skip_if_exists": "False", "channel_count": "1"},
        stage="denoise",
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=True,
        denoise_model="denoise_cyto3",
    )

    assert result["success"] is False, f"denoising nothing reported success: {result}"
    assert "No scenes to denoise" in result["error"], result["error"]
