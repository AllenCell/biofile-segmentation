from pathlib import Path
from unittest.mock import patch

from bfs2.preprocessing.orchestrator import run_preprocessing_pipeline


def test_run_preprocessing_pipeline_fails_when_denoise_returns_nonzero(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "sample_C0_T0001.tif").touch()
    output_dir = tmp_path / "output"

    with patch("bfs2.preprocessing.denoise.denoise_cp3", return_value=(1, output_dir / "Raw_Denoised")):
        result = run_preprocessing_pipeline(
            input_path=input_dir,
            output_dir=output_dir,
            denoise=True,
            black_reference=False,
            z_attenuation=False,
        )

    assert result["success"] is False
    assert "Denoising failed" in result["error"]


def test_run_preprocessing_pipeline_fails_when_denoise_produces_no_tiffs(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "sample_C0_T0001.tif").touch()
    output_dir = tmp_path / "output"
    denoised_dir = output_dir / "Raw_Denoised"
    denoised_dir.mkdir(parents=True, exist_ok=True)

    with patch("bfs2.preprocessing.denoise.denoise_cp3", return_value=(0, denoised_dir)):
        result = run_preprocessing_pipeline(
            input_path=input_dir,
            output_dir=output_dir,
            denoise=True,
            black_reference=False,
            z_attenuation=False,
        )

    assert result["success"] is False
    assert "produced no TIFF outputs" in result["error"]
