"""Tests for bfs2.config.voxel_sampling — the centralized resolver that hard-fails
when pixel sampling is undefined.

Removing silent defaults (0.16 µm XY / 0.5 µm Z / 3.125 anisotropy) was a
deliberate scientific-correctness move: wrong sampling silently corrupts
Cellpose anisotropy and tracking z_scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from bfs2.config.voxel_sampling import (
    resolve_anisotropy_ratio,
    resolve_track_z_scale,
    resolve_voxel_sampling,
)


@dataclass
class _FakeMetadata:
    voxel_size_x_um: float | None = None
    voxel_size_y_um: float | None = None
    voxel_size_z_um: float | None = None


@pytest.mark.unit
def test_resolve_voxel_sampling_uses_explicit_params() -> None:
    """Explicit voxel_xy_um / voxel_z_um in params win over metadata."""
    params: dict[str, Any] = {"voxel_xy_um": "0.108", "voxel_z_um": "0.270"}
    xy, z, aniso = resolve_voxel_sampling(params)
    assert xy == pytest.approx(0.108)
    assert z == pytest.approx(0.270)
    assert aniso == pytest.approx(0.270 / 0.108)


@pytest.mark.unit
def test_resolve_voxel_sampling_prefers_params_over_metadata() -> None:
    """When both params and metadata supply values, params win."""
    params = {"voxel_xy_um": "0.5", "voxel_z_um": "1.0"}
    meta = _FakeMetadata(voxel_size_x_um=0.1, voxel_size_z_um=0.3)
    xy, z, aniso = resolve_voxel_sampling(params, image_metadata=meta)
    assert xy == pytest.approx(0.5)
    assert z == pytest.approx(1.0)
    assert aniso == pytest.approx(2.0)


@pytest.mark.unit
def test_resolve_voxel_sampling_falls_back_to_metadata_when_params_missing() -> None:
    """Missing-from-params triggers metadata read."""
    meta = _FakeMetadata(voxel_size_x_um=0.16, voxel_size_z_um=0.5)
    xy, z, aniso = resolve_voxel_sampling({}, image_metadata=meta)
    assert xy == pytest.approx(0.16)
    assert z == pytest.approx(0.5)
    assert aniso == pytest.approx(0.5 / 0.16)


@pytest.mark.unit
def test_resolve_voxel_sampling_uses_anisotropy_ratio_when_voxel_z_missing() -> None:
    """anisotropy_ratio + voxel_xy_um is enough to derive voxel_z_um."""
    params = {"voxel_xy_um": "0.1", "anisotropy_ratio": "3.0"}
    xy, z, aniso = resolve_voxel_sampling(params)
    assert xy == pytest.approx(0.1)
    assert z == pytest.approx(0.3)
    assert aniso == pytest.approx(3.0)


@pytest.mark.unit
def test_resolve_voxel_sampling_raises_when_no_source_has_values() -> None:
    """No params, no metadata → loud failure with actionable message."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_voxel_sampling({})


@pytest.mark.unit
def test_resolve_voxel_sampling_raises_when_anisotropy_alone_is_provided() -> None:
    """anisotropy_ratio alone (no voxel_xy) is insufficient to derive both values."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_voxel_sampling({"anisotropy_ratio": "3.0"})


@pytest.mark.unit
def test_resolve_voxel_sampling_ignores_zero_and_empty_string_values() -> None:
    """CSV convention: '', '0', 'None' are 'missing', not 'use this value'."""
    with pytest.raises(ValueError):
        resolve_voxel_sampling({"voxel_xy_um": "", "voxel_z_um": "0", "anisotropy_ratio": "None"})


@pytest.mark.unit
def test_resolve_voxel_sampling_handles_legacy_key_aliases() -> None:
    """voxel_size_xy_um / voxel_size_z_um are accepted (used by InputParameters)."""
    xy, z, aniso = resolve_voxel_sampling({"voxel_size_xy_um": "0.108", "voxel_size_z_um": "0.270"})
    assert xy == pytest.approx(0.108)
    assert z == pytest.approx(0.270)
    assert aniso == pytest.approx(0.270 / 0.108)


@pytest.mark.unit
def test_resolve_anisotropy_ratio_returns_only_the_ratio() -> None:
    """The convenience wrapper returns z/xy only."""
    assert resolve_anisotropy_ratio({"voxel_xy_um": "0.1", "voxel_z_um": "0.3"}) == pytest.approx(3.0)


@pytest.mark.unit
def test_resolve_anisotropy_ratio_raises_on_missing_sampling() -> None:
    """Wrapper preserves the underlying hard-fail behavior."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_anisotropy_ratio({})


@pytest.mark.unit
def test_resolve_voxel_sampling_rejects_non_numeric_strings() -> None:
    """Garbage values are treated as missing, not parse-fatal."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_voxel_sampling({"voxel_xy_um": "not-a-number", "voxel_z_um": "bad"})


@pytest.mark.unit
def test_resolve_anisotropy_ratio_derives_z_scale_when_ratio_cell_blank() -> None:
    """The z_scale=1 bug: a blank anisotropy_ratio must derive z/xy from voxel
    sizes, never silently fall back to isotropic 1.0. This value is used as the
    tracking z_scale on the CLI and Streamlit track paths."""
    params = {"voxel_xy_um": "0.26", "voxel_z_um": "2", "anisotropy_ratio": ""}
    assert resolve_anisotropy_ratio(params) == pytest.approx(2 / 0.26)


@pytest.mark.unit
def test_resolve_anisotropy_ratio_raises_rather_than_defaulting_to_one() -> None:
    """Undefined sampling must raise (loud, actionable), not return z_scale=1 —
    z_scale always requires a correct anisotropy ratio."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_anisotropy_ratio({"track_anisotropy": "TRUE"})


@pytest.mark.unit
def test_resolve_track_z_scale_honors_explicit_ratio_without_voxels() -> None:
    """An explicit anisotropy_ratio (a ratio alone) is enough for tracking z_scale
    even when absolute voxel sizes are absent — it is a deliberate value, not a
    silent default."""
    assert resolve_track_z_scale({"anisotropy_ratio": "1.0"}) == pytest.approx(1.0)
    assert resolve_track_z_scale({"anisotropy_ratio": "7.5"}) == pytest.approx(7.5)


@pytest.mark.unit
def test_resolve_track_z_scale_derives_from_voxels_when_ratio_blank() -> None:
    params = {"voxel_xy_um": "0.26", "voxel_z_um": "2", "anisotropy_ratio": ""}
    assert resolve_track_z_scale(params) == pytest.approx(2 / 0.26)


@pytest.mark.unit
def test_resolve_track_z_scale_raises_when_nothing_defined() -> None:
    """No explicit ratio and no voxel sampling -> raise, never a silent 1.0."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_track_z_scale({"track_anisotropy": "TRUE"})


@pytest.mark.unit
def test_resolve_track_z_scale_voxel_derived_wins_over_explicit_ratio() -> None:
    """Voxel-first precedence (same as segmentation): when both voxel sizes and
    an explicit ratio are present, voxel-derived wins so tracking and
    segmentation never disagree on Z anisotropy."""
    params = {"anisotropy_ratio": "5.0", "voxel_xy_um": "0.26", "voxel_z_um": "2"}
    assert resolve_track_z_scale(params) == pytest.approx(2 / 0.26)


@pytest.mark.unit
def test_resolve_track_z_scale_rejects_non_finite_explicit_ratio() -> None:
    """A non-finite explicit ratio (inf/nan) is ignored: derive from voxels, or
    raise when no voxels are defined — never a non-finite z_scale."""
    assert resolve_track_z_scale(
        {"anisotropy_ratio": "inf", "voxel_xy_um": "0.26", "voxel_z_um": "2"}
    ) == pytest.approx(2 / 0.26)
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_track_z_scale({"anisotropy_ratio": "inf"})


@pytest.mark.unit
def test_resolve_track_z_scale_rejects_malformed_explicit_ratio() -> None:
    """A non-numeric explicit ratio can't be honored: with no voxel sampling to
    fall back on, resolution raises rather than silently defaulting."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_track_z_scale({"anisotropy_ratio": "not-a-number"})


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "Infinity", "-inf", float("nan"), float("inf")])
def test_resolve_voxel_sampling_rejects_non_finite_voxel_sizes(bad: Any) -> None:
    """nan/inf is 'missing', never a calibration: NaN defeats the ``<= 0`` guard
    and inf yields a 0.0/NaN anisotropy_ratio, either of which would reach
    Cellpose anisotropy and the tracking z_scale unnoticed."""
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_voxel_sampling({"voxel_xy_um": bad, "voxel_z_um": "1.0"})
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_voxel_sampling({"voxel_xy_um": "0.5", "voxel_z_um": bad, "anisotropy_ratio": bad})


@pytest.mark.unit
def test_resolve_voxel_sampling_rejects_non_finite_metadata_voxel_sizes() -> None:
    """The metadata fallback is coerced the same way — an inf/NaN PhysicalSize
    must not become the calibration."""
    meta = _FakeMetadata(voxel_size_x_um=float("inf"), voxel_size_z_um=float("nan"))
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        resolve_voxel_sampling({}, image_metadata=meta)


@pytest.mark.unit
def test_missing_voxel_help_names_non_finite_values_as_undefined() -> None:
    """The message must tell a user whose CSV holds 'inf' what to replace."""
    with pytest.raises(ValueError, match=r"non-finite \(nan/inf\)"):
        resolve_voxel_sampling({"voxel_xy_um": "inf", "voxel_z_um": "inf"})


@pytest.mark.unit
@pytest.mark.parametrize("resolver", ["resolve_anisotropy_ratio", "resolve_track_z_scale"])
def test_a_single_plane_input_needs_no_z_step(resolver):
    """A 2-D image has no Z step and no Z neighbours, so its ratio cannot matter: 1.0."""
    import bfs2.config.voxel_sampling as vs

    params = {"voxel_xy_um": "0.65", "voxel_z_um": "", "anisotropy_ratio": ""}
    assert getattr(vs, resolver)(params, n_planes=1) == 1.0
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        getattr(vs, resolver)(params, n_planes=12)
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        getattr(vs, resolver)(params)


@pytest.mark.unit
def test_a_single_plane_input_still_uses_a_known_ratio():
    from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

    assert resolve_anisotropy_ratio({"voxel_xy_um": "0.5", "voxel_z_um": "2.0"}, n_planes=1) == 4.0
