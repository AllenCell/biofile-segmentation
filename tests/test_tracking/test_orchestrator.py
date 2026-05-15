from unittest.mock import patch

from bfs2.tracking.orchestrator import _resolve_search_radius


def test_resolve_search_radius_estimates_when_auto():
    with patch("bfs2.tracking.orchestrator.estimate_search_radius", return_value=37.5) as mock_estimate:
        resolved = _resolve_search_radius("auto", ["a.tif", "b.tif"])

    assert resolved == 37.5
    mock_estimate.assert_called_once_with(["a.tif", "b.tif"], sample_size=5)


def test_resolve_search_radius_converts_numeric_strings():
    assert _resolve_search_radius("42.5", ["a.tif"]) == 42.5
