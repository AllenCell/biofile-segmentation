"""FastAPI tests for /api/v1/catalog/* endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

pytest.importorskip("duckdb")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from bfs2.service.app import create_app  # noqa: E402


def _write_parquet_run(directory: Path, df: pd.DataFrame) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "chunk_000000.parquet"
    df.to_parquet(out, index=False)
    manifest = {
        "format": "parquet",
        "total_rows": len(df),
        "chunks": [{"columns": list(df.columns)}],
    }
    with open(directory / "_manifest.json", "w") as f:
        json.dump(manifest, f)
    return directory


@pytest.fixture
def client(monkeypatch, tmp_path):
    """TestClient with an isolated catalog directory."""
    catalog_dir = tmp_path / "cat"
    monkeypatch.setenv("BFS2_CATALOG_DIR", str(catalog_dir))
    # The catalog paths a client sends (features_path, catalog_dir) are confined
    # to the service root, so the fixture's paths have to live inside one.
    monkeypatch.setenv("BFS_SERVICE_ROOT", str(tmp_path))
    app = create_app()
    # An unauthenticated service serves loopback clients only; TestClient's
    # default peer is the non-address "testclient".
    return TestClient(app, client=("127.0.0.1", 50000)), catalog_dir


@pytest.fixture
def two_run_paths(tmp_path):
    df = pd.DataFrame({"object_id": [1, 2], "area": [10.0, 20.0]})
    a = _write_parquet_run(tmp_path / "run_a", df)
    b = _write_parquet_run(tmp_path / "run_b", df.copy())
    return a, b


def _register(client: TestClient, run_id: str, path: Path, tags: list[str] | None = None) -> dict:
    body = {"run_id": run_id, "features_path": str(path)}
    if tags is not None:
        body["tags"] = tags
    r = client.post("/api/v1/catalog/runs", json=body)
    assert r.status_code == 200, r.text
    return r.json()


class TestCatalogREST:
    def test_list_runs_when_no_runs_returns_empty_array(self, client):
        """Verifies GET /api/v1/catalog/runs returns an empty list for a fresh catalog."""
        c, _ = client
        r = c.get("/api/v1/catalog/runs")
        assert r.status_code == 200
        assert r.json() == {"runs": []}

    def test_register_then_list_and_get_returns_run_info(self, client, two_run_paths):
        """Verifies POST /catalog/runs persists the run and the GET endpoints surface it."""
        c, _ = client
        a, _ = two_run_paths
        _register(c, "run_a", a)
        r = c.get("/api/v1/catalog/runs")
        assert r.status_code == 200
        ids = [run["run_id"] for run in r.json()["runs"]]
        assert "run_a" in ids
        r = c.get("/api/v1/catalog/runs/run_a")
        assert r.status_code == 200
        body = r.json()
        assert body["info"]["run_id"] == "run_a"
        assert "summary" in body

    def test_get_run_with_unknown_id_returns_404(self, client):
        """Verifies GET /catalog/runs/{id} returns 404 for an unregistered run."""
        c, _ = client
        r = c.get("/api/v1/catalog/runs/nope")
        assert r.status_code == 404

    def test_register_run_with_missing_path_returns_404(self, client, tmp_path):
        """Verifies POST /catalog/runs returns 404 when features_path does not exist."""
        c, _ = client
        r = c.post(
            "/api/v1/catalog/runs",
            json={"run_id": "x", "features_path": str(tmp_path / "does-not-exist")},
        )
        assert r.status_code == 404

    def test_tag_and_untag_run_persists_and_filters(self, client, two_run_paths):
        """Verifies POST/DELETE on /catalog/runs/{id}/tags applies and removes tags
        and that tag-filtered listing reflects the change."""
        c, _ = client
        a, _ = two_run_paths
        _register(c, "run_a", a)
        r = c.post("/api/v1/catalog/runs/run_a/tags", json={"tags": ["cohort:hela", "ml"]})
        assert r.status_code == 200
        info = r.json()
        assert set(info["tags"]) == {"cohort:hela", "ml"}
        r = c.get("/api/v1/catalog/runs", params={"tag": "ml"})
        assert r.status_code == 200
        assert [run["run_id"] for run in r.json()["runs"]] == ["run_a"]
        r = c.request("DELETE", "/api/v1/catalog/runs/run_a/tags", json={"tags": ["ml"]})
        assert r.status_code == 200
        assert "ml" not in r.json()["tags"]

    def test_tag_run_with_unknown_id_returns_404(self, client):
        """Verifies tagging an unregistered run returns 404."""
        c, _ = client
        r = c.post("/api/v1/catalog/runs/nope/tags", json={"tags": ["t"]})
        assert r.status_code == 404

    def test_tag_run_with_invalid_tag_returns_400(self, client, two_run_paths):
        """Verifies tags failing the validator regex return 400."""
        c, _ = client
        a, _ = two_run_paths
        _register(c, "run_a", a)
        r = c.post("/api/v1/catalog/runs/run_a/tags", json={"tags": ["bad tag"]})
        assert r.status_code == 400

    def test_list_tags_returns_all_known_tags(self, client, two_run_paths):
        """Verifies GET /catalog/tags returns a tag->run_ids map of every registered tag."""
        c, _ = client
        a, b = two_run_paths
        _register(c, "run_a", a, tags=["x"])
        _register(c, "run_b", b, tags=["y"])
        r = c.get("/api/v1/catalog/tags")
        assert r.status_code == 200
        data = r.json()
        assert set(data.keys()) == {"x", "y"}

    def test_export_training_set_when_output_inside_catalog_writes_parquet(self, client, two_run_paths):
        """Verifies the training-set export writes a parquet file when output is inside the catalog dir."""
        c, catalog_dir = client
        a, b = two_run_paths
        _register(c, "run_a", a, tags=["ml"])
        _register(c, "run_b", b, tags=["ml"])
        out = catalog_dir / "training_sets" / "ml.parquet"
        r = c.post(
            "/api/v1/catalog/training-sets/export",
            json={
                "output_path": str(out),
                "tag": "ml",
                "union_mode": "by_name",
                "format": "parquet",
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["num_rows"] == 4
        assert out.exists()

    def test_export_training_set_with_outside_path_returns_403(self, client, two_run_paths, tmp_path):
        """Verifies path-traversal guard: output_path outside the catalog dir is rejected with 403."""
        c, _ = client
        a, _ = two_run_paths
        _register(c, "run_a", a, tags=["ml"])
        outside = tmp_path / "outside.parquet"
        r = c.post(
            "/api/v1/catalog/training-sets/export",
            json={"output_path": str(outside), "tag": "ml"},
        )
        assert r.status_code == 403

    def test_register_run_with_invalid_run_id_returns_400(self, client, two_run_paths):
        """Verifies POST /catalog/runs returns 400 for a run_id failing the validator regex."""
        c, _ = client
        a, _ = two_run_paths
        r = c.post(
            "/api/v1/catalog/runs",
            json={"run_id": "bad run id!", "features_path": str(a)},
        )
        assert r.status_code == 400

    def test_untag_run_with_unknown_id_returns_404(self, client):
        """Verifies DELETE /catalog/runs/{id}/tags returns 404 for an unregistered run."""
        c, _ = client
        r = c.request("DELETE", "/api/v1/catalog/runs/nope/tags", json={"tags": ["t"]})
        assert r.status_code == 404

    def test_untag_run_with_invalid_tag_returns_400(self, client, two_run_paths):
        """Verifies DELETE /catalog/runs/{id}/tags rejects invalid tag strings with 400."""
        c, _ = client
        a, _ = two_run_paths
        _register(c, "run_a", a)
        r = c.request("DELETE", "/api/v1/catalog/runs/run_a/tags", json={"tags": ["bad tag"]})
        assert r.status_code == 400

    def test_project_analytics_inside_the_service_root_still_returns_rows(self, client, tmp_path):
        """Verifies confining project_dir does not block a project inside the service root."""
        from bfs2.analytics import FeatureCatalog

        c, _ = client
        project = tmp_path / "project"
        features = _write_parquet_run(project / "features", pd.DataFrame({"object_id": [1, 2], "area": [3.0, 4.0]}))
        FeatureCatalog(project).register_run("run_a", features)

        listing = c.get("/api/v1/runs", params={"project_dir": str(project)})
        assert listing.status_code == 200, listing.text
        assert [run["run_id"] for run in listing.json()["runs"]] == ["run_a"]

        query = c.get(
            "/api/v1/runs/run_a/features",
            params={"project_dir": str(project), "columns": "object_id,area"},
        )
        assert query.status_code == 200, query.text
        assert query.json()["data"] == [{"object_id": 1, "area": 3.0}, {"object_id": 2, "area": 4.0}]

    def test_register_run_with_features_path_outside_the_service_root_returns_403(self, client, tmp_path):
        """Verifies POST /catalog/runs rejects a features_path that escapes the service root."""
        c, _ = client
        outside = _write_parquet_run(tmp_path.parent / "outside_features", pd.DataFrame({"object_id": [1]}))
        r = c.post("/api/v1/catalog/runs", json={"run_id": "outside", "features_path": str(outside)})
        assert r.status_code == 403
        assert "features_path" in r.json()["detail"]

    def test_catalog_dir_outside_the_service_root_returns_403(self, client, tmp_path):
        """Verifies an explicit catalog_dir is confined while the server-configured default is not."""
        c, _ = client
        assert c.get("/api/v1/catalog/runs").status_code == 200
        r = c.get("/api/v1/catalog/runs", params={"catalog_dir": str(tmp_path.parent / "outside_catalog")})
        assert r.status_code == 403
        assert "catalog_dir" in r.json()["detail"]

    def test_export_training_set_cannot_write_outside_via_catalog_dir(self, client, two_run_paths, tmp_path):
        """Verifies an outside catalog_dir cannot move the export guard's anchor outside the root."""
        c, _ = client
        a, _ = two_run_paths
        _register(c, "run_a", a, tags=["ml"])
        outside = tmp_path.parent / "outside_export"
        r = c.post(
            "/api/v1/catalog/training-sets/export",
            params={"catalog_dir": str(outside)},
            json={"output_path": str(outside / "leak.parquet"), "tag": "ml", "format": "parquet"},
        )
        assert r.status_code == 403
        assert not (outside / "leak.parquet").exists()

    def test_export_training_set_with_unknown_tag_returns_400(self, client):
        """Verifies export with a tag that has no runs returns 400."""
        c, catalog_dir = client
        r = c.post(
            "/api/v1/catalog/training-sets/export",
            json={
                "output_path": str(catalog_dir / "missing.parquet"),
                "tag": "missing",
            },
        )
        assert r.status_code == 400
