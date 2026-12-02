"""Tests for the Cell Sorting Kinetics plugin.

Covers neighbor graph construction, sorting index, cluster metrics,
Moran's I, data loading, and end-to-end execution with synthetic data.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from bfs2.plugins.plugin_cell_sorting_kinetics import (
    CellSortingKineticsPlugin,
    _build_neighbor_graph,
    _compute_cluster_metrics,
    _compute_morans_i,
    _compute_sorting_index,
    _generate_figures,
    _load_and_merge,
    _plot_cell_counts,
    _plot_cluster_metrics,
    _plot_dashboard,
    _plot_morans_i,
    _plot_sorting_index,
)

# ============================================================================
# Neighbor Graph Tests
# ============================================================================


@pytest.mark.unit
class TestBuildNeighborGraph:
    def test_three_points_line(self):
        """Three points in a line: A--B--C. Only adjacent pairs are neighbors."""
        centroids = np.array(
            [[0, 0, 0], [0, 0, 10], [0, 0, 20]],
            dtype=np.float32,
        )
        adj = _build_neighbor_graph(centroids, distance_threshold=12.0, use_gpu=False)

        assert adj.shape == (3, 3)
        assert not adj[0, 0]  # no self-connection
        assert adj[0, 1]  # A-B are neighbors (dist=10)
        assert adj[1, 2]  # B-C are neighbors (dist=10)
        assert not adj[0, 2]  # A-C are NOT neighbors (dist=20)
        # Symmetric
        assert adj[1, 0]

    def test_all_connected(self):
        """Large threshold connects everything."""
        centroids = np.array(
            [[0, 0, 0], [0, 0, 5], [0, 0, 10]],
            dtype=np.float32,
        )
        adj = _build_neighbor_graph(centroids, distance_threshold=100.0, use_gpu=False)
        # All pairs connected except diagonal
        np.fill_diagonal(adj, True)
        assert adj.all()

    def test_none_connected(self):
        """Tiny threshold connects nothing."""
        centroids = np.array(
            [[0, 0, 0], [0, 0, 100]],
            dtype=np.float32,
        )
        adj = _build_neighbor_graph(centroids, distance_threshold=1.0, use_gpu=False)
        assert not adj.any()

    def test_3d_distance(self):
        """Verify 3D Euclidean distance is used."""
        # sqrt(3^2 + 4^2 + 0^2) = 5
        centroids = np.array(
            [[0, 0, 0], [0, 3, 4]],
            dtype=np.float32,
        )
        adj = _build_neighbor_graph(centroids, distance_threshold=5.1, use_gpu=False)
        assert adj[0, 1]

        adj = _build_neighbor_graph(centroids, distance_threshold=4.9, use_gpu=False)
        assert not adj[0, 1]


# ============================================================================
# Sorting Index Tests
# ============================================================================


@pytest.mark.unit
class TestComputeSortingIndex:
    def test_fully_sorted(self):
        """Two perfectly separated clusters should give S close to 1."""
        # Cluster A: cells 0-4 at positions (0,0,0)-(0,0,4)
        # Cluster B: cells 5-9 at positions (0,0,100)-(0,0,104)
        # With threshold 5: only same-type contacts exist
        centroids_a = np.array([[0, 0, i] for i in range(5)], dtype=np.float32)
        centroids_b = np.array([[0, 0, 100 + i] for i in range(5)], dtype=np.float32)
        centroids = np.vstack([centroids_a, centroids_b])
        labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)

        adj = _build_neighbor_graph(centroids, distance_threshold=2.0, use_gpu=False)
        si = _compute_sorting_index(adj, labels, n_permutations=200, use_gpu=False)

        # H_observed = 0 (no cross-type contacts), so S = 1
        assert si > 0.9, f"Expected sorting index > 0.9 for separated clusters, got {si}"

    def test_random_mixing(self):
        """Random interleaved labels should give S close to 0."""
        np.random.seed(42)
        # Grid of cells with alternating labels
        centroids = np.array(
            [[0, i, j] for i in range(5) for j in range(5)],
            dtype=np.float32,
        )
        # Random assignment of labels
        labels = np.random.randint(0, 2, size=25, dtype=np.int32)

        adj = _build_neighbor_graph(centroids, distance_threshold=1.5, use_gpu=False)
        si = _compute_sorting_index(adj, labels, n_permutations=200, use_gpu=False)

        assert si < 0.3, f"Expected sorting index < 0.3 for random mixing, got {si}"

    def test_no_edges(self):
        """No neighbor edges should return 0."""
        labels = np.array([0, 1], dtype=np.int32)
        adj = np.zeros((2, 2), dtype=bool)
        si = _compute_sorting_index(adj, labels, n_permutations=10, use_gpu=False)
        assert si == 0.0


# ============================================================================
# Cluster Metrics Tests
# ============================================================================


@pytest.mark.unit
class TestComputeClusterMetrics:
    def test_two_separate_clusters(self):
        """Two disconnected same-type groups."""
        # 6 cells: [A, A, A, B, B, B]
        # A cells connected among themselves, B cells connected among themselves
        adj = np.zeros((6, 6), dtype=bool)
        adj[0, 1] = adj[1, 0] = True
        adj[1, 2] = adj[2, 1] = True
        adj[3, 4] = adj[4, 3] = True
        adj[4, 5] = adj[5, 4] = True
        labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)

        metrics = _compute_cluster_metrics(adj, labels)

        # Each type has exactly 1 connected component containing all 3 cells
        assert metrics["n_clusters_A"] == 1
        assert metrics["n_clusters_B"] == 1
        assert metrics["largest_cluster_frac_A"] == 1.0
        assert metrics["largest_cluster_frac_B"] == 1.0
        assert metrics["mean_cluster_size_A"] == 3.0

    def test_fragmented_clusters(self):
        """Same-type cells in multiple disconnected groups."""
        # 4 A cells: two pairs with no connection between pairs
        adj = np.zeros((4, 4), dtype=bool)
        adj[0, 1] = adj[1, 0] = True  # pair 1
        adj[2, 3] = adj[3, 2] = True  # pair 2
        labels = np.array([0, 0, 0, 0], dtype=np.int32)

        metrics = _compute_cluster_metrics(adj, labels)

        assert metrics["n_clusters_A"] == 2
        assert metrics["largest_cluster_frac_A"] == 0.5
        assert metrics["mean_cluster_size_A"] == 2.0

    def test_no_cells_of_type(self):
        """If no cells of one type exist, metrics should be zero."""
        adj = np.zeros((3, 3), dtype=bool)
        adj[0, 1] = adj[1, 0] = True
        labels = np.array([0, 0, 0], dtype=np.int32)  # All type A

        metrics = _compute_cluster_metrics(adj, labels)

        assert metrics["n_clusters_B"] == 0
        assert metrics["largest_cluster_frac_B"] == 0.0


# ============================================================================
# Moran's I Tests
# ============================================================================


@pytest.mark.unit
class TestComputeMoransI:
    def test_clustered_pattern(self):
        """Spatially clustered same-type cells should give positive I."""
        # 2D grid: left half = type 0, right half = type 1
        adj = np.zeros((8, 8), dtype=bool)
        # Connect adjacent cells in a line
        for i in range(7):
            adj[i, i + 1] = adj[i + 1, i] = True

        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        I_val, z_score = _compute_morans_i(adj, labels, use_gpu=False)

        assert I_val > 0, f"Expected positive Moran's I for clustered pattern, got {I_val}"

    def test_dispersed_pattern(self):
        """Alternating labels should give negative I."""
        adj = np.zeros((8, 8), dtype=bool)
        for i in range(7):
            adj[i, i + 1] = adj[i + 1, i] = True

        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        I_val, z_score = _compute_morans_i(adj, labels, use_gpu=False)

        assert I_val < 0, f"Expected negative Moran's I for dispersed pattern, got {I_val}"

    def test_too_few_cells(self):
        """Fewer than 3 cells returns (0, 0)."""
        adj = np.array([[False, True], [True, False]])
        labels = np.array([0, 1], dtype=np.int32)
        I_val, z_score = _compute_morans_i(adj, labels, use_gpu=False)
        assert I_val == 0.0
        assert z_score == 0.0

    def test_no_edges(self):
        """No edges returns (0, 0)."""
        adj = np.zeros((5, 5), dtype=bool)
        labels = np.array([0, 1, 0, 1, 0], dtype=np.int32)
        I_val, z_score = _compute_morans_i(adj, labels, use_gpu=False)
        assert I_val == 0.0


# ============================================================================
# Data Loading Tests
# ============================================================================


@pytest.mark.unit
class TestLoadAndMerge:
    def _write_csv(self, path: Path, rows: list[dict]):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_basic_merge(self, tmp_path):
        cls_path = tmp_path / "predictions.csv"
        feat_path = tmp_path / "features.csv"

        self._write_csv(
            cls_path,
            [
                {"object_id": 1, "timepoint": 0, "predicted_class": "GFP", "confidence": 0.9},
                {"object_id": 2, "timepoint": 0, "predicted_class": "RFP", "confidence": 0.8},
                {"object_id": 3, "timepoint": 0, "predicted_class": "GFP", "confidence": 0.7},
            ],
        )
        self._write_csv(
            feat_path,
            [
                {"object_id": 1, "timepoint": 0, "centroid_z": 0, "centroid_y": 0, "centroid_x": 0},
                {"object_id": 2, "timepoint": 0, "centroid_z": 0, "centroid_y": 5, "centroid_x": 0},
                {"object_id": 3, "timepoint": 0, "centroid_z": 0, "centroid_y": 10, "centroid_x": 0},
            ],
        )

        df, ca, cb = _load_and_merge(cls_path, feat_path, 0.0, "", "")
        assert len(df) == 3
        assert ca == "GFP"  # most frequent
        assert cb == "RFP"
        assert "cx" in df.columns

    def test_auto_detect_classes(self, tmp_path):
        cls_path = tmp_path / "pred.csv"
        feat_path = tmp_path / "feat.csv"

        self._write_csv(
            cls_path,
            [
                {"object_id": i, "timepoint": 0, "predicted_class": "A" if i < 5 else "B", "confidence": 0.9}
                for i in range(10)
            ],
        )
        self._write_csv(
            feat_path,
            [
                {"object_id": i, "timepoint": 0, "gpu_centroid_z": 0, "gpu_centroid_y": i, "gpu_centroid_x": 0}
                for i in range(10)
            ],
        )

        df, ca, cb = _load_and_merge(cls_path, feat_path, 0.0, "", "")
        assert {ca, cb} == {"A", "B"}

    def test_confidence_filter(self, tmp_path):
        cls_path = tmp_path / "pred.csv"
        feat_path = tmp_path / "feat.csv"

        self._write_csv(
            cls_path,
            [
                {"object_id": 1, "timepoint": 0, "predicted_class": "A", "confidence": 0.3},
                {"object_id": 2, "timepoint": 0, "predicted_class": "A", "confidence": 0.9},
                {"object_id": 3, "timepoint": 0, "predicted_class": "B", "confidence": 0.8},
            ],
        )
        self._write_csv(
            feat_path,
            [{"object_id": i, "timepoint": 0, "centroid_z": 0, "centroid_y": i, "centroid_x": 0} for i in range(1, 4)],
        )

        df, _, _ = _load_and_merge(cls_path, feat_path, 0.5, "A", "B")
        assert len(df) == 2  # cell 1 filtered out by confidence

    def test_gpu_centroid_um_columns_preferred(self, tmp_path):
        """_um suffix centroid columns take priority over plain gpu_centroid_* columns."""
        cls_path = tmp_path / "pred.csv"
        feat_path = tmp_path / "feat.csv"

        self._write_csv(
            cls_path,
            [
                {"object_id": i, "timepoint": 0, "predicted_class": "A" if i < 3 else "B", "confidence": 0.9}
                for i in range(6)
            ],
        )
        self._write_csv(
            feat_path,
            [
                {
                    "object_id": i,
                    "timepoint": 0,
                    "gpu_centroid_z_um": float(i),
                    "gpu_centroid_y_um": float(i * 2),
                    "gpu_centroid_x_um": float(i * 3),
                }
                for i in range(6)
            ],
        )

        df, _, _ = _load_and_merge(cls_path, feat_path, 0.0, "A", "B")
        assert "cz" in df.columns
        assert "cy" in df.columns
        assert "cx" in df.columns

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _load_and_merge(
                tmp_path / "nonexistent.csv",
                tmp_path / "also_nonexistent.csv",
                0.0,
                "",
                "",
            )


# ============================================================================
# End-to-End Plugin Tests
# ============================================================================


@pytest.mark.unit
class TestCellSortingKineticsPlugin:
    def test_metadata(self):
        plugin = CellSortingKineticsPlugin()
        assert plugin.name == "Cell Sorting Kinetics"
        assert len(plugin.get_widgets()) == 15

    def test_validate_missing_files(self):
        plugin = CellSortingKineticsPlugin()
        err = plugin.validate_inputs(
            {"classification_file": "", "features_file": ""},
            {},
        )
        assert err is not None

    def test_end_to_end(self, tmp_path):
        """Full execution with synthetic sorted data."""
        # Create two sorted clusters
        cls_rows = []
        feat_rows = []

        # Cluster A: 10 GFP cells at y=0..9
        for i in range(10):
            cls_rows.append(
                {
                    "object_id": i,
                    "timepoint": 0,
                    "predicted_class": "GFP",
                    "confidence": 0.95,
                }
            )
            feat_rows.append(
                {
                    "object_id": i,
                    "timepoint": 0,
                    "centroid_z": 0,
                    "centroid_y": i * 2,
                    "centroid_x": 0,
                }
            )

        # Cluster B: 10 RFP cells at y=100..109
        for i in range(10):
            cls_rows.append(
                {
                    "object_id": 10 + i,
                    "timepoint": 0,
                    "predicted_class": "RFP",
                    "confidence": 0.90,
                }
            )
            feat_rows.append(
                {
                    "object_id": 10 + i,
                    "timepoint": 0,
                    "centroid_z": 0,
                    "centroid_y": 100 + i * 2,
                    "centroid_x": 0,
                }
            )

        cls_path = tmp_path / "predictions.csv"
        feat_path = tmp_path / "features.csv"

        with open(cls_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cls_rows[0].keys())
            writer.writeheader()
            writer.writerows(cls_rows)

        with open(feat_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=feat_rows[0].keys())
            writer.writeheader()
            writer.writerows(feat_rows)

        # Run plugin (CSV Only mode for speed)
        plugin = CellSortingKineticsPlugin()
        result = plugin.run(
            {
                "classification_file": str(cls_path),
                "features_file": str(feat_path),
                "neighbor_distance": 5.0,
                "min_probability": 0.0,
                "n_permutations": 50,
                "class_a": "GFP",
                "class_b": "RFP",
                "use_gpu": False,
                "output_mode": "CSV Only",
            },
            tmp_path,
            {},
        )

        assert result.success, f"Plugin failed: {result.error_message}"
        assert "kinetics_csv" in result.output_paths

        # Read output and verify
        out_path = result.output_paths["kinetics_csv"]
        assert out_path.exists()

        with open(out_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 1  # 1 timepoint
        row = rows[0]

        # Fully sorted: sorting index should be high
        assert float(row["sorting_index"]) > 0.8
        # Each type in one cluster
        assert int(row["n_clusters_A"]) == 1
        assert int(row["n_clusters_B"]) == 1
        # Positive Moran's I for clustered pattern
        assert float(row["morans_i"]) > 0
        # CSV Only: no figure paths
        assert len(result.output_paths) == 1

    def test_end_to_end_with_graphs(self, tmp_path):
        """Full execution with graphs enabled."""
        cls_rows = []
        feat_rows = []

        for tp in range(3):
            for i in range(5):
                cls_rows.append({"object_id": i, "timepoint": tp, "predicted_class": "GFP", "confidence": 0.9})
                feat_rows.append(
                    {"object_id": i, "timepoint": tp, "centroid_z": 0, "centroid_y": i * 2, "centroid_x": 0}
                )
            for i in range(5):
                cls_rows.append({"object_id": 5 + i, "timepoint": tp, "predicted_class": "RFP", "confidence": 0.9})
                feat_rows.append(
                    {
                        "object_id": 5 + i,
                        "timepoint": tp,
                        "centroid_z": 0,
                        "centroid_y": 100 + i * 2,
                        "centroid_x": 0,
                    }
                )

        cls_path = tmp_path / "predictions.csv"
        feat_path = tmp_path / "features.csv"
        with open(cls_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cls_rows[0].keys())
            writer.writeheader()
            writer.writerows(cls_rows)
        with open(feat_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=feat_rows[0].keys())
            writer.writeheader()
            writer.writerows(feat_rows)

        plugin = CellSortingKineticsPlugin()
        result = plugin.run(
            {
                "classification_file": str(cls_path),
                "features_file": str(feat_path),
                "neighbor_distance": 5.0,
                "min_probability": 0.0,
                "n_permutations": 20,
                "class_a": "GFP",
                "class_b": "RFP",
                "use_gpu": False,
                "output_mode": "CSV + Graphs",
                "graph_sorting_index": True,
                "graph_cluster_metrics": True,
                "graph_morans_i": True,
                "graph_cell_counts": True,
                "graph_dashboard": True,
                "figure_dpi": "72",
            },
            tmp_path,
            {},
        )

        assert result.success, f"Plugin failed: {result.error_message}"
        assert "kinetics_csv" in result.output_paths
        assert "sorting_index_plot" in result.output_paths
        assert "cluster_metrics_plot" in result.output_paths
        assert "morans_i_plot" in result.output_paths
        assert "cell_counts_plot" in result.output_paths
        assert "dashboard" in result.output_paths
        assert result.summary["figures_generated"] == 5

        # All figure files exist and are non-empty
        for key, path in result.output_paths.items():
            assert path.exists(), f"{key} not found at {path}"
            assert path.stat().st_size > 0, f"{key} is empty"


# ============================================================================
# Visualization Tests
# ============================================================================

# Shared synthetic data for plot tests
_SAMPLE_ROWS = [
    {
        "timepoint": 0,
        "n_cells_total": 20,
        "n_cells_A": 10,
        "n_cells_B": 10,
        "n_edges": 30,
        "sorting_index": 0.1,
        "largest_cluster_frac_A": 0.3,
        "largest_cluster_frac_B": 0.25,
        "n_clusters_A": 5,
        "n_clusters_B": 6,
        "mean_cluster_size_A": 2.0,
        "mean_cluster_size_B": 1.67,
        "morans_i": -0.05,
        "morans_z": 0.3,
    },
    {
        "timepoint": 1,
        "n_cells_total": 20,
        "n_cells_A": 10,
        "n_cells_B": 10,
        "n_edges": 28,
        "sorting_index": 0.45,
        "largest_cluster_frac_A": 0.6,
        "largest_cluster_frac_B": 0.5,
        "n_clusters_A": 3,
        "n_clusters_B": 4,
        "mean_cluster_size_A": 3.33,
        "mean_cluster_size_B": 2.5,
        "morans_i": 0.3,
        "morans_z": 2.1,
    },
    {
        "timepoint": 2,
        "n_cells_total": 20,
        "n_cells_A": 10,
        "n_cells_B": 10,
        "n_edges": 25,
        "sorting_index": 0.85,
        "largest_cluster_frac_A": 0.9,
        "largest_cluster_frac_B": 0.85,
        "n_clusters_A": 1,
        "n_clusters_B": 2,
        "mean_cluster_size_A": 10.0,
        "mean_cluster_size_B": 5.0,
        "morans_i": 0.7,
        "morans_z": 4.5,
    },
]


@pytest.mark.unit
class TestPlotSortingIndex:
    def test_creates_file(self, tmp_path):
        out = tmp_path / "si.png"
        _plot_sorting_index(_SAMPLE_ROWS, "GFP", "RFP", 72, out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_single_timepoint(self, tmp_path):
        out = tmp_path / "si.png"
        _plot_sorting_index(_SAMPLE_ROWS[:1], "A", "B", 72, out)
        assert out.exists()


@pytest.mark.unit
class TestPlotClusterMetrics:
    def test_creates_file(self, tmp_path):
        out = tmp_path / "cm.png"
        _plot_cluster_metrics(_SAMPLE_ROWS, "GFP", "RFP", 72, out)
        assert out.exists()
        assert out.stat().st_size > 0


@pytest.mark.unit
class TestPlotMoransI:
    def test_creates_file(self, tmp_path):
        out = tmp_path / "mi.png"
        _plot_morans_i(_SAMPLE_ROWS, "GFP", "RFP", 72, out)
        assert out.exists()
        assert out.stat().st_size > 0


@pytest.mark.unit
class TestPlotCellCounts:
    def test_creates_file(self, tmp_path):
        out = tmp_path / "cc.png"
        _plot_cell_counts(_SAMPLE_ROWS, "GFP", "RFP", 72, out)
        assert out.exists()
        assert out.stat().st_size > 0


@pytest.mark.unit
class TestPlotDashboard:
    def test_creates_file(self, tmp_path):
        out = tmp_path / "dash.png"
        _plot_dashboard(_SAMPLE_ROWS, "GFP", "RFP", 72, out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_single_timepoint(self, tmp_path):
        out = tmp_path / "dash.png"
        _plot_dashboard(_SAMPLE_ROWS[:1], "A", "B", 72, out)
        assert out.exists()


@pytest.mark.unit
class TestGenerateFigures:
    def test_all_enabled(self, tmp_path):
        enabled = {
            "sorting_index": True,
            "cluster_metrics": True,
            "morans_i": True,
            "cell_counts": True,
            "dashboard": True,
        }
        paths = _generate_figures(_SAMPLE_ROWS, "GFP", "RFP", enabled, 72, tmp_path)
        assert len(paths) == 5
        for name, path in paths.items():
            assert path.exists(), f"{name} not created"

    def test_none_enabled(self, tmp_path):
        enabled = {
            "sorting_index": False,
            "cluster_metrics": False,
            "morans_i": False,
            "cell_counts": False,
            "dashboard": False,
        }
        paths = _generate_figures(_SAMPLE_ROWS, "GFP", "RFP", enabled, 72, tmp_path)
        assert len(paths) == 0

    def test_partial_enabled(self, tmp_path):
        enabled = {
            "sorting_index": True,
            "cluster_metrics": False,
            "morans_i": False,
            "cell_counts": False,
            "dashboard": True,
        }
        paths = _generate_figures(_SAMPLE_ROWS, "GFP", "RFP", enabled, 72, tmp_path)
        assert len(paths) == 2
        assert "sorting_index_plot" in paths
        assert "dashboard" in paths


@pytest.mark.parametrize(
    "case", ["duplicate", "unmatched", "mixed_units", "nonfinite", "multiple_scenes", "wrong_scene"]
)
def test_recipe_rejects_ambiguous_sorting_inputs(tmp_path, case):
    import pandas as pd

    classification = pd.DataFrame({"object_id": [1, 2], "timepoint": [1, 1], "predicted_class": ["A", "B"]})
    features = pd.DataFrame(
        {"object_id": [1, 2], "timepoint": [1, 1], "centroid_z": [0, 0], "centroid_y": [0, 1], "centroid_x": [0, 1]}
    )
    if case == "duplicate":
        features = pd.concat([features, features.iloc[:1]])
    elif case == "unmatched":
        features.loc[1, "object_id"] = 3
    elif case == "mixed_units":
        features = features.rename(columns={"centroid_z": "gpu_centroid_z_um"})
    elif case == "nonfinite":
        features.loc[0, "centroid_z"] = np.nan
    elif case == "wrong_scene":
        classification["scene_id"] = 0
        features["scene_id"] = 1
    else:
        features["scene"] = [0, 1]
    cpath, fpath = tmp_path / "predictions.csv", tmp_path / "features.csv"
    classification.to_csv(cpath, index=False)
    features.to_csv(fpath, index=False)
    with pytest.raises(ValueError):
        _load_and_merge(cpath, fpath, 0, "A", "B")


def test_recipe_uses_complete_physical_coordinate_family(tmp_path):
    import pandas as pd

    classification = pd.DataFrame({"object_id": [1, 2], "timepoint": [1, 1], "predicted_class": ["A", "B"]})
    features = pd.DataFrame(
        {
            "object_id": [1, 2],
            "timepoint": [1, 1],
            "gpu_centroid_z_um": [2, 4],
            "gpu_centroid_y_um": [3, 5],
            "gpu_centroid_x_um": [4, 6],
            "gpu_centroid_z": [200, 400],
        }
    )
    cpath, fpath = tmp_path / "predictions.csv", tmp_path / "features.csv"
    classification.to_csv(cpath, index=False)
    features.to_csv(fpath, index=False)
    merged, _, _ = _load_and_merge(cpath, fpath, 0, "A", "B")
    assert merged.attrs["coordinate_units"] == "um"
    assert merged["cz"].tolist() == [2, 4]
