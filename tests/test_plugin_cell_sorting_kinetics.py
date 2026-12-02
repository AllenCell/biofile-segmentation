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
    _read_features,
    _segmentation_channel,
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

        df, ca, cb = _load_and_merge(cls_path, _read_features(feat_path), 0.0, "", "")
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

        df, ca, cb = _load_and_merge(cls_path, _read_features(feat_path), 0.0, "", "")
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

        df, _, _ = _load_and_merge(cls_path, _read_features(feat_path), 0.5, "A", "B")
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

        df, _, _ = _load_and_merge(cls_path, _read_features(feat_path), 0.0, "A", "B")
        assert "cz" in df.columns
        assert "cy" in df.columns
        assert "cx" in df.columns

    def test_missing_file(self, tmp_path):
        import pandas as pd

        with pytest.raises(FileNotFoundError, match="Classification file not found"):
            _load_and_merge(tmp_path / "nonexistent.csv", pd.DataFrame(), 0.0, "", "")
        with pytest.raises(FileNotFoundError, match="Features file not found"):
            _read_features(tmp_path / "also_nonexistent.csv")


# ============================================================================
# End-to-End Plugin Tests
# ============================================================================


@pytest.mark.unit
class TestCellSortingKineticsPlugin:
    def test_metadata(self):
        plugin = CellSortingKineticsPlugin()
        assert plugin.name == "Cell Sorting Kinetics"
        assert len(plugin.get_widgets()) == 19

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
        _load_and_merge(cpath, _read_features(fpath), 0, "A", "B")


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
    merged, _, _ = _load_and_merge(cpath, _read_features(fpath), 0, "A", "B")
    assert merged.attrs["coordinate_units"] == "um"
    assert merged["cz"].tolist() == [2, 4]


# ============================================================================
# Intensity class source
# ============================================================================

# Imported as a module so each test below fails on its own (AttributeError) on a tree
# without the intensity class source, rather than the whole file failing to import.
from bfs2.plugins import plugin_cell_sorting_kinetics as csk  # noqa: E402

N_PER_CLASS = 6


def _intensity_features(c1_scale: dict[int, float] | None = None, extra: list[dict] | None = None):
    """Two populations per timepoint: C0-bright objects 1-6 (A) and C1-bright objects 7-12 (B)."""
    import pandas as pd

    c1_scale = c1_scale or {}
    rows = []
    for tp in (0, 1):
        for i in range(2 * N_PER_CLASS):
            is_a = i < N_PER_CLASS
            rows.append(
                {
                    "scene_id": "S0",
                    "object_id": i + 1,
                    "timepoint": tp,
                    "gpu_int_mean_C0_nuclei": (100.0 if is_a else 40.0) + i,
                    "gpu_int_std_C0_nuclei": 3.0,
                    "gpu_int_mean_C1_nuclei": ((40.0 if is_a else 100.0) + i) * c1_scale.get(tp, 1.0),
                    "gpu_centroid_z_um": 0.0,
                    "gpu_centroid_y_um": (0.0 if is_a else 100.0) + 2.0 * i,
                    "gpu_centroid_x_um": 0.0,
                }
            )
        for j, (c0, c1) in enumerate(extra or []):
            rows.append(
                {
                    "scene_id": "S0",
                    "object_id": 100 + j,
                    "timepoint": tp,
                    "gpu_int_mean_C0_nuclei": c0,
                    "gpu_int_std_C0_nuclei": 3.0,
                    "gpu_int_mean_C1_nuclei": c1,
                    "gpu_centroid_z_um": 0.0,
                    "gpu_centroid_y_um": 500.0 + 50.0 * j,
                    "gpu_centroid_x_um": 0.0,
                }
            )
    return pd.DataFrame(rows)


def _expected_classes(features, class_a="A", class_b="B"):
    return [class_a if oid <= N_PER_CLASS else class_b for oid in features["object_id"]]


def _intensity_run_params(features_path: Path, **overrides) -> dict:
    params = {
        "class_source": "intensity",
        "classification_file": "",
        "features_file": str(features_path),
        "neighbor_distance": 5.0,
        "min_probability": 0.0,
        "n_permutations": 20,
        "class_a": "",
        "class_b": "",
        "intensity_channel_a": 0,
        "intensity_channel_b": 1,
        "intensity_margin": 0.5,
        "use_gpu": False,
        "output_mode": "CSV Only",
    }
    params.update(overrides)
    return params


@pytest.mark.unit
class TestIntensityClassSource:
    def test_classify_by_intensity_separated_populations_get_their_channel_class(self):
        features = _intensity_features()

        predictions, columns = csk._classify_by_intensity(features, 0, 1, 0.5, "A", "B")

        assert columns == ("gpu_int_mean_C0_nuclei", "gpu_int_mean_C1_nuclei")
        assert list(predictions.columns) == ["object_id", "timepoint", "predicted_class", "confidence"]
        assert predictions["predicted_class"].tolist() == _expected_classes(features)
        assert predictions["confidence"].between(0.6, 1.0).all()

    def test_classify_by_intensity_mixed_and_ambiguous_objects_are_uncertain(self):
        # bright in both, dim in both, 1.25x preference (inside the 1.5x margin), no signal, missing value
        extra = [(100.0, 100.0), (40.0, 40.0), (105.0, 84.0), (0.0, 0.0), (float("nan"), 100.0)]
        features = _intensity_features(extra=extra)

        predictions, _ = csk._classify_by_intensity(features, 0, 1, 0.5, "A", "B")

        is_extra = predictions["object_id"] >= 100
        assert predictions.loc[is_extra, "predicted_class"].eq("uncertain").all()
        assert predictions.loc[~is_extra, "predicted_class"].tolist() == _expected_classes(features[~is_extra])

    def test_classify_by_intensity_normalisation_removes_a_2x_channel_offset(self):
        plain, _ = csk._classify_by_intensity(_intensity_features(), 0, 1, 0.5, "A", "B")
        # C1 twice as bright in every frame (laser power), then only in frame 1 (changed mid-run)
        for c1_scale in ({0: 2.0, 1: 2.0}, {1: 2.0}):
            features = _intensity_features(c1_scale=c1_scale)
            is_a = features["object_id"] <= N_PER_CLASS
            # The raw A/B ratio of a scaled frame's A objects is inside the 1.5x margin: a rule
            # without normalisation would call them uncertain.
            scaled = features["timepoint"] == 1
            raw_ratio = features["gpu_int_mean_C0_nuclei"] / features["gpu_int_mean_C1_nuclei"]
            assert (raw_ratio[is_a & scaled] < 1.5).all()

            predictions, _ = csk._classify_by_intensity(features, 0, 1, 0.5, "A", "B")

            assert predictions["predicted_class"].tolist() == plain["predicted_class"].tolist()
            np.testing.assert_allclose(predictions["confidence"], plain["confidence"])

    @pytest.mark.parametrize(
        ("columns", "expected"),
        [
            (
                ["cp_Intensity_MeanIntensity_C0_nuclei", "cp_Intensity_MeanIntensity_C1_nuclei"]
                + ["gpu_int_mean_C0_nuclei", "gpu_int_mean_C1_nuclei"],
                ("gpu_int_mean_C0_nuclei", "gpu_int_mean_C1_nuclei"),
            ),
            (
                ["gpu_int_std_C0_nuclei", "gpu_int_std_C1_nuclei"]
                + ["gpu_int_median_C0_nuclei_Raw_Denoised", "gpu_int_median_C1_nuclei_Raw_Denoised"],
                ("gpu_int_median_C0_nuclei_Raw_Denoised", "gpu_int_median_C1_nuclei_Raw_Denoised"),
            ),
            (
                ["cp_Intensity_MeanIntensityEdge_C0_nuclei", "cp_Intensity_MeanIntensityEdge_C1_nuclei"]
                + ["cp_Intensity_MeanIntensity_C0_nuclei", "cp_Intensity_MeanIntensity_C1_nuclei"],
                ("cp_Intensity_MeanIntensity_C0_nuclei", "cp_Intensity_MeanIntensity_C1_nuclei"),
            ),
            (
                ["gpu_int_mean_C12_nuclei", "gpu_int_mean_C0_nuclei", "gpu_int_mean_C1_nuclei"],
                ("gpu_int_mean_C0_nuclei", "gpu_int_mean_C1_nuclei"),
            ),
        ],
    )
    def test_find_intensity_columns_prefers_a_level_statistic_shared_by_both_channels(self, columns, expected):
        assert csk._find_intensity_columns(columns, 0, 1) == expected

    def test_run_intensity_mode_needs_no_predictions_and_writes_them(self, tmp_path):
        import pandas as pd

        features_path = tmp_path / "features.parquet"
        _intensity_features().to_parquet(features_path)
        plugin = CellSortingKineticsPlugin()

        result = plugin.run(_intensity_run_params(features_path), tmp_path, {})

        assert result.success, result.error_message
        assert result.summary["class_source"] == "intensity"
        assert result.summary["intensity_columns"] == "gpu_int_mean_C0_nuclei, gpu_int_mean_C1_nuclei"
        assert (result.summary["class_A"], result.summary["class_B"]) == ("C0", "C1")
        written = result.output_paths["intensity_predictions_csv"]
        assert written == tmp_path / "plugin_output" / "cell_sorting_kinetics" / "tables" / "intensity_predictions.csv"
        predictions = pd.read_csv(written)
        assert list(predictions.columns) == ["object_id", "timepoint", "predicted_class", "confidence"]
        kinetics = pd.read_csv(result.output_paths["kinetics_csv"])
        assert kinetics["n_cells_A"].tolist() == [N_PER_CLASS, N_PER_CLASS]
        assert kinetics["n_cells_B"].tolist() == [N_PER_CLASS, N_PER_CLASS]

        # The written predictions reproduce the run through the predictions class source.
        replay = plugin.run(
            _intensity_run_params(
                features_path, class_source="predictions", classification_file=str(written), class_a="C0", class_b="C1"
            ),
            tmp_path / "replay",
            {},
        )
        assert replay.success, replay.error_message
        pd.testing.assert_frame_equal(pd.read_csv(replay.output_paths["kinetics_csv"]), kinetics)

    def test_a_blank_features_file_reads_the_projects_own_table(self, tmp_path):
        """The table is named after the chain the features stage measured; a recipe cannot ship that path."""
        import os

        import pandas as pd

        features_dir = tmp_path / "features"
        features_dir.mkdir()
        older = features_dir / "Raw_Crop_features.parquet"
        _intensity_features().iloc[:0].to_parquet(older)  # an older table for another chain
        os.utime(older, (1, 1))
        _intensity_features().to_parquet(features_dir / "FixedOffsetCorrected_Denoised_Crop_features.parquet")
        pd.DataFrame({"Parameter": ["x"], "Value": ["1"]}).to_csv(features_dir / "processing_parameters.csv")
        pd.DataFrame({"object_id": [1]}).to_csv(features_dir / "Raw_Crop_features_structure_nellie_C0.csv")
        (features_dir / "Crop_features.csv").mkdir()  # a directory named like a table is never read

        result = CellSortingKineticsPlugin().run(_intensity_run_params(Path("unused"), features_file=""), tmp_path, {})

        assert result.success, result.error_message
        kinetics = pd.read_csv(result.output_paths["kinetics_csv"])
        assert kinetics["n_cells_A"].tolist() == [N_PER_CLASS, N_PER_CLASS]

    def test_a_blank_features_file_without_a_table_says_to_run_features(self, tmp_path):
        (tmp_path / "features").mkdir()

        result = CellSortingKineticsPlugin().run(_intensity_run_params(Path("unused"), features_file=""), tmp_path, {})

        assert not result.success
        assert "run the features stage first" in result.error_message

    def test_run_reads_the_features_table_once(self, tmp_path, monkeypatch):
        """Classes and centroids come from one read, even when a features run rewrites the table mid-run."""
        import pandas as pd

        features_path = tmp_path / "features.csv"
        _intensity_features().to_csv(features_path, index=False)
        read_features = csk._read_features
        reads = []

        def read_then_rewrite(path):
            frame = read_features(path)
            reads.append(path)
            # Same object ids and timepoints, every object 1000 um from the next: read again, no cell has a neighbor.
            frame.assign(gpu_centroid_y_um=1000.0 * frame["object_id"]).to_csv(path, index=False)
            return frame

        monkeypatch.setattr(csk, "_read_features", read_then_rewrite)

        result = CellSortingKineticsPlugin().run(_intensity_run_params(features_path), tmp_path, {})

        assert len(reads) == 1
        assert result.success, result.error_message
        kinetics = pd.read_csv(result.output_paths["kinetics_csv"])
        assert (kinetics["n_edges"] > 0).all()  # the centroids of the table the classes came from

    def test_run_with_plain_centroids_needs_no_file_beside_the_table(self, tmp_path, monkeypatch):
        """Only a table without a plain centroid triplet looks up the segmentation channel next to it."""
        features_path = tmp_path / "features.csv"
        _intensity_features().to_csv(features_path, index=False)
        read_features = csk._read_features

        def read_then_remove(path):
            frame = read_features(path)
            path.unlink()  # a later run or a cleanup removes the table after this run has read it
            return frame

        monkeypatch.setattr(csk, "_read_features", read_then_remove)

        result = CellSortingKineticsPlugin().run(_intensity_run_params(features_path), tmp_path, {})

        assert result.success, result.error_message

    def test_run_intensity_mode_drops_uncertain_objects(self, tmp_path):
        import pandas as pd

        features_path = tmp_path / "features.csv"
        _intensity_features(extra=[(100.0, 100.0), (40.0, 40.0)]).to_csv(features_path, index=False)

        result = CellSortingKineticsPlugin().run(
            _intensity_run_params(features_path, class_a="EGFP", class_b="miRFP"), tmp_path, {}
        )

        assert result.success, result.error_message
        assert result.summary["n_uncertain"] == 4
        kinetics = pd.read_csv(result.output_paths["kinetics_csv"])
        assert kinetics["n_cells_total"].tolist() == [2 * N_PER_CLASS, 2 * N_PER_CLASS]
        predictions = pd.read_csv(result.output_paths["intensity_predictions_csv"])
        assert set(predictions["predicted_class"]) == {"EGFP", "miRFP", "uncertain"}

    def test_run_predictions_mode_is_unchanged_by_intensity_columns(self, tmp_path):
        import pandas as pd

        features = _intensity_features()
        features_path = tmp_path / "features.csv"
        features.to_csv(features_path, index=False)
        # Opposite of what the intensities say: the predictions CSV must win.
        predictions = features[["object_id", "timepoint"]].assign(
            predicted_class=_expected_classes(features, "B", "A"), confidence=0.9
        )
        predictions_path = tmp_path / "predictions.csv"
        predictions.to_csv(predictions_path, index=False)
        plugin = CellSortingKineticsPlugin()
        assert plugin.get_default_params()["class_source"] == "predictions"

        params = _intensity_run_params(
            features_path, classification_file=str(predictions_path), class_a="A", class_b="B"
        )
        del params["class_source"]
        result = plugin.run(params, tmp_path, {})

        assert result.success, result.error_message
        assert result.summary["class_source"] == "predictions"
        assert "intensity_predictions_csv" not in result.output_paths
        assert not (
            tmp_path / "plugin_output" / "cell_sorting_kinetics" / "tables" / "intensity_predictions.csv"
        ).exists()
        merged, _, _ = _load_and_merge(predictions_path, _read_features(features_path), 0.0, "A", "B")
        assert sorted(merged.loc[merged["predicted_class"] == "A", "object_id"].unique()) == list(range(7, 13))
        kinetics = pd.read_csv(result.output_paths["kinetics_csv"])
        assert kinetics["n_cells_A"].tolist() == [N_PER_CLASS, N_PER_CLASS]

    def test_run_intensity_mode_missing_channel_names_the_columns_found(self, tmp_path):
        features = _intensity_features().drop(columns=["gpu_int_mean_C1_nuclei"])
        features["gpu_int_mean_C3_nuclei"] = 50.0
        features_path = tmp_path / "features.csv"
        features.to_csv(features_path, index=False)

        result = CellSortingKineticsPlugin().run(_intensity_run_params(features_path), tmp_path, {})

        assert not result.success
        assert "no intensity columns for both C0 and C1" in result.error_message
        assert "Intensity columns found: gpu_int_mean_C0_nuclei, gpu_int_mean_C3_nuclei" in result.error_message
        assert not (tmp_path / "plugin_output" / "cell_sorting_kinetics" / "tables" / "sorting_kinetics.csv").exists()

    def test_find_intensity_columns_refuses_two_compartments(self):
        columns = ["gpu_int_mean_C0_nuclei", "gpu_int_mean_C1_nuclei", "gpu_int_mean_C0_cell", "gpu_int_mean_C1_cell"]

        with pytest.raises(ValueError, match="2 gpu_int_mean column pairs") as excinfo:
            csk._find_intensity_columns(columns, 0, 1)

        assert "gpu_int_mean_C0_cell / gpu_int_mean_C1_cell" in str(excinfo.value)

    def test_validate_inputs_intensity_mode_needs_only_the_features_table(self):
        plugin = CellSortingKineticsPlugin()

        assert plugin.validate_inputs({"class_source": "intensity", "features_file": "f.csv"}, {}) is None
        assert plugin.validate_inputs({"class_source": "intensity", "features_file": ""}, {}) is None  # finds its own
        assert "Classification CSV" in plugin.validate_inputs({"class_source": "predictions", "features_file": "f"}, {})
        assert "Class source must be one of" in plugin.validate_inputs(
            {"class_source": "ratio", "features_file": "f"}, {}
        )
        with pytest.raises(ValueError, match="must differ"):
            csk._classify_by_intensity(_intensity_features(), 1, 1, 0.5, "A", "B")

    def test_intensity_settings_round_trip_through_the_params_csv(self, tmp_path):
        from unittest.mock import MagicMock, patch

        from bfs2.cli import _extract_plugin_params
        from bfs2.config.params_io import load_params_csv
        from bfs2.ui.streamlit_app import params as params_mod

        plugin = CellSortingKineticsPlugin()
        rows = {
            plugin.csv_key("class_source"): "intensity",
            plugin.csv_key("intensity_channel_a"): "1",
            plugin.csv_key("intensity_channel_b"): "0",
            plugin.csv_key("intensity_margin"): "0.25",
        }
        csv_path = tmp_path / "processing_parameters.csv"
        # A GUI save keeps the plugin's own rows although the registry does not list them.
        with patch.object(params_mod, "st", MagicMock(session_state={"params": dict(rows)})):
            params_mod.save_params_csv_simple(csv_path)

        widget_params = _extract_plugin_params(plugin, load_params_csv(csv_path))

        assert widget_params["class_source"] == "intensity"
        assert widget_params["intensity_channel_a"] == 1 and isinstance(widget_params["intensity_channel_a"], int)
        assert widget_params["intensity_channel_b"] == 0
        assert widget_params["intensity_margin"] == pytest.approx(0.25)


# ============================================================================
# BFS's own features table (per-channel, per-compartment centroids)
# ============================================================================

# Column names copied from a real BFS features table (the seg-cell-sorting-plugin B5 run,
# features/features.parquet): every GPU column, and CellProfiler centre columns, which are
# not a triplet the plugin may read.
BFS_FEATURE_COLUMNS = [
    "scene_id",
    "timepoint",
    "object_id",
    "gpu_int_mean_C0_nuclei",
    "gpu_int_std_C0_nuclei",
    "gpu_int_mean_C1_nuclei",
    "gpu_int_std_C1_nuclei",
    "gpu_int_mean_C3_nuclei",
    "gpu_int_std_C3_nuclei",
    "gpu_volume_um3_C0_nuclei",
    "gpu_volume_um3_C1_nuclei",
    "gpu_volume_um3_C3_nuclei",
    "gpu_centroid_z_um_C0_nuclei",
    "gpu_centroid_z_um_C1_nuclei",
    "gpu_centroid_z_um_C3_nuclei",
    "gpu_centroid_y_um_C0_nuclei",
    "gpu_centroid_y_um_C1_nuclei",
    "gpu_centroid_y_um_C3_nuclei",
    "gpu_centroid_x_um_C0_nuclei",
    "gpu_centroid_x_um_C1_nuclei",
    "gpu_centroid_x_um_C3_nuclei",
    "gpu_bbox_zmin_um_C0_nuclei",
    "gpu_bbox_zmin_um_C1_nuclei",
    "gpu_bbox_zmin_um_C3_nuclei",
    "gpu_bbox_zmax_um_C0_nuclei",
    "gpu_bbox_zmax_um_C1_nuclei",
    "gpu_bbox_zmax_um_C3_nuclei",
    "gpu_bbox_ymin_um_C0_nuclei",
    "gpu_bbox_ymin_um_C1_nuclei",
    "gpu_bbox_ymin_um_C3_nuclei",
    "gpu_bbox_ymax_um_C0_nuclei",
    "gpu_bbox_ymax_um_C1_nuclei",
    "gpu_bbox_ymax_um_C3_nuclei",
    "gpu_bbox_xmin_um_C0_nuclei",
    "gpu_bbox_xmin_um_C1_nuclei",
    "gpu_bbox_xmin_um_C3_nuclei",
    "gpu_bbox_xmax_um_C0_nuclei",
    "gpu_bbox_xmax_um_C1_nuclei",
    "gpu_bbox_xmax_um_C3_nuclei",
    "cp_Intensity_MeanIntensity_C0_nuclei",
    "cp_Location_CenterMassIntensity_X_C0_nuclei",
    "cp_Location_CenterMassIntensity_Y_C0_nuclei",
    "cp_Location_CenterMassIntensity_Z_C0_nuclei",
    "cp_Center_X_um_C0_nuclei",
    "cp_Center_Y_um_C0_nuclei",
    "cp_Center_Z_um_C0_nuclei",
]


def _bfs_features(rename: dict[str, str] | None = None, extra: dict[str, float] | None = None):
    """Four objects per frame in the real column layout: objects 1-2 C0-bright, 3-4 C1-bright.

    Each channel's centroid sits 0.1*channel off the object's position, so the triplet used shows.
    """
    import pandas as pd

    rows = []
    for tp in (1, 2):
        for oid in range(1, 5):
            row = dict.fromkeys(BFS_FEATURE_COLUMNS, 1.0)
            row.update(scene_id="B5_S0", timepoint=tp, object_id=oid, **(extra or {}))
            row["gpu_int_mean_C0_nuclei"] = 900.0 if oid <= 2 else 100.0
            row["gpu_int_mean_C1_nuclei"] = 100.0 if oid <= 2 else 900.0
            for name in BFS_FEATURE_COLUMNS:
                if name.startswith("gpu_centroid_"):
                    channel = int(name.split("_C", 1)[1].split("_", 1)[0])
                    row[name] = 3.0 * oid + 0.1 * channel
            rows.append(row)
    return pd.DataFrame(rows).rename(columns=rename or {})


def _add_channel(features, channel: int, compartment: str = "nuclei"):
    for axis in "zyx":
        features[f"gpu_centroid_{axis}_um_C{channel}_{compartment}"] = 3.0 * features["object_id"] + 0.1 * channel
    return features


def _write_snapshot(directory: Path, **values) -> None:
    lines = ["Parameter,Value,Stage,Description"] + [f"{key},{value},io," for key, value in values.items()]
    (directory / "processing_parameters_20000101_000000.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _merge_bfs_table(tmp_path: Path, features):
    features_path = tmp_path / "features.parquet"
    features.to_parquet(features_path)
    predictions = features[["object_id", "timepoint"]].assign(
        predicted_class=["A" if oid <= 2 else "B" for oid in features["object_id"]]
    )
    predictions_path = tmp_path / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    merged, _, _ = _load_and_merge(
        predictions_path,
        _read_features(features_path),
        0.0,
        "A",
        "B",
        features_path=features_path,
    )
    return merged


def _channel_used(merged) -> float:
    offsets = (merged["cy"] - 3.0 * merged["object_id"]).round(6).unique()
    assert len(offsets) == 1
    return round(float(offsets[0]) * 10)


@pytest.mark.unit
class TestBfsFeaturesTableCentroids:
    def test_load_and_merge_reads_the_bfs_table_without_a_renamed_copy(self, tmp_path):
        merged = _merge_bfs_table(tmp_path, _bfs_features())

        assert merged.attrs["coordinate_units"] == "um"
        assert _channel_used(merged) == 0  # nothing records the segmentation channel: lowest channel
        assert len(merged) == 8

    @pytest.mark.parametrize(
        ("snapshot", "extra_channel", "expected"),
        [
            ({"nuclei_channel_index": 1}, None, 1),
            ({"nuclei_channel_index": 2}, None, 0),  # segmentation channel not measured: lowest
            (
                {
                    "nuclei_channel_index": 0,
                    "nuclei_channel_index_secondary": 1,
                    "nuclei_merge_enabled": "True",
                    "channel_count": 4,
                },
                4,
                4,  # dual nuclei: the merged channel the masks were segmented from
            ),
        ],
    )
    def test_load_and_merge_prefers_the_segmentation_channel_from_the_features_snapshot(
        self, tmp_path, snapshot, extra_channel, expected
    ):
        features = _bfs_features()
        if extra_channel is not None:
            features = _add_channel(features, extra_channel)
        _write_snapshot(tmp_path, **snapshot)

        assert _channel_used(_merge_bfs_table(tmp_path, features)) == expected

    def test_load_and_merge_prefers_the_nuclei_compartment(self, tmp_path):
        features = _add_channel(_bfs_features(), 0, "cell")
        for axis in "zyx":
            features[f"gpu_centroid_{axis}_um_C0_cell"] += 50.0

        assert _channel_used(_merge_bfs_table(tmp_path, features)) == 0

    def test_load_and_merge_refuses_two_compartments_without_nuclei(self, tmp_path):
        features = _bfs_features(rename={c: c.replace("_nuclei", "_cell") for c in BFS_FEATURE_COLUMNS})
        features = _add_channel(features, 0, "cytoplasm")

        with pytest.raises(ValueError, match=r"2 compartments or image sources \(cell, cytoplasm\)"):
            _merge_bfs_table(tmp_path, features)

    def test_load_and_merge_plain_triplet_still_wins(self, tmp_path):
        features = _bfs_features(extra={"gpu_centroid_z_um": 0.0, "gpu_centroid_y_um": 0.0, "gpu_centroid_x_um": 0.0})

        merged = _merge_bfs_table(tmp_path, features)

        assert merged.attrs["coordinate_units"] == "um"
        assert merged["cy"].eq(0.0).all()

    def test_run_intensity_mode_reads_the_bfs_table_directly(self, tmp_path):
        import pandas as pd

        features_path = tmp_path / "features" / "features.parquet"
        features_path.parent.mkdir()
        _bfs_features().to_parquet(features_path)
        _write_snapshot(features_path.parent, nuclei_channel_index=0)

        result = CellSortingKineticsPlugin().run(
            _intensity_run_params(features_path, class_a="EGFP", class_b="miRFP670nano3"), tmp_path, {}
        )

        assert result.success, result.error_message
        assert result.summary["coordinate_units"] == "um"
        kinetics = pd.read_csv(result.output_paths["kinetics_csv"])
        assert kinetics["n_cells_A"].tolist() == [2, 2]
        assert kinetics["n_cells_B"].tolist() == [2, 2]


# ============================================================================
# Review follow-ups: one-population frames, numeric-looking class names
# ============================================================================


@pytest.mark.unit
def test_classify_by_intensity_one_population_frames_keep_their_class():
    import pandas as pd

    rows = []
    # frame 0 only A (C1 exactly zero), frame 1 only B, frame 2 no signal at all
    for tp, (c0, c1) in enumerate([(100.0, 0.0), (0.0, 100.0), (0.0, 0.0)]):
        for oid in range(1, 4):
            rows.append({"object_id": oid, "timepoint": tp, "gpu_int_mean_C0_nuclei": c0, "gpu_int_mean_C1_nuclei": c1})
    # a genuinely missing value in the A-only frame stays missing
    rows.append({"object_id": 4, "timepoint": 0, "gpu_int_mean_C0_nuclei": np.nan, "gpu_int_mean_C1_nuclei": 0.0})

    predictions, _ = csk._classify_by_intensity(pd.DataFrame(rows), 0, 1, 0.5, "A", "B")

    by_frame = predictions.groupby("timepoint")["predicted_class"].agg(list).to_dict()
    assert by_frame == {
        0: ["A", "A", "A", "uncertain"],
        1: ["B", "B", "B"],
        2: ["uncertain", "uncertain", "uncertain"],
    }


@pytest.mark.unit
@pytest.mark.parametrize(("class_a", "class_b"), [("0", "1"), ("NA", "None"), ("", "")])
def test_run_intensity_mode_class_names_survive_the_predictions_csv(tmp_path, class_a, class_b):
    features_path = tmp_path / "features.csv"
    _intensity_features().to_csv(features_path, index=False)

    result = CellSortingKineticsPlugin().run(
        _intensity_run_params(features_path, class_a=class_a, class_b=class_b), tmp_path, {}
    )

    assert result.success, result.error_message
    assert (result.summary["class_A"], result.summary["class_B"]) == (class_a or "C0", class_b or "C1")


@pytest.mark.unit
def test_load_and_merge_reads_numeric_looking_predicted_classes_as_names(tmp_path):
    import pandas as pd

    pd.DataFrame({"object_id": [1, 2, 3], "timepoint": [0, 0, 0], "predicted_class": ["0", "1", "1"]}).to_csv(
        tmp_path / "predictions.csv", index=False
    )
    pd.DataFrame(
        {"object_id": [1, 2, 3], "timepoint": [0, 0, 0], "centroid_z": 0, "centroid_y": [0, 1, 2], "centroid_x": 0}
    ).to_csv(tmp_path / "features.csv", index=False)

    merged, class_a, class_b = _load_and_merge(
        tmp_path / "predictions.csv", _read_features(tmp_path / "features.csv"), 0.0, "0", "1"
    )
    _, auto_a, auto_b = _load_and_merge(
        tmp_path / "predictions.csv", _read_features(tmp_path / "features.csv"), 0.0, "", ""
    )

    assert (class_a, class_b) == ("0", "1")
    assert (auto_a, auto_b) == ("1", "0")  # auto-detected, most frequent first, still names
    assert merged["predicted_class"].tolist() == ["0", "1", "1"]


@pytest.mark.unit
def test_load_and_merge_keeps_missing_value_tokens_as_class_names_and_blank_cells_missing(tmp_path):
    import pandas as pd

    (tmp_path / "predictions.csv").write_text(
        "object_id,timepoint,predicted_class\n1,0,NA\n2,0,NA\n3,0,None\n4,0,\n5,0,\n6,0,\n", encoding="utf-8"
    )
    pd.DataFrame(
        {"object_id": range(1, 7), "timepoint": 0, "centroid_z": 0, "centroid_y": range(6), "centroid_x": 0}
    ).to_csv(tmp_path / "features.csv", index=False)

    merged, class_a, class_b = _load_and_merge(
        tmp_path / "predictions.csv", _read_features(tmp_path / "features.csv"), 0.0, "NA", "None"
    )
    _, auto_a, auto_b = _load_and_merge(
        tmp_path / "predictions.csv", _read_features(tmp_path / "features.csv"), 0.0, "", ""
    )

    assert (class_a, class_b) == ("NA", "None")
    assert (auto_a, auto_b) == ("NA", "None")  # the three blank cells are unclassified, not a class
    assert merged["predicted_class"].tolist() == ["NA", "NA", "None"]

    # a missing join key is still refused
    (tmp_path / "predictions.csv").write_text(
        "object_id,timepoint,predicted_class\nNA,0,NA\n2,0,None\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unique nonempty"):
        _load_and_merge(tmp_path / "predictions.csv", _read_features(tmp_path / "features.csv"), 0.0, "NA", "None")
