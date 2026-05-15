"""Matplotlib-based lineage tree widget with clickable nodes and SVG export.

Renders lineage trees from napari Tracks layer graph data. Nodes are
clickable to select the corresponding track in the viewer. Survives
Qt undocking (unlike vispy-based arboretum).

All Qt and matplotlib imports are deferred to avoid triggering Qt binding
resolution before napari sets up its environment.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Pure-Python graph helpers (no Qt/matplotlib dependency)
# ---------------------------------------------------------------------------


def _build_reverse_graph(graph: dict[int, list[int]]) -> tuple[list[int], dict[int, list[int]]]:
    """Build parent->children mapping and find root nodes."""
    reverse: dict[int, list[int]] = {}
    for child, parents in graph.items():
        for parent in parents if isinstance(parents, list) else [parents]:
            reverse.setdefault(parent, []).append(child)
    roots = sorted(p for p in reverse if p not in graph)
    return roots, reverse


def _find_root(graph: dict[int, list[int]], track_id: int) -> int:
    """Walk up parent links to find the root of the tree containing track_id."""
    visited: set[int] = set()
    current = track_id
    while current in graph and current not in visited:
        visited.add(current)
        parents = graph[current]
        current = parents[0] if isinstance(parents, list) else parents
    return current


def _get_all_roots(graph: dict[int, list[int]]) -> list[int]:
    """Find all root track IDs in the graph."""
    roots, _ = _build_reverse_graph(graph)
    return roots


def _collect_subtree(reverse_graph: dict[int, list[int]], root: int) -> list[int]:
    """BFS from root, return all track IDs in the subtree."""
    result: list[int] = []
    queue = [root]
    visited: set[int] = set()
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        result.append(node)
        if node in reverse_graph:
            queue.extend(sorted(reverse_graph[node]))
    return result


def layout_tree(
    graph: dict[int, list[int]],
    track_data: np.ndarray,
    root: int,
) -> tuple[dict[int, tuple[float, float, float, float]], list[tuple[int, int]]]:
    """Compute positions for nodes in a lineage tree.

    Returns
    -------
    nodes : dict[int, (x_center, t_start, t_end, generation)]
    edges : list[(parent_id, child_id)]
    """
    _, reverse_graph = _build_reverse_graph(graph)
    subtree_ids = _collect_subtree(reverse_graph, root)

    track_times: dict[int, tuple[int, int]] = {}
    for tid in subtree_ids:
        mask = track_data[:, 0].astype(int) == tid
        if np.any(mask):
            times = track_data[mask, 1]
            track_times[tid] = (int(np.min(times)), int(np.max(times)))
        else:
            track_times[tid] = (0, 0)

    x_positions: dict[int, float] = {}
    leaf_counter = [0]

    def _assign_x(node_id: int) -> float:
        children = sorted(reverse_graph.get(node_id, []))
        children_in_tree = [c for c in children if c in track_times]
        if not children_in_tree:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            x_positions[node_id] = x
            return x
        child_xs = [_assign_x(c) for c in children_in_tree]
        x = sum(child_xs) / len(child_xs)
        x_positions[node_id] = x
        return x

    _assign_x(root)

    generations: dict[int, int] = {root: 0}
    queue = [root]
    while queue:
        node = queue.pop(0)
        for child in sorted(reverse_graph.get(node, [])):
            if child in track_times and child not in generations:
                generations[child] = generations[node] + 1
                queue.append(child)

    nodes = {}
    for tid in subtree_ids:
        if tid in x_positions and tid in track_times:
            t_start, t_end = track_times[tid]
            nodes[tid] = (x_positions[tid], t_start, t_end, generations.get(tid, 0))

    edges = []
    for tid in subtree_ids:
        for child in sorted(reverse_graph.get(tid, [])):
            if child in nodes:
                edges.append((tid, child))

    return nodes, edges


def load_track_volumes(
    json_path: str,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[int, float]:
    """Load mean volume (um^3) per track from tracking_data.json.

    Parameters
    ----------
    json_path : str
        Path to tracking_data.json.
    voxel_size : tuple
        (Z, Y, X) voxel dimensions in microns.

    Returns
    -------
    volumes : dict[int, float]
        Mean volume in um^3 per track_id.
    """
    import json

    if not os.path.exists(json_path):
        return {}

    try:
        with open(json_path) as fh:
            data = json.load(fh)
    except Exception:
        return {}

    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]  # um^3 per voxel
    volumes: dict[int, float] = {}
    for tid_str, nuclei in data.get("tracks", {}).items():
        # Prefer volume_um3 if present (new format), fall back to area * voxel_vol
        vols = [n.get("volume_um3", 0) for n in nuclei if n.get("volume_um3", 0) > 0]
        if vols:
            volumes[int(tid_str)] = float(np.mean(vols))
        else:
            areas = [n.get("area", 0) for n in nuclei if n.get("area", 0) > 0]
            if areas:
                volumes[int(tid_str)] = float(np.mean(areas)) * voxel_vol

    return volumes


# ---------------------------------------------------------------------------
# SVG export (no Qt dependency)
# ---------------------------------------------------------------------------


def render_tree_svg(
    graph: dict[int, list[int]],
    track_data: np.ndarray,
    root: int,
    volumes: dict[int, float] | None = None,
    width: int = 800,
    height: int = 600,
) -> str:
    """Render a single lineage tree as an SVG string with timepoint Y axis."""
    nodes, edges = layout_tree(graph, track_data, root)
    if not nodes:
        return ""

    xs = [n[0] for n in nodes.values()]
    ts = [n[1] for n in nodes.values()] + [n[2] for n in nodes.values()]
    x_min, x_max = min(xs), max(xs)
    t_min, t_max = min(ts), max(ts)

    margin_left = 80  # Extra space for Y axis labels
    margin_right = 40
    margin_top = 40
    margin_bottom = 30
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    def _scale_x(x: float) -> float:
        if x_max == x_min:
            return margin_left + plot_w / 2
        return margin_left + (x - x_min) / (x_max - x_min) * plot_w

    def _scale_t(t: float) -> float:
        if t_max == t_min:
            return margin_top + plot_h / 2
        return margin_top + (t - t_min) / (t_max - t_min) * plot_h

    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    lines.append(f'<rect width="{width}" height="{height}" fill="white"/>')

    # Y axis: timepoint tick marks
    t_range = t_max - t_min
    if t_range > 0:
        step = max(1, int(math.ceil(t_range / 10)))
        for t_val in range(t_min, t_max + 1, step):
            sy = _scale_t(t_val)
            lines.append(
                f'<line x1="{margin_left - 5}" y1="{sy:.1f}" '
                f'x2="{margin_left}" y2="{sy:.1f}" stroke="#999" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{margin_left - 8}" y="{sy + 3:.1f}" '
                f'text-anchor="end" font-size="9" fill="#666">T{t_val}</text>'
            )
    # Y axis label
    lines.append(
        f'<text x="12" y="{margin_top + plot_h // 2}" '
        f'text-anchor="middle" font-size="11" fill="#666" '
        f'transform="rotate(-90, 12, {margin_top + plot_h // 2})">Timepoint</text>'
    )

    # Track bars with volume annotations
    small_vol_threshold = 200.0  # um^3 — flag potential over-segmentation
    for tid, (x, t_start, t_end, _gen) in nodes.items():
        sx = _scale_x(x)
        sy1 = _scale_t(t_start)
        sy2 = _scale_t(t_end)
        vol = volumes.get(tid) if volumes else None
        is_small = vol is not None and vol < small_vol_threshold
        color = "hsl(0, 80%, 50%)" if is_small else f"hsl({(tid * 37) % 360}, 70%, 45%)"
        lw = 4 if is_small else 3
        lines.append(
            f'<line x1="{sx:.1f}" y1="{sy1:.1f}" x2="{sx:.1f}" y2="{sy2:.1f}" stroke="{color}" stroke-width="{lw}"/>'
        )
        label = str(tid)
        if vol is not None:
            label += f" ({vol:.0f}µm³)"
        lines.append(f'<text x="{sx + 4:.1f}" y="{sy1 - 4:.1f}" font-size="9" fill="{color}">{label}</text>')

    # Edges
    for parent_id, child_id in edges:
        if parent_id in nodes and child_id in nodes:
            px, _, pt_end, _ = nodes[parent_id]
            cx, ct_start, _, _ = nodes[child_id]
            sx_p = _scale_x(px)
            sx_c = _scale_x(cx)
            sy_branch = _scale_t(pt_end)
            sy_child = _scale_t(ct_start)
            lines.append(
                f'<line x1="{sx_p:.1f}" y1="{sy_branch:.1f}" '
                f'x2="{sx_c:.1f}" y2="{sy_branch:.1f}" '
                f'stroke="#888" stroke-width="1" stroke-dasharray="4,2"/>'
            )
            if abs(sy_child - sy_branch) > 1:
                lines.append(
                    f'<line x1="{sx_c:.1f}" y1="{sy_branch:.1f}" '
                    f'x2="{sx_c:.1f}" y2="{sy_child:.1f}" '
                    f'stroke="#888" stroke-width="1" stroke-dasharray="4,2"/>'
                )

    # Title
    lines.append(
        f'<text x="{width // 2}" y="20" text-anchor="middle" '
        f'font-size="14" font-weight="bold">Lineage Tree #{root}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_all_trees_svg(
    graph: dict[int, list[int]],
    track_data: np.ndarray,
    tree_width: int = 400,
    tree_height: int = 500,
    volumes: dict[int, float] | None = None,
    cols: int = 4,
) -> str:
    """Render all lineage trees into a single combined SVG."""
    roots = _get_all_roots(graph)
    if not roots:
        return ""

    rows = math.ceil(len(roots) / cols)
    total_w = tree_width * min(cols, len(roots))
    total_h = tree_height * rows

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}">')
    parts.append(f'<rect width="{total_w}" height="{total_h}" fill="white"/>')

    for idx, root in enumerate(roots):
        row = idx // cols
        col = idx % cols
        ox = col * tree_width
        oy = row * tree_height
        inner = render_tree_svg(graph, track_data, root, volumes=volumes, width=tree_width, height=tree_height)
        if inner:
            # Strip outer <svg> and </svg> tags, wrap in <g transform>
            inner_body = inner.split("\n")
            # Skip first two lines (<svg> and <rect>) and last line (</svg>)
            body_lines = inner_body[2:-1]
            parts.append(f'<g transform="translate({ox},{oy})">')
            # Add per-cell background
            parts.append(f'<rect width="{tree_width}" height="{tree_height}" fill="white" stroke="#ddd"/>')
            parts.extend(body_lines)
            parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Qt Widget (lazy imports — only resolved when LineageTreeWidget() is called)
# ---------------------------------------------------------------------------


class LineageTreeWidget:
    """Factory that lazily builds a QWidget subclass on first instantiation."""

    _widget_cls = None

    def __new__(cls, state, parent=None):
        if cls._widget_cls is None:
            cls._widget_cls = _make_widget_class()
        return cls._widget_cls(state, parent)


def _make_widget_class():
    """Build and return the real QWidget subclass with deferred imports."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from qtpy.QtCore import QSize
    from qtpy.QtWidgets import (
        QFileDialog,
        QHBoxLayout,
        QMessageBox,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

    class _Impl(QWidget):
        def __init__(self, state, parent=None):
            super().__init__(parent)
            self._state = state
            self._current_root = None
            self._current_track_id = None
            self._nodes: dict[int, tuple[float, float, float, float]] = {}
            self._edges: list[tuple[int, int]] = []
            self._pick_artists = []

            # Allow resizing when floated
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

            self._fig = Figure(figsize=(5, 8), dpi=100, layout=None)
            self._fig.set_facecolor("#2b2b2b")
            self._ax = self._fig.add_subplot(111)
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._canvas.mpl_connect("pick_event", self._on_pick)

            btn_export_selected = QPushButton("Export Selected Lineage SVG")
            btn_export_selected.clicked.connect(self._export_selected_svg)
            btn_export_all = QPushButton("Export All Lineages (individual)")
            btn_export_all.clicked.connect(self._export_all_svgs)
            btn_export_combined = QPushButton("Export All Lineages (combined)")
            btn_export_combined.clicked.connect(self._export_combined_svg)

            btn_export_subtree = QPushButton("Export Subtree SVG")
            btn_export_subtree.clicked.connect(self._export_subtree_svg)

            btn_layout = QHBoxLayout()
            btn_layout.addWidget(btn_export_selected)
            btn_layout.addWidget(btn_export_subtree)
            btn_row2 = QHBoxLayout()
            btn_row2.addWidget(btn_export_all)
            btn_row2.addWidget(btn_export_combined)

            main_layout = QVBoxLayout()
            main_layout.addWidget(self._canvas, stretch=1)
            main_layout.addLayout(btn_layout)
            main_layout.addLayout(btn_row2)
            self.setLayout(main_layout)

            self._clear_plot()

        def sizeHint(self):  # noqa: N802
            return QSize(500, 800)

        def minimumSizeHint(self):  # noqa: N802
            return QSize(300, 400)

        def _clear_plot(self):
            self._ax.clear()
            self._ax.set_facecolor("#2b2b2b")
            self._ax.set_title(
                "Select a track and enable\n'Show Lineage Tree'",
                color="white",
                fontsize=10,
            )
            self._ax.tick_params(colors="white")
            for spine in self._ax.spines.values():
                spine.set_color("white")
            self._canvas.draw_idle()

        def show_tree(self, track_id: int):
            """Draw the lineage tree containing the given track."""
            graph = getattr(self._state, "original_track_graph", {}) or {}
            track_data = self._state.current_track_data
            if track_data is None or not graph:
                self._clear_plot()
                return
            root = _find_root(graph, track_id)
            self._current_root = root
            self._current_track_id = track_id
            self._nodes, self._edges = layout_tree(graph, track_data, root)

            # Load volume data from JSON
            self._volumes = {}
            mask_dir = getattr(self._state, "mask_dir", "")
            scene_id = getattr(self._state, "current_scene_id", "")
            voxel_size = getattr(self._state, "voxel_size", (1.0, 1.0, 1.0))
            if mask_dir and scene_id:
                json_path = os.path.join(mask_dir, scene_id, "tracking_data.json")
                self._volumes = load_track_volumes(json_path, voxel_size)

            self._draw(track_id)

        def _draw(self, highlight_id: int | None = None):
            ax = self._ax
            ax.clear()
            ax.set_facecolor("#2b2b2b")
            self._pick_artists = []

            if not self._nodes:
                self._clear_plot()
                return

            for tid, (x, t_start, t_end, gen) in self._nodes.items():
                color = "#ffcc00" if tid == highlight_id else f"C{gen % 10}"
                lw = 4 if tid == highlight_id else 2
                ax.plot(
                    [x, x],
                    [t_start, t_end],
                    color=color,
                    linewidth=lw,
                    solid_capstyle="round",
                )
                txt = ax.text(
                    x,
                    t_start - 1,
                    str(tid),
                    fontsize=8,
                    color=color,
                    ha="center",
                    va="bottom",
                    fontweight="bold" if tid == highlight_id else "normal",
                    picker=True,
                )
                txt._track_id = tid  # noqa: SLF001
                self._pick_artists.append(txt)

            for parent_id, child_id in self._edges:
                if parent_id in self._nodes and child_id in self._nodes:
                    px, _, pt_end, _ = self._nodes[parent_id]
                    cx, ct_start, _, _ = self._nodes[child_id]
                    ax.plot(
                        [px, cx],
                        [pt_end, pt_end],
                        color="#666666",
                        linewidth=1,
                        linestyle="--",
                    )
                    if abs(ct_start - pt_end) > 0.5:
                        ax.plot(
                            [cx, cx],
                            [pt_end, ct_start],
                            color="#666666",
                            linewidth=1,
                            linestyle="--",
                        )

            ax.set_ylabel("Timepoint", color="white", fontsize=9)
            ax.tick_params(colors="white", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#555555")
            ax.set_xticks([])
            ax.invert_yaxis()

            root = self._current_root
            title = f"Lineage #{root}"
            if highlight_id is not None and highlight_id != root:
                title += f"  (Track {highlight_id})"
            ax.set_title(title, color="white", fontsize=10)

            try:
                self._fig.tight_layout()
            except Exception:
                pass  # Suppress "axes sizes collapsed to zero" on initial empty render
            self._canvas.draw_idle()

        def _on_pick(self, event):
            """Handle click on a tree node — select track and navigate viewer."""
            tid = getattr(event.artist, "_track_id", None)
            if tid is None:
                return
            print(f"[INFO] Lineage tree: clicked track {tid}")
            state = self._state

            # Update track filter widget
            if state.track_filter_widget is not None:
                state.track_filter_widget.track_id.value = str(tid)
                state.track_filter_widget.show_selected.value = True

            # Navigate viewer to the first timepoint of this track
            self._navigate_to_track(tid)

            self._current_track_id = tid
            self._draw(highlight_id=tid)

        def _navigate_to_track(self, track_id: int):
            """Navigate napari viewer to the first timepoint of a track."""
            state = self._state
            viewer = state.viewer
            track_data = state.current_track_data
            if viewer is None or track_data is None:
                return

            mask = track_data[:, 0].astype(int) == track_id
            if not np.any(mask):
                return
            points = track_data[mask]  # [track_id, t, z, y, x]

            # Go to the first timepoint of this track
            t_first_idx = np.argmin(points[:, 1])
            _, t, z, y, x = points[t_first_idx]

            try:
                # Get voxel scale to convert to world coordinates
                # dims.set_point expects world coords; track data is in voxel coords
                voxel_size = getattr(state, "voxel_size", (1.0, 1.0, 1.0))
                z_scale, y_scale, x_scale = voxel_size

                ndisplay = viewer.dims.ndisplay
                if ndisplay == 2:
                    viewer.dims.set_point(0, int(t))  # time (scale=1)
                    viewer.dims.set_point(1, z * z_scale)  # z in world coords
                elif ndisplay == 3:
                    viewer.dims.set_point(0, int(t))

                # Highlight the mask (tracked masks use track_id as label value)
                import napari.layers

                for layer in viewer.layers:
                    if isinstance(layer, napari.layers.Labels):
                        layer.selected_label = track_id
                        break

                # Reset camera to fit the data, then it will show the current slice
                viewer.reset_view()

                print(f"[INFO] Navigated to track {track_id}: t={int(t)}, z={z:.0f}, y={y:.0f}, x={x:.0f}")
            except Exception as e:
                print(f"[DEBUG] Navigation failed: {e}")

        def _get_graph_and_data(self):
            graph = getattr(self._state, "original_track_graph", {}) or {}
            return graph, self._state.current_track_data

        def _get_volumes(self) -> dict[int, float]:
            """Load track volumes from JSON (cached from show_tree if available)."""
            if hasattr(self, "_volumes") and self._volumes:
                return self._volumes
            state = self._state
            mask_dir = getattr(state, "mask_dir", "")
            scene_id = getattr(state, "current_scene_id", "")
            voxel_size = getattr(state, "voxel_size", (1.0, 1.0, 1.0))
            if mask_dir and scene_id:
                json_path = os.path.join(mask_dir, scene_id, "tracking_data.json")
                return load_track_volumes(json_path, voxel_size)
            return {}

        def _get_default_export_dir(self) -> str:
            """Build default export path: project_root/lineage_trees/position_name."""
            state = self._state
            mask_dir = getattr(state, "mask_dir", "")
            scene_id = getattr(state, "current_scene_id", "")
            if mask_dir:
                project_root = Path(mask_dir).parent
            else:
                project_root = Path.cwd()
            export_dir = project_root / "lineage_trees"
            if scene_id:
                export_dir = export_dir / scene_id
            export_dir.mkdir(parents=True, exist_ok=True)
            return str(export_dir)

        def _export_selected_svg(self):
            """Export the full lineage tree (from root) as SVG."""
            graph, track_data = self._get_graph_and_data()
            if track_data is None or self._current_root is None:
                QMessageBox.information(
                    self,
                    "No tree",
                    "Select a track and enable 'Show Lineage Tree' first.",
                )
                return
            default_dir = self._get_default_export_dir()
            default_path = os.path.join(default_dir, f"lineage_{self._current_root}.svg")
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export Full Lineage SVG",
                default_path,
                "SVG Files (*.svg)",
            )
            if filename:
                vols = self._get_volumes()
                svg = render_tree_svg(graph, track_data, self._current_root, volumes=vols)
                Path(filename).write_text(svg, encoding="utf-8")
                print(f"[INFO] Saved full lineage SVG: {filename}")

        def _export_subtree_svg(self):
            """Export only the selected track + its descendants as SVG."""
            graph, track_data = self._get_graph_and_data()
            tid = self._current_track_id
            if track_data is None or tid is None:
                QMessageBox.information(
                    self,
                    "No track selected",
                    "Click a track node in the tree first.",
                )
                return
            default_dir = self._get_default_export_dir()
            default_path = os.path.join(default_dir, f"subtree_{tid}.svg")
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export Subtree SVG",
                default_path,
                "SVG Files (*.svg)",
            )
            if filename:
                vols = self._get_volumes()
                svg = render_tree_svg(graph, track_data, tid, volumes=vols)
                Path(filename).write_text(svg, encoding="utf-8")
                print(f"[INFO] Saved subtree SVG (root={tid}): {filename}")

        def _export_all_svgs(self):
            graph, track_data = self._get_graph_and_data()
            if track_data is None or not graph:
                QMessageBox.information(self, "No data", "Load a scene with tracking data first.")
                return
            default_dir = os.path.join(self._get_default_export_dir(), "all_individual_lineages")
            Path(default_dir).mkdir(parents=True, exist_ok=True)
            folder = QFileDialog.getExistingDirectory(
                self,
                "Select folder for individual SVG export",
                default_dir,
            )
            if not folder:
                return
            roots = _get_all_roots(graph)
            if not roots:
                QMessageBox.information(self, "No lineage", "No lineage relationships found.")
                return
            vols = self._get_volumes()
            count = 0
            for root in roots:
                svg = render_tree_svg(graph, track_data, root, volumes=vols)
                if svg:
                    path = os.path.join(folder, f"lineage_{root}.svg")
                    Path(path).write_text(svg, encoding="utf-8")
                    count += 1
            QMessageBox.information(
                self,
                "Export complete",
                f"Saved {count} individual lineage SVGs to:\n{folder}",
            )
            print(f"[INFO] Exported {count} lineage SVGs to {folder}")

        def _export_combined_svg(self):
            graph, track_data = self._get_graph_and_data()
            if track_data is None or not graph:
                QMessageBox.information(self, "No data", "Load a scene with tracking data first.")
                return
            default_dir = os.path.join(self._get_default_export_dir(), "all_combined_lineages")
            Path(default_dir).mkdir(parents=True, exist_ok=True)
            default_path = os.path.join(default_dir, "all_lineages_combined.svg")
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Export Combined Lineage SVG",
                default_path,
                "SVG Files (*.svg)",
            )
            if not filename:
                return
            roots = _get_all_roots(graph)
            if not roots:
                QMessageBox.information(self, "No lineage", "No lineage relationships found.")
                return
            vols = self._get_volumes()
            svg = render_all_trees_svg(graph, track_data, volumes=vols)
            Path(filename).write_text(svg, encoding="utf-8")
            print(f"[INFO] Saved combined lineage SVG ({len(roots)} trees): {filename}")
            QMessageBox.information(
                self,
                "Export complete",
                f"Saved {len(roots)} lineage trees to:\n{filename}",
            )

    return _Impl
