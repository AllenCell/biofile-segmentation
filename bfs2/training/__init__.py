"""
Cellpose model fine-tuning from BFS 3D masks.

Cellpose models are 2D. To fine-tune from 3D data, source (image, mask) volumes
are sliced into 2D crops across the YX, YZ and XZ planes (mirroring Cellpose's
``make_train.py --seg_masks`` utility), then ``cellpose.train.train_seg`` is run on
those crops. The resulting model is used at inference with ``do_3D=True``.

Public entry point: :func:`bfs2.api.run_training`.
"""

from __future__ import annotations

from .class_filter import ClassRule, count_classes, parse_class_rule, parse_class_rules
from .dataset import SourcePair, collect_pairs, load_volume
from .slicing import iter_plane_slices, write_training_slices

__all__ = [
    "SourcePair",
    "collect_pairs",
    "load_volume",
    "iter_plane_slices",
    "write_training_slices",
    "ClassRule",
    "parse_class_rule",
    "parse_class_rules",
    "count_classes",
]
