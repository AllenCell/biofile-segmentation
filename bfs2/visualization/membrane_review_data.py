"""Portable, atomic CSV storage for independent membrane-point annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from bfs2.utils.xp import get_array_module

xp = get_array_module("numpy")

STATES = ("unreviewed", "located", "ambiguous", "no_visible_boundary")
FIELDS = ["case_id", "stack", "depth_band", "cell_depth_um", "local_raw_cnr", "selection"]
for _condition in ("raw", "restored"):
    FIELDS += [
        f"{_condition}_{key}"
        for key in (
            "status",
            "confidence",
            "z_voxel",
            "y_voxel",
            "x_voxel",
            "z_um",
            "y_um",
            "x_um",
            "along_guide_um",
            "off_guide_um",
            "model_outline_seen",
            "updated_utc",
        )
    ]
FIELDS += ["notes"]
SHARED_FIELDS = (
    FIELDS[:6]
    + [name.replace("restored_", "shared_", 1) for name in FIELDS if name.startswith("restored_")]
    + ["notes"]
)


def point_fields(point, case):
    """ROI voxel point -> source-volume voxel/physical coordinates, without snapping."""
    point = xp.asarray(point, dtype=float)
    if point.shape != (3,) or not xp.isfinite(point).all():
        raise ValueError("A finite ZYX point is required")
    if xp.any(point < 0) or xp.any(point > xp.array(case["shape"]) - 1):
        raise ValueError("Point lies outside the image crop")
    source = point + xp.array(case["origin_voxel"])
    spacing = xp.array(case["spacing_um"])
    physical = source * spacing
    delta = (point - xp.array(case["anchor_voxel"])) * spacing
    direction = xp.array(case["direction_zyx"])
    along = float(delta @ direction)
    off = float(xp.linalg.norm(delta - along * direction))
    return dict(
        zip(
            [
                "z_voxel",
                "y_voxel",
                "x_voxel",
                "z_um",
                "y_um",
                "x_um",
                "along_guide_um",
                "off_guide_um",
            ],
            [*source, *physical, along, off],
            strict=True,
        )
    )


class ReviewTable:
    def __init__(self, path, cases, shared=False):
        self.path = Path(path)
        self.conditions = ("shared",) if shared else ("raw", "restored")
        self.fields = SHARED_FIELDS if shared else FIELDS
        self.cases = {c["case_id"]: c for c in cases}
        if len(self.cases) != len(cases):
            raise ValueError("Duplicate case IDs in manifest; use a unique ID for each guide")
        if self.path.exists():
            with self.path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if list(reader.fieldnames or []) != self.fields:
                    raise ValueError("Unexpected annotation columns; refusing to overwrite")
                self.rows = list(reader)
            if [r["case_id"] for r in self.rows] != list(self.cases):
                raise ValueError("CSV case IDs/order differ from the manifest")
        else:
            self.rows = []
            for c in cases:
                row = dict.fromkeys(self.fields, "")
                row.update({k: str(c[k]) for k in FIELDS[:6]})
                row.update({f"{condition}_status": "unreviewed" for condition in self.conditions})
                self.rows.append(row)
            self.save()
        self.disk_hash = self._hash()

    def _hash(self):
        return hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else None

    def save(self):
        if hasattr(self, "disk_hash") and self._hash() != self.disk_hash:
            raise RuntimeError("CSV changed outside this viewer. Reopen it to prevent lost edits.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            backup = self.path.with_suffix(".csv.before-review.bak")
            if not backup.exists():
                shutil.copy2(self.path, backup)
        fd, temporary = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fields)
                writer.writeheader()
                writer.writerows(self.rows)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        self.disk_hash = self._hash()

    def record(self, index, condition, status, point=None, confidence="", notes=None, exposed=False):
        if condition not in self.conditions or status not in STATES:
            raise ValueError("Unknown condition or verdict")
        if status == "located" and point is None:
            raise ValueError("Located requires a clicked membrane point")
        row = self.rows[index]
        values = point_fields(point, self.cases[row["case_id"]]) if point is not None else {}
        for key in (
            "z_voxel",
            "y_voxel",
            "x_voxel",
            "z_um",
            "y_um",
            "x_um",
            "along_guide_um",
            "off_guide_um",
        ):
            row[f"{condition}_{key}"] = f"{values[key]:.6f}" if key in values else ""
        row[f"{condition}_status"] = status
        row[f"{condition}_confidence"] = confidence
        row[f"{condition}_updated_utc"] = datetime.now(UTC).isoformat()
        if exposed:
            row[f"{condition}_model_outline_seen"] = "yes"
        if notes is not None:
            row["notes"] = notes
        self.save()

    def local_point(self, index, condition):
        row = self.rows[index]
        if not row[f"{condition}_z_voxel"]:
            return None
        return xp.array([float(row[f"{condition}_{axis}_voxel"]) for axis in "zyx"]) - xp.array(
            self.cases[row["case_id"]]["origin_voxel"]
        )


def load_manifest(path):
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    verified = {}
    for case in manifest["cases"]:
        asset = path.parent / case["asset"]
        if asset not in verified:
            verified[asset] = hashlib.sha256(asset.read_bytes()).hexdigest()
        if verified[asset] != case["asset_sha256"]:
            raise ValueError(f"Crop checksum differs: {asset}")
    return manifest
