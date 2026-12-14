"""Write a first case sheet and manifest for ``bfs review-tracks`` from one BFS tracking run.

The cases are the two things a tracking run asserts that a person can check by eye: every
division it recorded, and every track that starts after the first frame without a parent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.visualization.track_review_data import load_manifest, load_review, series

DIVISION = "division_candidate"
PARENTLESS = "new_id_without_parent"


@dataclass(frozen=True)
class ReviewCasesRequest:
    masks: Path
    image: Path
    output_dir: Path
    voxel_z_um: float
    voxel_xy_um: float
    image_pattern: str = "*_T*.tif*"
    tracker: str = "BFS"


@dataclass(frozen=True)
class ReviewCasesResult:
    manifest: Path
    cases_file: Path
    cases: int
    divisions: int
    parentless: int


def _volume(record: dict[str, Any]) -> str:
    volume = record.get("volume_um3")
    return "unknown volume" if volume is None else f"{float(volume):.1f} um3"


def review_cases(tracking_json: Path, mask_at: dict[int, Path], tracker: str = "BFS") -> list[dict[str, Any]]:
    """One row per recorded division and per track that starts late without a parent.

    A division is placed on the mother in her last frame before the daughters appear, with
    the daughters' first frame as the context frame. Rows are ordered by timepoint.
    """
    raw = json.loads(Path(tracking_json).read_text(encoding="utf-8"))
    tracks = {
        int(tid): sorted(records, key=lambda r: int(r["timepoint"]))
        for tid, records in raw["tracks"].items()
        if records
    }
    first_frame = min(mask_at)

    def case(
        kind: str,
        case_id: str,
        record: dict[str, Any],
        ids: list[int],
        question: str,
        evidence: str,
        context: int | None = None,
    ) -> dict[str, Any]:
        t = int(record["timepoint"])
        z, y, x = record["centroid"]
        return {
            "case_id": case_id,
            "tracker": tracker,
            "case_type": kind,
            "timepoint": t,
            "z": z,
            "y": y,
            "x": x,
            "track_ids": " ".join(str(i) for i in ids),
            "question": question,
            "evidence": evidence,
            "open_mask": str(mask_at[t]) if t in mask_at else "",
            # The context frame of Alt+O; blank means the frame before the case.
            "compare_with": mask_at[context].name if context is not None and context in mask_at else "",
        }

    rows: list[dict[str, Any]] = []
    for tid, records in tracks.items():
        children = sorted({int(c) for r in records for c in (r.get("children_ids") or []) if int(c) in tracks})
        if children:
            birth = min(int(tracks[c][0]["timepoint"]) for c in children)
            # A mother whose track runs on past the split is still shown where she divides.
            mother = next((r for r in reversed(records) if int(r["timepoint"]) < birth), records[0])
            daughters = ", ".join(_volume(tracks[c][0]) for c in children)
            if len(children) == 1:
                daughters = f"the only daughter recorded, {daughters}"
            else:
                daughters = f"daughters {daughters}"
            rows.append(
                case(
                    DIVISION,
                    f"T{birth}:parent{tid}:children{','.join(str(c) for c in children)}",
                    mother,
                    [tid, *children],
                    "Is this a real division with these daughters?",
                    f"mother {_volume(mother)} at T{int(mother['timepoint'])}; {daughters} at T{birth}",
                    birth,
                )
            )
        start = records[0]
        born = int(start["timepoint"])
        parent = start.get("parent_id")
        if (parent is None or int(parent) not in tracks) and born > first_frame:
            rows.append(
                case(
                    PARENTLESS,
                    f"T{born}:unlinked{tid}",
                    start,
                    [tid],
                    "Why does this track start here without a parent?",
                    f"{_volume(start)} in its first frame; the track is {len(records)} frames long",
                )
            )
    rows.sort(key=lambda r: (r["timepoint"], r["case_type"], r["case_id"]))
    return rows


def make_review_cases(request: ReviewCasesRequest) -> ReviewCasesResult:
    """Write ``cases.csv`` and ``review.json`` into ``output_dir`` and validate them as a review."""
    masks = request.masks.expanduser().resolve()
    image = request.image.expanduser().resolve()
    tracking_json = masks / "tracking_data.json"
    if not tracking_json.exists():
        raise FileNotFoundError(
            f"No tracking_data.json in {masks}. Point --masks at the folder a BFS tracking run wrote "
            "(its *_tracked.tif masks and tracking_data.json, e.g. <project>/tracked/<preprocessing>/<scene>)"
        )
    output_dir = request.output_dir.expanduser().resolve()
    cases_file, manifest = output_dir / "cases.csv", output_dir / "review.json"
    rows = review_cases(tracking_json, series(masks, "*_tracked.tif"), request.tracker)
    if not rows:
        raise ValueError(
            f"{tracking_json} records no division and no track that starts after the first frame without a parent, "
            "so there is nothing to review"
        )
    contents = {
        cases_file: pd.DataFrame(rows).to_csv(index=False),
        manifest: json.dumps(
            {
                "cases": cases_file.name,
                "voxel_z_um": request.voxel_z_um,
                "voxel_xy_um": request.voxel_xy_um,
                "image": {"path": image.as_posix(), "pattern": request.image_pattern},
                "trackers": {request.tracker: {"masks": masks.as_posix()}},
            },
            indent=2,
        )
        + "\n",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        for target, text in contents.items():
            try:
                # Exclusive creation, so a sheet is never replaced, not even by a second run started at the same moment.
                handle = open(target, "x", encoding="utf-8", newline="")
            except FileExistsError:
                raise FileExistsError(
                    f"{target} already exists and may hold review verdicts. "
                    "Choose another --output-dir, or move that file away first"
                ) from None
            with handle:
                written.append(target)
                handle.write(text)
        load_review(load_manifest(manifest))
    except Exception:
        # A sheet that does not open as a review must not be left behind looking usable. Only the
        # files this call created are removed.
        for target in written:
            target.unlink(missing_ok=True)
        raise
    kinds = [row["case_type"] for row in rows]
    return ReviewCasesResult(manifest, cases_file, len(rows), kinds.count(DIVISION), kinds.count(PARENTLESS))
