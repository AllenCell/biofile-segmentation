"""Native-pixel membrane CNR and geometry for shared 360-degree human review.

Radial guides are navigation aids, not segmentation truth or surface normals.
CNR is a development measurement. Never use it to select the expected trend.
"""

from scipy.ndimage import distance_transform_edt, map_coordinates

from bfs2.utils.xp import get_array_module

xp = get_array_module("numpy")


def perimeter_cases(case, reference, n_angles=24):
    """One independent CSV row per ray. Keep all rays, including multiple exits."""
    if n_angles < 4:
        raise ValueError("At least four guides are required")
    mask = reference == case["gt_label"]
    old_z = round(case["anchor_voxel"][0])
    planes = xp.flatnonzero(mask.any(axis=(1, 2)))
    if not len(planes):
        raise ValueError(f"Reference label absent: {case['case_id']}")
    # Do not put rays around an absent object. Record every plane change explicitly.
    areas = mask.sum(axis=(1, 2))
    if not areas[old_z]:
        planes = xp.flatnonzero(areas >= 0.5 * areas.max())
    z = int(planes[xp.argmin(abs(planes - old_z))])
    plane = mask[z]
    distance = distance_transform_edt(plane, sampling=case["spacing_um"][1:])
    y, x = xp.unravel_index(distance.argmax(), distance.shape)
    centre = xp.array([z, y, x], dtype=float)
    spacing = xp.array(case["spacing_um"])
    rows = []
    for angle in xp.linspace(0, 360, n_angles, endpoint=False):
        direction = xp.array([0, xp.sin(xp.deg2rad(angle)), xp.cos(xp.deg2rad(angle))])
        maximum = min(
            ((xp.array(case["shape"])[i] - 1 - centre[i]) if d > 0 else -centre[i]) * spacing[i] / d
            for i, d in enumerate(direction)
            if abs(d) > 1e-9
        )
        t = xp.arange(0, maximum, spacing[2] / 2)
        coords = centre[:, None] + direction[:, None] * t / spacing[:, None]
        values = map_coordinates(mask.astype(xp.uint8), coords, order=0).astype(bool)
        exits = xp.flatnonzero(values[:-1] & ~values[1:])
        radius = float(t[exits[0]] + spacing[2] / 4) if len(exits) else maximum
        c = dict(case)
        c.update(
            case_id=f"{case['case_id']}_A{int(angle):03}",
            plane_id=case["case_id"],
            angle_deg=float(angle),
            centre_voxel=centre.tolist(),
            direction_zyx=direction.tolist(),
            anchor_voxel=(centre + radius * direction / spacing).tolist(),
            ray_end_voxel=(centre + maximum * direction / spacing).tolist(),
            previous_target_z_voxel=old_z,
            plane_change_reason="reference absent in prior plane" if z != old_z else "unchanged",
            reference_ray_exits=len(exits),
            selection="All 24 evenly spaced angles; no signal or performance selection",
            partition="development_perimeter_review",
        )
        rows.append(c)
    return rows


def nearest_guide(point, cases):
    """Select closest angle without moving the human point onto the guide."""
    c = cases[0]
    delta = (xp.asarray(point) - c["centre_voxel"]) * c["spacing_um"]
    angle = xp.rad2deg(xp.arctan2(delta[1], delta[2])) % 360
    error = [abs((r["angle_deg"] - angle + 180) % 360 - 180) for r in cases]
    return int(xp.argmin(error))


def membrane_line_cnr(raw, point, direction, spacing):
    """Raw membrane-band contrast / flank noise, using unique native XY pixels.

    Signal: +/- 0.20 um across membrane, +/- 0.65 um along it.
    Two flanks: 0.65--1.30 um from the marked band, same tangent width.
    Noise: 1.4826 MAD of pixels after subtracting each flank's median.
    Both flanks are retained; neither is picked to maximize contrast.
    """
    point, direction, spacing = map(xp.asarray, (point, direction, spacing))
    if abs(direction[0]) > 1e-8 or not xp.isclose(xp.linalg.norm(direction), 1):
        raise ValueError("A unit lateral direction is required")
    z = round(point[0])
    radius = int(xp.ceil(1.6 / min(spacing[1:])))
    y0, x0 = xp.floor(point[1:]).astype(int) - radius
    y1, x1 = xp.floor(point[1:]).astype(int) + radius + 2
    if z < 0 or z >= raw.shape[0] or min(y0, x0) < 0 or y1 > raw.shape[1] or x1 > raw.shape[2]:
        return {"status": "crop_edge", "membrane_line_cnr": float("nan")}
    yy, xx = xp.mgrid[y0:y1, x0:x1]
    dy, dx = (yy - point[1]) * spacing[1], (xx - point[2]) * spacing[2]
    normal = dy * direction[1] + dx * direction[2]
    tangent = dy * direction[2] - dx * direction[1]
    stripe = abs(tangent) <= 0.65
    pixels = raw[z, y0:y1, x0:x1].astype(float)
    signal = pixels[stripe & (abs(normal) <= 0.20)]
    left = pixels[stripe & (normal >= -1.30) & (normal <= -0.65)]
    right = pixels[stripe & (normal >= 0.65) & (normal <= 1.30)]
    if min(len(signal), len(left), len(right)) < 8:
        return {"status": "insufficient_native_pixels", "membrane_line_cnr": float("nan")}
    a, b = xp.median(left), xp.median(right)
    residual = xp.r_[left - a, right - b]
    noise = 1.4826 * xp.median(abs(residual - xp.median(residual)))
    contrast = signal.mean() - (a + b) / 2
    cnr = contrast / noise if noise > 0 else float("nan")
    # Flag background flanks as potentially contaminated, rather than silently deleting them.
    flags = []
    if noise <= 0:
        flags.append("zero_noise")
    if contrast <= 0:
        flags.append("no_positive_band_contrast")
    if min(a, b) < signal.mean() <= max(a, b):
        flags.append("bright_flank")
    if noise > 0 and abs(a - b) > 3 * noise:
        flags.append("asymmetric_flanks")
    return {
        "status": ";".join(flags) or "measured",
        "membrane_line_cnr": float(cnr),
        "signal_mean": float(signal.mean()),
        "flank_mean": float((a + b) / 2),
        "flank_left_median": float(a),
        "flank_right_median": float(b),
        "flank_noise_mad": float(noise),
        "signal_pixels": len(signal),
        "flank_left_pixels": len(left),
        "flank_right_pixels": len(right),
    }
