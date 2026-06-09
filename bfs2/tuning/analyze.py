"""Analyze a params CSV (and optionally a project's outputs) for problems.

Catches the failure classes seen in practice when moving a GUI-tuned config to
headless/Beaker:
  * **Missing required values** — headless `require_param(...)` calls raise if a
    value is absent. The required keys per stage are discovered by scanning the
    CLI source (drift-proof: no hand-maintained list to fall out of sync).
  * **Metadata mismatch** — e.g. `anisotropy_ratio` far from voxel_z/voxel_xy of
    the actual input, channel indices out of range.
  * **Output red flags** — zero-object segmentation masks, empty feature tables.

Severity: ERROR (unconditionally-required value missing → headless will fail),
WARN (conditionally-required missing or a sanity mismatch), INFO (advisory).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Stage blocks appear in CLI source as: if "<stage>" in stages:
_STAGE_ORDER = ["preprocess", "segment", "features", "classify", "track", "plugins", "postprocess"]
_REQUIRE_RE = re.compile(r'require_param[a-z_]*\(\s*"([a-z0-9_]+)"\s*(,\s*allow_empty\s*=\s*True)?')


@dataclass
class Finding:
    severity: str  # "ERROR" | "WARN" | "INFO"
    category: str
    message: str
    fix: str = ""


def _cli_source() -> str:
    import bfs2.cli

    return Path(bfs2.cli.__file__).read_text(encoding="utf-8")


def discover_required_params(source: str | None = None) -> dict[str, dict[str, bool]]:
    """Discover required params per stage from the CLI source.

    Returns ``{stage: {param: unconditional}}`` where ``unconditional`` is True
    when the ``require_param`` call sits at the stage block's base indent (so it
    always runs when the stage runs) vs nested under a further ``if`` (only
    conditionally required). ``allow_empty=True`` calls are excluded — those
    accept an empty value.
    """
    src = source if source is not None else _cli_source()
    lines = src.splitlines()
    # Find each `if "<stage>" in stages:` line and its indent.
    markers: list[tuple[int, str, int]] = []  # (line_idx, stage, indent)
    for i, line in enumerate(lines):
        m = re.match(r"(\s*)if \"(" + "|".join(_STAGE_ORDER) + r")\" in stages:", line)
        if m:
            markers.append((i, m.group(2), len(m.group(1))))
    out: dict[str, dict[str, bool]] = {s: {} for s in _STAGE_ORDER}
    for idx, (start, stage, indent) in enumerate(markers):
        end = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
        body_indent = indent + 4  # expected base indent of the block body
        for line in lines[start + 1 : end]:
            rm = _REQUIRE_RE.search(line)
            if not rm or rm.group(2):  # no match, or allow_empty=True
                continue
            key = rm.group(1)
            line_indent = len(line) - len(line.lstrip())
            # A require_param used as a fallback — e.g.
            #   x = optional_param("a") or require_param("b")
            # — is only needed when the alternative is unset, so it's conditional
            # even at base indent. Detect an ` or ` before the call on the line.
            is_fallback = " or " in line[: rm.start()]
            unconditional = line_indent <= body_indent and not is_fallback
            # Keep the strongest classification if a key appears multiple times.
            out[stage][key] = out[stage].get(key, False) or unconditional
    return out


def _load_params(params_csv: str | Path) -> dict[str, str]:
    import pandas as pd

    df = pd.read_csv(
        params_csv, header=None, names=["Parameter", "Value", "Stage", "Description"], dtype=str, keep_default_na=False
    )
    return dict(zip(df["Parameter"], df["Value"]))


def analyze_params(
    params_csv: str | Path,
    *,
    stages: list[str],
    dataset_csv: str | Path | None = None,
    project_root: str | Path | None = None,
    source: str | None = None,
) -> list[Finding]:
    """Return findings for the requested stages. Pure-ish (reads CSV + optional file)."""
    findings: list[Finding] = []
    params = _load_params(params_csv)
    required = discover_required_params(source)

    # 1) Missing required values.
    for stage in stages:
        for key, unconditional in sorted(required.get(stage, {}).items()):
            val = params.get(key, "").strip()
            if val == "":
                sev = "ERROR" if unconditional else "WARN"
                cond = "" if unconditional else " (only if its feature is enabled)"
                findings.append(
                    Finding(
                        sev,
                        "missing-required",
                        f"[{stage}] '{key}' has no value{cond}.",
                        f"Set {key} in {Path(params_csv).name}.",
                    )
                )

    # 2) Metadata sanity (anisotropy + channel index) from the first input.
    if dataset_csv is not None:
        findings.extend(_metadata_findings(params, dataset_csv))

    # 3) Output red flags.
    if project_root is not None:
        findings.extend(_output_findings(Path(project_root), stages))

    return findings


def _first_input_path(dataset_csv: str | Path) -> str | None:
    import pandas as pd

    df = pd.read_csv(dataset_csv, dtype=str, keep_default_na=False)
    for col in ("scene_path", "path", "file_path", "input_path"):
        if col in df.columns and len(df):
            return str(df.iloc[0][col])
    return None


def _metadata_findings(params: dict[str, str], dataset_csv: str | Path) -> list[Finding]:
    out: list[Finding] = []
    path = _first_input_path(dataset_csv)
    if not path:
        return out
    try:
        from bfs2.io.metadata_extractor import extract_metadata

        meta = extract_metadata(path)
    except Exception as exc:  # noqa: BLE001 - metadata read is best-effort
        out.append(Finding("INFO", "metadata", f"Could not read metadata from {path}: {exc}"))
        return out
    vx, vz = getattr(meta, "voxel_size_x_um", None), getattr(meta, "voxel_size_z_um", None)
    aniso = params.get("anisotropy_ratio", "").strip()
    if vx and vz and aniso:
        expected = vz / vx
        try:
            got = float(aniso)
            if expected and abs(got - expected) / expected > 0.1:
                out.append(
                    Finding(
                        "WARN",
                        "anisotropy",
                        f"anisotropy_ratio={got:.3g} but voxel_z/voxel_xy≈{expected:.3g} for {Path(path).name}.",
                        f"Set anisotropy_ratio≈{expected:.4g}.",
                    )
                )
        except ValueError:
            pass
    n_ch = getattr(meta, "n_channels", None)
    for key in ("nuclei_channel_index", "cyto_channel_index", "bf_channel_index"):
        v = params.get(key, "").strip()
        if v and n_ch and v.isdigit() and int(v) >= n_ch:
            out.append(
                Finding("ERROR", "channel", f"{key}={v} but the file has only {n_ch} channel(s) (0-{n_ch - 1}).")
            )
    return out


def _output_findings(project_root: Path, stages: list[str]) -> list[Finding]:
    out: list[Finding] = []
    seg_root = project_root / "segmented"
    if "segment" in stages and seg_root.is_dir():
        import numpy as np
        import tifffile

        masks = sorted(seg_root.rglob("*_cp_masks.tif"))
        zero = [m for m in masks if int((np.unique(tifffile.imread(str(m))) != 0).sum()) == 0]
        if masks and zero:
            out.append(
                Finding(
                    "WARN",
                    "quality",
                    f"{len(zero)}/{len(masks)} segmentation mask(s) contain 0 objects.",
                    "Try a lower seg_nuclei_cellprob_threshold/min_size or a different input source/channel.",
                )
            )
    feat_root = project_root / "features"
    if "features" in stages and feat_root.is_dir():
        import pandas as pd

        tables = sorted(feat_root.glob("*_features.parquet")) + sorted(feat_root.glob("*_features.csv"))
        for t in tables:
            df = pd.read_parquet(t) if t.suffix == ".parquet" else pd.read_csv(t)
            if len(df) == 0:
                out.append(Finding("WARN", "quality", f"Feature table {t.name} is empty (0 objects)."))
    return out
