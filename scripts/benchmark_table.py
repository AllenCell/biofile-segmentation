#!/usr/bin/env python
"""Build the Cellpose-vs-ours AP@0.5 benchmark comparison table for the paper.

Published Cellpose numbers (with citations) are encoded as data; OUR rows are read live
from the 25-stack volume eval results (``eval_metrics.csv`` per model) so they stay correct
as runs finish. Emits the table as CSV (data), Markdown (README/notebook) and LaTeX (paper).

All AP values are Cellpose-style AP@0.5 = TP/(TP+FP+FN) averaged per image/stack (NOT COCO
mAP). Cellpose-SAM's headline is an error rate, not AP@0.5 — encoded verbatim, not converted.

Usage:
  python scripts/benchmark_table.py \
    --preprocessed-dir ".../H2B_3D_compare_models_200_epoch" \
    --raw-dir ".../H2B_3D_compare_raw_models/eval_raw_models_25stacks/raw" \
    --output-dir ".../training" --output-prefix benchmark_table
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

MODELS = ["cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"]


@dataclass
class Row:
    source: str
    ap50: str
    dataset: str
    regime: str  # dim / CNR
    citation: str


# --- published numbers (static; AP@0.5, Cellpose-style) -----------------------
PUBLISHED: list[Row] = [
    Row(
        "Cellpose 3 (Nature Methods 2025)",
        "0.786 specialist / 0.771 cyto3",
        "Cellpose test set",
        "2D, high CNR",
        "Stringer & Pachitariu, Nat. Methods (2025), PMC11903308",
    ),
    Row(
        "Cellpose 1 (2021)",
        "0.79-0.88",
        "specialist->generalist",
        "2D, high CNR",
        "Stringer et al., Nat. Methods 18:100 (2021)",
    ),
    Row(
        "Cellpose-SAM (4)",
        "error-rate 0.163 (no AP@0.5)",
        "Cellpose test set",
        "2D",
        "Pachitariu, Rariden, Stringer et al., bioRxiv 2025.04.28.651001",
    ),
    Row(
        "Published 3D AP@0.5",
        "essentially none (qualitative only)",
        "-",
        "-",
        "3D evaluated only qualitatively across Cellpose 1/3/SAM",
    ),
]


def read_ap50(eval_metrics_csv: Path) -> float | None:
    """Return the volume-mode AP at IoU 0.5 from an eval_metrics.csv, or None if absent."""
    if not eval_metrics_csv.exists():
        return None
    with open(eval_metrics_csv) as f:
        for r in csv.DictReader(f):
            if r.get("mode") == "volume" and float(r["iou_threshold"]) == 0.5:
                return float(r["average_precision"])
    return None


def collect_ap50(root: Path, sub: str) -> dict[str, float]:
    """Map model -> AP@0.5 for the models under ``root`` that have finished (sub = subpath
    of eval_metrics.csv within each model_<name> dir, '' if directly inside it)."""
    out: dict[str, float] = {}
    for m in MODELS:
        p = root / f"model_{m}" / sub / "eval_metrics.csv" if sub else root / f"model_{m}" / "eval_metrics.csv"
        ap = read_ap50(p)
        if ap is not None:
            out[m] = ap
    return out


def format_ours(ap: dict[str, float], total: int = len(MODELS)) -> str:
    """Render an 'Ours' AP@0.5 cell: range across finished models + best, noting pending ones."""
    if not ap:
        return "pending"
    lo, hi = min(ap.values()), max(ap.values())
    best = max(ap, key=ap.__getitem__)
    span = f"{lo:.3f}" if lo == hi else f"{lo:.3f}-{hi:.3f}"
    cell = f"{span} ({best} {ap[best]:.3f})"
    if len(ap) < total:
        done = ", ".join(m for m in MODELS if m in ap)
        cell += f" [{len(ap)}/{total}: {done}]"
    return cell


def build_rows(pre_ap: dict[str, float], raw_ap: dict[str, float]) -> list[Row]:
    rows = list(PUBLISHED)
    rows.append(
        Row(
            "Ours - preprocessed",
            format_ours(pre_ap),
            "H2B spheroid nuclei",
            "3D, attenuating/low-CNR deep z",
            "this work",
        )
    )
    rows.append(Row("Ours - raw", format_ours(raw_ap), "H2B spheroid nuclei (raw)", "3D raw", "this work"))
    return rows


def to_markdown(rows: list[Row]) -> str:
    head = "| source | AP@0.5 | dataset | dim / CNR | citation |\n|---|---|---|---|---|\n"
    body = "".join(f"| {r.source} | {r.ap50} | {r.dataset} | {r.regime} | {r.citation} |\n" for r in rows)
    return head + body


def to_latex(rows: list[Row]) -> str:
    def esc(s: str) -> str:
        return s.replace("&", r"\&").replace("_", r"\_").replace("->", r"$\to$").replace("-", r"--")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Segmentation accuracy (Cellpose-style AP@0.5 = TP/(TP+FP+FN), averaged "
        r"per image/stack) versus published Cellpose benchmarks. Published numbers are 2D; "
        r"ours are 3D volumetric on attenuating spheroid nuclei.}",
        r"\label{tab:ap50_benchmark}",
        r"\begin{tabular}{lllll}",
        r"\toprule",
        r"source & AP@0.5 & dataset & dim / CNR & citation \\",
        r"\midrule",
    ]
    lines += [
        f"{esc(r.source)} & {esc(r.ap50)} & {esc(r.dataset)} & {esc(r.regime)} & {esc(r.citation)} \\\\" for r in rows
    ]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def to_csv(rows: list[Row], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "ap50", "dataset", "dim_cnr", "citation"])
        for r in rows:
            w.writerow([r.source, r.ap50, r.dataset, r.regime, r.citation])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Build the Cellpose AP@0.5 benchmark comparison table.")
    ap.add_argument("--preprocessed-dir", required=True, help="dir with model_<name>/eval_25stacks/eval_metrics.csv")
    ap.add_argument("--raw-dir", required=True, help="dir with model_<name>/eval_metrics.csv (raw 25-stack eval)")
    ap.add_argument("--output-dir", default=".")
    ap.add_argument("--output-prefix", default="benchmark_table")
    args = ap.parse_args(argv)

    pre_ap = collect_ap50(Path(args.preprocessed_dir), "eval_25stacks")
    raw_ap = collect_ap50(Path(args.raw_dir), "")
    rows = build_rows(pre_ap, raw_ap)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    to_csv(rows, out / f"{args.output_prefix}.csv")
    (out / f"{args.output_prefix}.md").write_text(to_markdown(rows))
    (out / f"{args.output_prefix}.tex").write_text(to_latex(rows))
    print(to_markdown(rows))
    print(f"wrote {args.output_prefix}.{{csv,md,tex}} to {out}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
