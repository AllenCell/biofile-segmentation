"""Reduce the S3/S5 edge metrics on the republish_v5 masks (figures-repo boundary_alignment.main, roots repointed here).

usage (from the figures checkout): uv run --frozen python <this file> <figure: 2|3> [--exclusions CSV] [--out DIR]
  --exclusions  defaults to the figures repo's data/boundary_alignment_2026-10-15/excluded_objects.csv. Its 26
                figure2 rows name the same labels in the republish_v5 references (exclusion_remap_candidates.csv:
                all mutual best matches, IoU >= 0.973, none renumbered); 15 of its 128 figure3 rows were renumbered,
                so S5 needs a list with the new labels.
  --out         defaults to ./boundary_alignment_2026-10-15 next to this file.
"""

import argparse
import sys
from pathlib import Path

FIG = Path.cwd()
sys.path.insert(0, str(FIG / "src"))
from bfs_figures.workflows.production import boundary_alignment as ba  # noqa: E402

N = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("figure", type=int, choices=(2, 3))
parser.add_argument("--exclusions", type=Path, default=FIG / "data/boundary_alignment_2026-10-15/excluded_objects.csv")
parser.add_argument("--out", type=Path, default=N / "boundary_alignment_2026-10-15")
args = parser.parse_args()
assert args.exclusions.exists(), args.exclusions

ba.RESULTS_ROOT = N / "matched_benchmark_results"
ba.RAW_IMAGE_ROOT = N / "matched_benchmark_results_raw_image"
ba.PREHARM_ROOT = N / "matched_benchmark_results_preharmonization"
ba.SHIFTS_ROOT = N / "matched_benchmark_results_shifts"
ba.attach_edge_ceiling.__defaults__ = (ba.SHIFTS_ROOT,)
ba.MASK_MANIFEST = N / "optimized/manifest.json"
ba.FULL_TABLES = N / "matched_benchmark_tables"
print(ba.main(output_dir=args.out, exclusions=args.exclusions, ceiling=True, figures=(args.figure,)))
