#!/usr/bin/env python
"""BFS 2.0 Command-Line Interface (DEPRECATED).

This script is deprecated. Use the modern `bfs` CLI instead:

    bfs batch configs/processing_parameters.csv data/dataset_paths.csv
    bfs segment --input-path data/image.nd2 --channel DAPI
    bfs postprocess --project-dir project/
    bfs --help

See CLI_README.md for full documentation.
"""

import sys
import warnings


def main():
    """Legacy CLI entry point - redirects to modern bfs CLI."""
    warnings.warn(
        "BFS_cli.py is deprecated. Use the 'bfs' command instead:\n"
        "  bfs batch <params_csv> <dataset_csv>\n"
        "  bfs --help\n"
        "See CLI_README.md for full documentation.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("=" * 60)
    print("DEPRECATED: BFS_cli.py is no longer supported.")
    print("Use the modern 'bfs' CLI instead:")
    print()
    print("  bfs batch configs/processing_parameters.csv data/dataset.csv")
    print("  bfs segment --input-path data/image.nd2 --channel DAPI")
    print("  bfs postprocess --project-dir project/")
    print("  bfs --help")
    print()
    print("See CLI_README.md for full documentation.")
    print("=" * 60)

    # Attempt to forward to modern CLI if args were provided
    if len(sys.argv) > 1:
        args = sys.argv[1:]
        if args[0] in ("--help", "-h", "help"):
            print()
            print("For help with the modern CLI, run:")
            print("  bfs --help")
            sys.exit(0)

        if len(args) >= 2 and not args[0].startswith("--"):
            forwarded = ["bfs", "batch", *args]
            print()
            print("Forwarding to:", " ".join(str(a) for a in forwarded[1:]))
            print()
            from bfs2.cli import main as bfs_main

            original_argv = sys.argv
            try:
                sys.argv = forwarded
                bfs_main()
            finally:
                sys.argv = original_argv
            sys.exit(0)
        else:
            print()
            print("Unrecognized arguments. Use 'bfs --help' for usage.")

    sys.exit(1)


if __name__ == "__main__":
    main()
