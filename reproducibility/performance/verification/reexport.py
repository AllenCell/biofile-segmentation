"""Re-run a figures-repository staging script into a scratch folder and diff it.

Usage:
    python -I reexport.py <figures_repo> <script stem> <data folder> <scratch dir>

Loads <figures_repo>/scripts/<script stem>.py, runs main() with its output folder set to
<scratch dir>/<data folder> instead of the repository (main's `dest` argument where it has one, as
in AllenCell/bfs2-paper-figures; otherwise the module-level DEST), and compares every file with
<figures_repo>/data/<data folder>. A stager's audit files go to <scratch dir>/<data folder>_audit
(main's `audit` argument, or the module-level AUDIT). A main() that parses its own command line
(`--out`, `--audit`) is run with no arguments, so it takes DEST and AUDIT as its defaults. The
staging scripts only read their sources (the VAST archive by default) and write those folders.
Exits 1 if any file differs or is missing on either side.
"""

import filecmp
import importlib.util
import inspect
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path


def main(repo: str, stem: str, folder: str, scratch: str) -> int:
    spec = importlib.util.spec_from_file_location(stem, Path(repo) / "scripts" / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dest = Path(scratch) / folder
    if dest.exists():
        raise SystemExit(f"{dest} exists; give a fresh scratch dir")
    dest.parent.mkdir(parents=True, exist_ok=True)
    audit = Path(scratch) / f"{folder}_audit"
    module.DEST = dest
    if hasattr(module, "AUDIT"):
        module.AUDIT = audit
    # A default argument is bound when main is defined, so setting DEST alone would leave main writing into the
    # repository's data/ folder.
    params = inspect.signature(module.main).parameters
    kwargs = {name: value for name, value in (("dest", dest), ("audit", audit)) if name in params}
    argv = sys.argv
    sys.argv = [str(Path(repo) / "scripts" / f"{stem}.py")]  # an argparse main() must not see this script's arguments
    try:
        with redirect_stdout(io.StringIO()):
            module.main(**kwargs)
    finally:
        sys.argv = argv
    published = Path(repo) / "data" / folder
    left = {p.relative_to(published).as_posix() for p in published.rglob("*") if p.is_file()}
    right = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    same = [n for n in sorted(left & right) if filecmp.cmp(published / n, dest / n, shallow=False)]
    differ = sorted(set(left & right) - set(same))
    print(
        f"{folder} via scripts/{stem}.py: {len(left)} committed files, {len(right)} re-exported; "
        f"byte-identical {len(same)}; differ {len(differ)}; "
        f"only committed {len(left - right)}; only re-exported {len(right - left)}"
    )
    for name in differ:
        print(f"  DIFFER {name}")
    for name in sorted(left - right):
        print(f"  only committed: {name}")
    for name in sorted(right - left):
        print(f"  only re-exported: {name}")
    return 0 if not differ and left == right else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
