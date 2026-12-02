"""`bfs` entry point that scripts/benchmark_performance.py calls (--cli) inside the s10ab_sweep Beaker job.

The October run's bench_cli.py was `from bfs2.cli import main; main()`. This copy adds the line the workstation
rerun's copy printed (../../../regen_main/s10/bench_cli.py), so the logs say which bfs2 ran: inside the image that
is /app/bfs2 (PYTHONPATH=/app, the release's checkout).
"""

import bfs2

print(f"bench_cli: bfs2 {bfs2.__version__} from {bfs2.__file__}", flush=True)

from bfs2.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
