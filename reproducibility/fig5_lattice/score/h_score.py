"""HOCT-side scorer (port of work/lathoct/h_score.py).

The original h_score.py differs from work/combined/g_score.py only in comments and in its default
SCORE_OUT path (verified with `diff`), so the HOCT score is the same scorer applied to the
bead-filtered HOCT tracking_data.json:

    python score/h_score.py --out score_beadfilt.json hoct=<lattice_hoct>/beadfilt/hoct
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g_score import main  # noqa: E402

if __name__ == "__main__":
    main()
