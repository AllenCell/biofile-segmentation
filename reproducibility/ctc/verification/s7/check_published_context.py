"""Check every Figure S7 C/D value (published hidden-test CLB/LNK/BIO) against its transcribed source.

    python check_published_context.py <figrepo>/data/related_supplements/published_panel_scores.csv \
        <ctc_review_v2_2026-09-29>/inputs

Trackastra and ByoTrack rows must equal the row of the same method and dataset in
published_ctc_all_dataset_scores_2025-01-31.csv (the CTC public workbook transcription). HOCT rows
must equal the row of published_hoct_dataset_scores_2026-07-13.csv (HOCT preprint Table 6) whose
paper abbreviation is the workbook's abbreviation for that dataset. Floats compared to 1e-12.
Exit 1 on any missing or differing value. This checks the transcription chain inside the archive,
not the transcription from the original workbook or preprint.
"""

import math
import sys
from pathlib import Path

import pandas as pd


def main():
    panel = pd.read_csv(sys.argv[1])
    inputs = Path(sys.argv[2])
    book = pd.read_csv(inputs / "published_ctc_all_dataset_scores_2025-01-31.csv")
    hoct = pd.read_csv(inputs / "published_hoct_dataset_scores_2026-07-13.csv")
    abbrev = dict(zip(book.dataset, book.abbreviation, strict=False))
    bad = 0
    for r in panel.itertuples():
        if r.method == "HOCT":
            src = hoct[hoct.dataset_paper_abbreviation.eq(abbrev.get(r.dataset))]
        else:
            src = book[book.method.eq(r.method) & book.dataset.eq(r.dataset)]
        if len(src) != 1:
            print(f"MISSING {r.method} {r.dataset}: {len(src)} source rows")
            bad += 1
            continue
        for m in ("CLB", "LNK", "BIO"):
            a, b = float(getattr(r, m)), float(src[m].iloc[0])
            if not ((math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=0, abs_tol=1e-12)):
                print(f"DIFF {r.method} {r.dataset} {m}: panel={a!r} source={b!r}")
                bad += 1
    print(f"{len(panel)} panel rows ({panel.method.value_counts().to_dict()}), {bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
