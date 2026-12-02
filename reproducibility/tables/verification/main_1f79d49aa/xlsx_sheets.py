"""Each sheet of a published supplementary_tables.xlsx against the table_S<n>.csv beside it (CPU, read-only).

usage (any Python with pandas and openpyxl, e.g. the figures repo's uv environment):
    python -I -B <this file> <supplementary_tables.xlsx> <folder holding table_S1.csv ... table_S4.csv>
Prints the workbook's member count and docProps/core.xml dates, then one line per sheet. Exit 1 if a sheet differs.
"""

import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

book, folder = Path(sys.argv[1]), Path(sys.argv[2])
z = zipfile.ZipFile(book)
core = z.read("docProps/core.xml").decode()
print(f"{book.name}: {len(z.infolist())} members; core dates {re.findall(r'<dcterms:(created|modified)[^>]*>([^<]+)<', core)}")
bad = 0
for s in (1, 2, 3, 4):
    sheet, table = pd.read_excel(book, sheet_name=f"S{s}"), pd.read_csv(folder / f"table_S{s}.csv")
    try:
        pd.testing.assert_frame_equal(sheet, table, check_dtype=False, rtol=1e-12)
        print(f"  S{s}: sheet equals table_S{s}.csv ({len(table)} rows x {table.shape[1]} columns)")
    except AssertionError as error:
        bad += 1
        print(f"  S{s}: DIFFERS {str(error)[:300]}")
sys.exit(1 if bad else 0)
