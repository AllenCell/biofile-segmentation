"""Compare two .xlsx workbooks member by member (they are zip files).

openpyxl stamps docProps/core.xml with the write time and every zip entry with a date, so the
files' bytes differ on every rebuild. Exit 0 only when every other member is byte-identical.
Usage:  python3 -I <this file> <rebuilt.xlsx> <published.xlsx>
"""

import re
import sys
import zipfile

a, b = (zipfile.ZipFile(p) for p in sys.argv[1:3])
names = sorted(set(a.namelist()) | set(b.namelist()))
bad = 0
for name in names:
    x = a.read(name) if name in a.namelist() else None
    y = b.read(name) if name in b.namelist() else None
    if x == y:
        print(f"identical  {name}")
        continue
    if name == "docProps/core.xml" and x and y:
        strip = re.compile(rb"<dcterms:(created|modified)[^>]*>[^<]*</dcterms:\1>")
        if strip.sub(b"", x) == strip.sub(b"", y):
            stamps = re.findall(rb"<dcterms:created[^>]*>([^<]*)<", x + b" " + y)
            print(f"timestamp  {name} (only created/modified differ: {[s.decode() for s in stamps]})")
            continue
    bad += 1
    print(f"DIFFER     {name}")
print("RESULT:", "workbook content identical" if not bad else f"{bad} member(s) differ")
sys.exit(1 if bad else 0)
