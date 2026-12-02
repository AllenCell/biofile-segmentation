"""Compare the `panel_tables` function of two copies of render_matched_benchmark.py (read-only, stdlib).

The archived copy on F: and the figures-repo copy differ as whole files. Figure 2's tables come from
`panel_tables` only, so this extracts that function's source text from each file with `ast` and
compares it, then prints the lines that set the bins and the n >= 30 rule.
The 0.5-wide `bin_center` bins feed only figure_2_nuclei_cnr_depth_facets.csv.

usage: python3 -I panel_tables_diff.py <F: render_matched_benchmark.py> <figures-repo render_matched_benchmark.py>
"""

import ast
import hashlib
import sys


def function_source(path, name):
    text = open(path, encoding="utf-8").read()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node), hashlib.sha256(text.encode()).hexdigest()
    raise SystemExit(f"{name} not found in {path}")


a_path, b_path = sys.argv[1:3]
a, a_file = function_source(a_path, "panel_tables")
b, b_file = function_source(b_path, "panel_tables")
print("file sha256", a_file[:16], a_path)
print("file sha256", b_file[:16], b_path)
print("panel_tables sha256", hashlib.sha256(a.encode()).hexdigest()[:16], hashlib.sha256(b.encode()).hexdigest()[:16])
print("panel_tables IDENTICAL" if a == b else "panel_tables DIFFERENT")
for line in a.splitlines():
    s = line.strip()
    if any(k in s for k in ("for xcol", "local_cnr >= 0", "floor", "n >= 30", "pd.cut", "[0, 30")):
        print("  ", s)
