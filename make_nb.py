"""Build a cell-based Kaggle notebook (.ipynb) from lib files + a test script.
usage: python3 make_nb.py OUT.ipynb "Title" "intro markdown" lib1.py [lib2.py ...] -- test_part.py
Cells: title markdown, one code cell per lib file, then the test script split at lines starting with '# ----' or '# ===='.
"""
import json, sys

args = sys.argv[1:]
out, title, intro = args[0], args[1], args[2]
rest = args[3:]
sep = rest.index("--")
libs, tests = rest[:sep], rest[sep + 1:]

def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}
def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}

cells = [md(f"# {title}\n\n{intro}\n\n**How to run:** Session options -> Accelerator = GPU (T4 x2 or L4), Internet = On; "
            "check Input has `swarit-01-fetch-weights`; then **Run All**. When the last cell prints `DONE`, "
            "**Save Version -> Quick Save**.")]
if any(p.startswith("@") for p in libs):
    cells.append(code("import os\nos.makedirs('/kaggle/working/swarit_lib', exist_ok=True)"))
for p in libs:
    if p.startswith("@"):   # written to disk (importable by other processes) instead of executed inline
        p = p[1:]
        cells.append(md(f"### File: `swarit_lib/{p.split('/')[-1]}`"))
        cells.append(code(f"%%writefile /kaggle/working/swarit_lib/{p.split('/')[-1]}\n" + open(p).read()))
        continue
    cells.append(md(f"### Library: `{p.split('/')[-1]}`"))
    cells.append(code(open(p).read()))
for p in tests:
    block = []
    for line in open(p).read().splitlines(True):
        if (line.startswith("# ----") or line.startswith("# ====")) and "".join(block).strip():
            cells.append(code("".join(block))); block = []
        block.append(line)
    if "".join(block).strip():
        cells.append(code("".join(block)))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print(out, "cells:", len(cells))
