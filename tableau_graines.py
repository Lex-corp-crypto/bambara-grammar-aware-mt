"""Tableaux par graine (annexe) : un tableau LaTeX par fichier runs.jsonl.
Usage : python tableau_graines.py results/nllb_ep5_sess/runs.jsonl [...]   (ecrit tableaux/graines_<dossier>.tex)
Lignes : graines ; colonnes : variantes ; valeurs : chrF++ test_in (500 phrases)."""
import json
import os
import re
import sys
from collections import defaultdict


def fr(x):
    return f"{x:.2f}".replace(".", ",")


os.makedirs("tableaux", exist_ok=True)
if os.path.isdir("memoire"):
    os.makedirs("memoire/tableaux", exist_ok=True)

for p in sys.argv[1:]:
    D = defaultdict(dict)
    variantes = set()
    with open(p, encoding="utf-8") as fh:
        for l in fh:
            r = json.loads(l)
            if r.get("testset") != "test_in":
                continue
            m = re.match(r"nllb_fr2bam_(.+?)_f([\d.]+)_s(\d+)$", r["run_id"])
            if not m:
                continue
            v = m.group(1)
            variantes.add(v)
            D[int(m.group(3))][v] = r["chrf"]
    cols = sorted(variantes, key=lambda v: (v != "none", v))
    nom = os.path.basename(os.path.dirname(p))
    out = [
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\toprule",
        "Graine & " + " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\",
        "\\midrule",
    ]
    for s in sorted(D):
        out.append(
            f"{s} & "
            + " & ".join(fr(D[s][c]) if c in D[s] else "--" for c in cols)
            + " \\\\"
        )
    out += ["\\bottomrule", "\\end{tabular}"]
    content = "\n".join(out) + "\n"
    f = f"tableaux/graines_{nom}.tex"
    with open(f, "w", encoding="utf-8") as fh:
        fh.write(content)
    if os.path.isdir("memoire/tableaux"):
        with open(f"memoire/{f}", "w", encoding="utf-8") as fh:
            fh.write(content)
    print(f, len(D), "graines,", len(cols), "variantes")
