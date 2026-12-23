"""Tableau consolidé : écart apparié par blocs (graine d'UN fichier = une session) + IC 95 % + net / non net.
Usage (depuis la racine du projet) :  python tableau_consolide.py
Lit results/{nllb_ep5_sess,nllb_ep5_dose,nllb_ep5_ctrl,nllb_ep1_blocs}/runs.jsonl
Écrit tableaux/tableau_consolide.{txt,csv,tex}.  chrF++, fr->bam, 10 % des données."""
import json, re, math, os, hashlib, statistics as st
from collections import defaultdict
TC = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 12: 2.18,
      13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 20: 2.09}
SETS = [("test_in", "test\\_in"), ("test_in_norm", "test\\_in norm."), ("test_ood", "test\\_ood")]
F5 = [f"results/nllb_ep5_{n}/runs.jsonl" for n in ("sess", "dose", "ctrl")]
F1 = ["results/nllb_ep1_blocs/runs.jsonl"]
# (groupe, contraste A-B, libellé)
CONTR = [
 ("5 époques", "expert-B", "expert − baseline"),
 ("5 époques", "random-B", "aléatoire − baseline"),
 ("5 époques", "const-B", "constante − baseline"),
 ("5 époques", "hashw-B", "hachage − baseline"),
 ("5 époques", "rules_v1-B", "règles v1 (65 %) − baseline"),
 ("5 époques", "noise30-B", "bruit 30 (50 %) − baseline"),
 ("5 époques", "expert-random", "expert − aléatoire"),
 ("5 époques", "expert-const", "expert − constante"),
 ("5 époques", "expert-hashw", "expert − hachage"),
 ("5 époques", "expert-rules_v1", "expert − règles v1"),
 ("5 époques", "expert-noise30", "expert − bruit 30"),
 ("5 époques", "const-hashw", "constante − hachage"),
 ("1 époque", "expert-B", "expert − baseline"),
 ("1 époque", "random-B", "aléatoire − baseline"),
 ("1 époque", "expert-random", "expert − aléatoire"),
]
def load(files):
    R, seen = defaultdict(dict), {}
    for p in files:
        if not os.path.exists(p): print("absent :", p); continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h in seen: print(f"ATTENTION : {p} identique à {seen[h]} -> ignoré"); continue
        seen[h] = p
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            m = re.match(r"nllb_fr2bam_(?:none|interleaved-(.+)-none)_f0\.1_s(\d+)$", r["run_id"])
            if m: R[(p, m.group(1) or "B", r["testset"])][int(m.group(2))] = r["chrf"]
    return R
def diffs(R, files, a, b, s):
    d = []
    for p in files:
        A, B = R.get((p, a, s), {}), R.get((p, b, s), {})
        d += [A[k] - B[k] for k in sorted(set(A) & set(B))]
    return d
def stats(d):
    n = len(d)
    if n < 2: return None
    m, sd = st.mean(d), st.stdev(d); h = TC.get(n, 2.0) * sd / math.sqrt(n)
    return n, m, m - h, m + h, abs(m) > h
rows = []
for grp, files in (("5 époques", F5), ("1 époque", F1)):
    R = load(files)
    for g, c, lab in CONTR:
        if g != grp: continue
        a, b = c.split("-", 1)
        out = [stats(diffs(R, files, a, b, s)) for s, _ in SETS]
        rows.append((grp, lab, out))
os.makedirs("tableaux", exist_ok=True)
txt, csv, tex = [], ["groupe,contraste,jeu,n_blocs,moyenne,ic_bas,ic_haut,net"], []
for grp, lab, out in rows:
    cells = []
    for (s, _), o in zip(SETS, out):
        if o is None: cells.append("—"); continue
        n, m, lo, hi, net = o
        cells.append(f"{m:+.2f} [{lo:+.2f};{hi:+.2f}]{'*' if net else ' '}")
        csv.append(f"{grp},{lab},{s},{n},{m:.3f},{lo:.3f},{hi:.3f},{int(net)}")
    n0 = next((o[0] for o in out if o), 0)
    txt.append(f"{grp:10}{lab:30}n={n0:<3}" + "  ".join(f"{c:24}" for c in cells))
    tex.append((grp, lab, n0, [(None if o is None else o) for o in out]))
open("tableaux/tableau_consolide.txt", "w", encoding="utf-8").write("\n".join(txt) + "\n* = IC 95 % (t, df=n-1) exclut 0\n")
open("tableaux/tableau_consolide.csv", "w", encoding="utf-8").write("\n".join(csv) + "\n")
L = [
    r"\documentclass[border=6pt]{standalone}",
    r"\usepackage{iftex}",
    r"\ifpdftex",
    r"  \usepackage[utf8]{inputenc}",
    r"  \usepackage[T1]{fontenc}",
    r"  \usepackage{lmodern}",
    r"\fi",
    r"\usepackage{booktabs}",
    r"\begin{document}",
    r"\begin{tabular}{llr" + "c" * 3 + "}",
    r"\toprule",
    r"Régime & Contraste (A $-$ B) & $n$ & " + " & ".join(t for _, t in SETS) + r" \\",
    r"\midrule",
]
last = None
for grp, lab, n0, outs in tex:
    if last and grp != last: L.append(r"\midrule")
    cs = []
    for o in outs:
        if o is None: cs.append("--"); continue
        n, m, lo, hi, net = o
        c = f"{m:+.2f} [{lo:+.2f}\\,;\\,{hi:+.2f}]".replace("-", "$-$").replace("+", "$+$")
        cs.append(r"\textbf{\boldmath " + c + "}" if net else c)
    L.append(f"{grp if grp != last else ''} & {lab.replace(' − ', ' $-$ ').replace('%', '\\%')} & {n0} & " + " & ".join(cs) + r" \\")
    last = grp
L += [r"\bottomrule", r"\end{tabular}", r"\end{document}"]
open("tableaux/tableau_consolide.tex", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(txt)); print("* = IC 95 % exclut 0 (gras dans le .tex)\nécrit tableaux/tableau_consolide.{txt,csv,tex}")
