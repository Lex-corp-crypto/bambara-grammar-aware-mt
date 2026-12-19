"""Différences appariées par graine (fr->bam, 10 %, 5 époques) entre variantes d'étiquetage.
Usage : python tableau_ep5.py results/nllb_ep5/runs.jsonl [results/nllb_ep5_sess/runs.jsonl:sess]
Un fichier peut recevoir une étiquette (« chemin:sess ») : ses noms de variantes prennent le suffixe @sess,
ce qui permet de comparer une même variante entre deux sessions Colab (effet de session)."""
import json, re, sys, statistics as st
from collections import defaultdict

R = defaultdict(dict)            # (nom, jeu) -> {graine: chrF++}
for arg in sys.argv[1:]:
    path, _, lab = arg.partition(":")
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        m = re.match(r"nllb_fr2bam_(.+)_f0\.1_s(\d)$", r["run_id"])
        if not m or r.get("epochs_run", 5) != 5 and False:
            continue
        name = m.group(1) + (f"@{lab}" if lab else "")
        R[(name, r["testset"])][int(m.group(2))] = r["chrf"]

B, E, R_ = "none", "interleaved-expert-none", "interleaved-random-none"
EP, RP = "interleaved-expert-prefix-none", "interleaved-random-prefix-none"
ES, RS = "interleaved-expert-space-none", "interleaved-random-space-none"
EF = "interleaved-expert_fine-none"
S = "@sess"
PAIRS = [
    ("INFORMATION (vraies − aléatoires, même format, même session)", [(EP, RP), (ES, RS), (E, R_), (E + S, R_ + S)]),
    ("EFFET DE SESSION (même variante, deux sessions Colab)", [(E + S, E), (R_ + S, R_), (B + S, B)]),
    ("FORMAT vs compact, vraies étiquettes (compact de la MÊME session si dispo)", [(EP, E + S), (ES, E + S), (EF, E + S),
                                                                                 (EP, E), (ES, E), (EF, E)]),
    ("FORMAT vs compact, étiquettes aléatoires", [(RP, R_ + S), (RS, R_ + S), (RP, R_), (RS, R_)]),
    ("vs BASELINE", [(EP, B + S), (ES, B + S), (EF, B + S), (E + S, B + S), (EP, B), (ES, B), (EF, B), (E, B)]),
]
SETS = ["test_in", "test_in_norm", "test_ood"]
for title, pairs in PAIRS:
    out = []
    for a, b in pairs:
        row = []
        for s in SETS:
            A, Bb = R.get((a, s), {}), R.get((b, s), {})
            seeds = sorted(set(A) & set(Bb))
            if len(seeds) < 2:
                row = None; break
            d = [A[k] - Bb[k] for k in seeds]
            row.append(f"{st.mean(d):+6.2f} ±{st.stdev(d):4.2f}")
        if row:
            out.append(f"  {a} − {b}\n      " + " | ".join(f"{s}: {x}" for s, x in zip(SETS, row)) + f"   (n={len(seeds)} graines)")
    if out:
        print("\n== " + title); print("\n".join(out))
