"""Comparaison par BLOCS DE GRAINE (fr->bam, 10 %, 5 époques) : baseline / interleaved-expert / interleaved-random.
Usage : python tableau_blocs.py results/nllb_ep5_sess/runs.jsonl [results/nllb_ep5_sess/env.jsonl]
Seuls les blocs complets (les 3 variantes pour la graine) sont utilisés. Pour chaque écart : moyenne, écart-type,
valeurs par graine et test t apparié (valeur critique à 5 %, bilatéral, selon le nombre de blocs)."""
import json, re, sys, math, statistics as st
from collections import defaultdict

TC = {2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}
NAMES = {"none": "B", "interleaved-expert-none": "E", "interleaved-random-none": "R"}
R = defaultdict(dict)                                   # (variante, jeu) -> {graine: chrF++}
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    m = re.match(r"nllb_fr2bam_(.+)_f0\.1_s(\d+)$", r["run_id"])
    if m and m.group(1) in NAMES:
        R[(NAMES[m.group(1)], r["testset"])][int(m.group(2))] = r["chrf"]
SETS = ["test_in", "test_in_norm", "test_ood"]
blocs = sorted(set.intersection(*[set(R[(v, s)]) for v in "BER" for s in SETS]))
print(f"blocs complets (graines) : {blocs}  (n={len(blocs)})")
if len(blocs) < 2:
    sys.exit("pas assez de blocs complets")
print("\nmoyennes (± écart-type entre graines)")
for v, nom in (("B", "baseline"), ("E", "expert"), ("R", "random")):
    print(f"  {nom:9}", " | ".join(f"{s}: {st.mean(R[(v,s)][k] for k in blocs):.2f} ±{st.stdev(R[(v,s)][k] for k in blocs):.2f}" for s in SETS))
tc = TC.get(len(blocs), 2.2)
for a, b, nom in (("E", "R", "INFORMATION : expert − random"), ("E", "B", "expert − baseline"), ("R", "B", "random − baseline")):
    print(f"\n== {nom}   (|t| > {tc} : écart net à 5 %)")
    for s in SETS:
        d = [R[(a, s)][k] - R[(b, s)][k] for k in blocs]
        m, sd = st.mean(d), st.stdev(d)
        t = m / (sd / math.sqrt(len(d))) if sd else float("inf")
        print(f"  {s:13} {m:+.2f} ±{sd:.2f} | t={t:+.2f} {'NET' if abs(t) > tc else 'non net'} | par graine {[round(x, 2) for x in d]}")
if len(sys.argv) > 2:
    print("\nenvironnement par run (GPU / torch / transformers)")
    seen = defaultdict(list)
    for l in open(sys.argv[2], encoding="utf-8"):
        e = json.loads(l); seen[(e["gpu"], e["torch"], e["transformers"])].append(e["run_id"].rsplit("_s", 1)[1])
    for k, v in seen.items():
        print(" ", k, "graines", sorted(set(v)))
