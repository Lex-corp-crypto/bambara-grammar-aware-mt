"""Écarts appariés par BLOCS (une graine d'UN fichier = une session) pour des variantes quelconques, avec mise en commun.
Usage : python tableau_blocs2.py CONTRASTES fichier1.jsonl [fichier2.jsonl ...]
  CONTRASTES : liste séparée par des virgules, « A-B » = A moins B. Noms : B = baseline, sinon le nom de la source
  d'étiquettes (expert, random, rules_v1, noise30...). Ex : expert-B,rules_v1-B,noise30-B,expert-rules_v1
Un bloc = (fichier, graine) où A et B sont présents ; chaque fichier compte pour une session différente, donc A et B
ne sont comparés que dans le même fichier. Les écarts de tous les blocs sont ensuite mis en commun (test t apparié)."""
import json, re, sys, math, statistics as st
from collections import defaultdict

TC = {2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 12: 2.18, 13: 2.16,
      14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 20: 2.09}
SETS = ["test_in", "test_in_norm", "test_ood"]
contrastes = [c.split("-", 1) for c in sys.argv[1].split(",")]
R = defaultdict(dict)                       # (fichier, variante, jeu) -> {graine: chrF++}
for path in sys.argv[2:]:
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        m = re.match(r"nllb_fr2bam_(?:none|interleaved-(.+)-none)_f0\.1_s(\d+)$", r["run_id"])
        if m:
            v = m.group(1) or "B"
            R[(path, v, r["testset"])][int(m.group(2))] = r["chrf"]
for a, b in contrastes:
    print(f"\n===== {a} − {b}")
    for s in SETS:
        d, detail = [], []
        for path in sys.argv[2:]:
            A, B = R.get((path, a, s), {}), R.get((path, b, s), {})
            ks = sorted(set(A) & set(B))
            d += [A[k] - B[k] for k in ks]
            if ks:
                detail.append(f"{path.split('/')[-2] if '/' in path else path}:{len(ks)}")
        if len(d) < 2:
            print(f"  {s:13} pas assez de blocs ({len(d)})"); continue
        m, sd = st.mean(d), st.stdev(d)
        t = m / (sd / math.sqrt(len(d))) if sd else float("inf")
        tc = TC.get(len(d), 2.0)
        print(f"  {s:13} {m:+.2f} ±{sd:.2f} | blocs={len(d)} | t={t:+.2f} (seuil {tc}) {'NET' if abs(t) > tc else 'non net'} | {', '.join(detail)}")
print("\nRappel : plusieurs contrastes × 3 jeux = comparaisons multiples (≈ 1 faux positif attendu sur 20 tests à 5 %).")
