"""Accord de chaque fichier d'étiquettes avec `expert` (référence : 0 erreur relevée sur 1 222 mots relus), mot à mot,
ponctuation exclue, sur les phrases de test_in / test_ood et sur le train. Sert d'axe « qualité » pour la dose-réponse.
Lecture seule, tout reste sur ta machine. Depuis la racine du projet : python accord_etiquettes.py"""
import json, sys
from pathlib import Path

D = Path("data/tags")
ref = {}
for l in open(D / "expert.jsonl", encoding="utf-8"):
    r = json.loads(l); ref[r["id"]] = r
print(f"référence expert : {len(ref)} phrases\n")
print(f"{'source':14} {'phrases':>8} {'mots':>9} {'accord avec expert':>20}   (phrases à jetons différents ignorées)")
for p in sorted(D.glob("*.jsonl")):
    name = p.stem
    if name == "expert":
        continue
    n = ok = skip = nph = 0
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        e = ref.get(r["id"])
        if e is None:
            continue
        if e["tokens"] != r["tokens"]:
            skip += 1; continue
        nph += 1
        for t, a, b in zip(e["tokens"], e["tags"], r["tags"]):
            if a == "PUNCT":
                continue
            n += 1; ok += (a == b)
    if n:
        print(f"{name:14} {nph:8d} {n:9d} {100*ok/n:19.1f} %   ({skip} ignorées)")
    else:
        print(f"{name:14} aucune phrase comparable ({skip} ignorées)")
print("\nNote : expert_fine a 24 étiquettes, son accord brut n'est pas comparable (jeu d'étiquettes différent).")
