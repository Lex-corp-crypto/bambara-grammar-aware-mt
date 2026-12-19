"""Vérification manuelle de la justesse réelle des étiquettes `expert` sur Bayelemabaga (jamais mesurée : les 98 %
sont mesurés sur CorBaMa). 60 phrases du jeu de test public, étiquetées mot à mot ; tu (ou Yacouba) comptes les erreurs.
Tout reste sur ton PC. Depuis la racine du projet :
  python verif_etiquettes.py            -> écrit data/evaluation/verif_etiquettes.csv
  (remplis la colonne n_erreurs dans le tableur : nombre de mots mal étiquetés dans la phrase, ponctuation exclue)
  python verif_etiquettes.py calcul     -> affiche la justesse mesurée et son intervalle à 95 %
Variante domaine différent (test_ood, 40 phrases) :  python verif_etiquettes.py ood   puis   python verif_etiquettes.py calcul ood"""
import csv, json, math, random, sys
from pathlib import Path

OOD = "ood" in sys.argv[1:]
CSV = Path("data/evaluation/verif_etiquettes_ood.csv" if OOD else "data/evaluation/verif_etiquettes.csv")
SPLIT = "test_ood" if OOD else "test_in"
N_PHRASES, N_EVAL = (40 if OOD else 60), 500

if "calcul" in sys.argv[1:]:
    # lecture robuste : le tableur peut avoir réécrit le fichier sans guillemets (les virgules de la phrase décalent
    # alors les colonnes). On lit donc chaque ligne par la DROITE : les 2 derniers champs sont n_mots et n_erreurs.
    lines = open(CSV, encoding="utf-8-sig").read().splitlines()
    sep = ";" if lines[0].count(";") >= lines[0].count(",") else ","
    rows, bad = [], []
    for k, l in enumerate(lines[1:], start=2):
        if not l.strip():
            continue
        corps, _, err = l.rpartition(sep)
        err = err.strip().strip('"')
        if err == "":
            continue                                    # ligne pas encore relue
        if not err.isdigit():
            bad.append((k, "n_erreurs non numérique")); continue
        phrase = corps.split(sep, 1)[1] if sep in corps else corps    # sans l'identifiant
        # nombre de mots recompté depuis les étiquettes (mot/ETIQ), ponctuation exclue : ne dépend pas de la colonne n_mots
        n_mots = sum(1 for t in phrase.split() if "/" in t and not t.rsplit("/", 1)[1].startswith("PUNCT"))
        rows.append({"n_mots": n_mots, "n_erreurs": int(err)})
    if bad:
        print("lignes ignorées :", bad)
    n = sum(int(r["n_mots"]) for r in rows); e = sum(int(r["n_erreurs"]) for r in rows)
    if not n: sys.exit("aucune ligne remplie (colonne n_erreurs)")
    if e == 0:
        print("ATTENTION : 0 erreur sur toutes les lignes. Ce n'est une mesure que si chaque phrase a vraiment été relue mot à mot.")
    p = 1 - e / n; z = 1.96                              # intervalle de Wilson (valable aussi à 0 erreur)
    c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    print(f"{len(rows)} phrases relues, {n} mots, {e} erreurs -> justesse {100*p:.1f} % (IC 95 % de Wilson : {100*(c-h):.1f} - {100*min(1,c+h):.1f} %)")
    sys.exit()

if CSV.exists() and "--force" not in sys.argv:
    sys.exit(f"{CSV} existe déjà (tes réponses y sont peut-être) : je ne l'écrase pas. Ajoute --force pour le refaire.")
ids = [json.loads(l)["id"] for l in open(f"data/splits/{SPLIT}.jsonl", encoding="utf-8")][:N_EVAL]
tags = {}
for l in open("data/tags/expert.jsonl", encoding="utf-8"):
    r = json.loads(l)
    tags[r["id"]] = r
cand = [i for i in ids if i in tags and sum(t != "PUNCT" for t in tags[i]["tags"]) >= 5]
random.Random(0).shuffle(cand)
rows = []
for i in cand[:N_PHRASES]:
    r = tags[i]
    rows.append([i, " ".join(f"{w}/{t}" for w, t in zip(r["tokens"], r["tags"])),
                 sum(t != "PUNCT" for t in r["tags"]), ""])
CSV.parent.mkdir(parents=True, exist_ok=True)
with open(CSV, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "phrase_etiquetee", "n_mots", "n_erreurs"]); w.writerows(rows)
print(f"{len(rows)} phrases écrites dans {CSV} ({sum(r[2] for r in rows)} mots à relire)")
