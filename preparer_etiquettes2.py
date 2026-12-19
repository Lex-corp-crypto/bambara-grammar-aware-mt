"""Vérifie puis prépare le SEUL fichier d'étiquettes à mettre sur ton Drive privé : data/tags/expert.jsonl.
Il ne doit contenir que des phrases publiques (Bayelemabaga, jeli) étiquetées mot à mot.
Lecture seule sur tes données ; écrit une copie dans ~/Téléchargements/tags_pour_drive/.
Depuis la racine du projet : python preparer_etiquettes.py"""
import json, os, re, shutil, sys
from collections import Counter
from pathlib import Path

NOM = sys.argv[1] if len(sys.argv) > 1 else "expert"
src = Path(f"data/tags/{NOM}.jsonl")
if not src.exists():
    sys.exit(f"{src} introuvable")
cnt, keys, bad, n_corbama = Counter(), Counter(), [], 0
raw = src.read_text(encoding="utf-8")
n_corbama = len(re.findall(r"corbama|corba", raw, flags=re.I))
for l in raw.splitlines():
    r = json.loads(l)
    keys.update(r.keys())
    m = re.match(r"^(bayelemabaga|jeli):(\w+):", r["id"])
    if not m:
        bad.append(r["id"]); continue
    cnt[(m.group(1), m.group(2) + (":norm" if r["id"].endswith(":norm") else ""))] += 1
print("champs présents :", dict(keys))
print("origines des phrases :", dict(cnt))
print("mentions de « corbama » dans le fichier :", n_corbama)
print("identifiants hors Bayelemabaga/jeli :", len(bad), bad[:5])
if bad or n_corbama:
    sys.exit("STOP : le fichier contient autre chose que Bayelemabaga/jeli. Ne l'envoie pas, montre-moi cette sortie.")
dest = Path(os.path.expanduser("~/Téléchargements/tags_pour_drive"))
dest.mkdir(parents=True, exist_ok=True)
shutil.copy(src, dest / f"{NOM}.jsonl")
print(f"\nOK : à mettre dans Drive > bambara > tags > {NOM}.jsonl\nfichier : {dest/(NOM+'.jsonl')} ({(dest/(NOM+'.jsonl')).stat().st_size/1e6:.1f} Mo)")
