"""Prépare les découpages de données (data/splits/*.jsonl) à mettre sur ton Drive, pour que Colab utilise EXACTEMENT les
mêmes phrases que sur ta machine (le dépôt Hugging Face de Bayelemabaga a été modifié le 7 décembre : un nouveau
téléchargement donne d'autres phrases, qui ne correspondent plus aux étiquettes).
Vérifie : (1) uniquement des phrases Bayelemabaga / jeli (aucune donnée CorBaMa), (2) tous les identifiants existent dans
data/tags/expert.jsonl. Lecture seule ; écrit une copie dans ~/Téléchargements/splits_pour_drive/ + une empreinte sha256.
Depuis la racine du projet : python preparer_splits.py"""
import hashlib, json, os, re, shutil, sys
from pathlib import Path

SPL = Path("data/splits")
NOMS = ["dev", "test_in", "test_ood", "train_bay", "train_jeli"]
manque = [n for n in NOMS if not (SPL / f"{n}.jsonl").exists()]
if manque:
    sys.exit(f"fichiers absents dans {SPL} : {manque}")
tags = {json.loads(l)["id"] for l in open("data/tags/expert.jsonl", encoding="utf-8")}
dest = Path(os.path.expanduser("~/Téléchargements/splits_pour_drive"))
dest.mkdir(parents=True, exist_ok=True)
mal = 0
for n in NOMS:
    p = SPL / f"{n}.jsonl"
    raw = p.read_text(encoding="utf-8")
    rows = [json.loads(l) for l in raw.splitlines()]
    autre = [r["id"] for r in rows if not re.match(r"^(bayelemabaga|jeli):", r["id"])]
    sans = [r["id"] for r in rows if r["id"] not in tags]
    corba = len(re.findall(r"corba", raw, flags=re.I))
    print(f"{n:11} {len(rows):6} phrases | hors Bayelemabaga/jeli : {len(autre)} | sans étiquettes expert : {len(sans)} | « corbama » : {corba}")
    mal += len(autre) + len(sans) + corba
    print(f"            sha256 {hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}")
if mal:
    sys.exit("STOP : une vérification a échoué. Ne copie rien sur le Drive et montre-moi cette sortie.")
for n in NOMS:
    shutil.copy(SPL / f"{n}.jsonl", dest / f"{n}.jsonl")
print(f"\nOK : à mettre dans Drive > bambara > splits > (les 5 fichiers). Copie dans {dest}")
