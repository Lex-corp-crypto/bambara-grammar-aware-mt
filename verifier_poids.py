"""Cherche des poids/résultats à 100 % des données (aucun contenu de données affiché)."""
import json, glob, os
print("== Fichiers de poids (.pt, .safetensors, .bin) dans le projet ==")
n = 0
for root, dirs, files in os.walk("."):
    if ".venv" in root or ".git" in root:
        continue
    for f in files:
        if f.endswith((".pt", ".safetensors", ".bin")):
            p = os.path.join(root, f)
            print(f"{os.path.getsize(p)/1e6:9.1f} Mo  {p}"); n += 1
if n == 0:
    print("aucun")
print("\n== Entraînements à 100 % dans les runs.jsonl ==")
vu = set()
for p in glob.glob("results/**/runs.jsonl", recursive=True) + glob.glob("**/runs.jsonl", recursive=True):
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        rid = r.get("run_id", "")
        if ("_f1.0_" in rid or "_f1_" in rid) and (rid, r.get("testset")) not in vu:
            vu.add((rid, r.get("testset")))
            print(f"{rid:50} {r.get('testset'):13} chrF++ {r.get('chrf')}   <- {p}")
if not vu:
    print("aucun entraînement à 100 % trouvé")