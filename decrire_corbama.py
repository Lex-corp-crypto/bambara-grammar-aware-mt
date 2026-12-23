"""Statistiques descriptives du fichier d'étiquettes expert (aucun contenu affiché)."""
import json, statistics as st
from collections import Counter

P = "data/tags/expert.jsonl"
n = 0; ntok = 0; lens = []; types = set(); tagc = Counter(); sid = {}
with open(P, encoding="utf-8") as f:
    for l in f:
        r = json.loads(l); n += 1
        toks = r["tokens"]; lens.append(len(toks)); ntok += len(toks)
        types.update(t.lower() for t in toks)
        tagc.update(map(str, r["tags"]))
        sid[r["id"]] = True
print("phrases:", n)
print("tokens:", ntok, "| types (minuscules):", len(types))
print("longueur moyenne/médiane/max:", round(st.mean(lens), 2), st.median(lens), max(lens))
tot = sum(tagc.values())
print("\nétiquettes (effectif, %):")
for t, c in tagc.most_common():
    print(f"  {t:8} {c:8d} {100*c/tot:5.1f}")
print("\ncouverture par découpage (ids présents dans expert / total):")
for s in ["train_bay", "train_jeli", "dev", "test_in", "test_ood"]:
    ids = [json.loads(l)["id"] for l in open(f"data/splits/{s}.jsonl", encoding="utf-8")]
    print(f"  {s:10} {sum(i in sid for i in ids)} / {len(ids)}")