"""Fabrique deux jeux d'étiquettes SANS grammaire, de même format que expert, pour tester si le gain vient de la grammaire :
  const.jsonl : la même étiquette (NOM) sur chaque mot  -> aucune information (effet « un jeton de plus par mot »)
  hashw.jsonl : étiquette = fonction fixe du mot (md5 de la forme en minuscules, un des 10 types non-ponctuation) -> cohérente
                mais sans lien avec la grammaire
La ponctuation reste étiquetée PUNCT (comme partout, elle n'est pas écrite dans le texte). Ne lit que les jetons et positions
de data/tags/expert.jsonl (texte public) : AUCUNE étiquette expert n'est reprise, donc ces fichiers ne contiennent rien de CorBaMa.
Depuis la racine du projet : python make_controls.py"""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, ".")
from src.pos.noise import TAGSET_11
from src.pos.tagged import is_punct_token

SRC = Path("data/tags/expert.jsonl")
OUT = Path("data/tags")
LIBRES = [t for t in TAGSET_11 if t != "PUNCT"]


def h(tok):
    return int(hashlib.md5(tok.lower().encode("utf-8")).hexdigest(), 16) % len(LIBRES)


n = 0
with open(SRC, encoding="utf-8") as f, open(OUT / "const.jsonl", "w", encoding="utf-8") as fc, \
        open(OUT / "hashw.jsonl", "w", encoding="utf-8") as fh:
    for l in f:
        r = json.loads(l)
        base = {k: r[k] for k in ("id", "tokens", "spans")}
        for fo, fn in ((fc, lambda t: "NOM"), (fh, lambda t: LIBRES[h(t)])):
            tags = ["PUNCT" if is_punct_token(t) else fn(t) for t in r["tokens"]]
            fo.write(json.dumps({**base, "tags": tags}, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} phrases -> data/tags/const.jsonl et data/tags/hashw.jsonl")
# diagnostic : accord avec expert (ne doit pas être élevé : ces étiquettes n'ont aucune grammaire)
ref = {json.loads(l)["id"]: json.loads(l) for l in open(SRC, encoding="utf-8")}
for nom in ("const", "hashw"):
    ok = tot = 0
    for l in open(OUT / f"{nom}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        for a, b in zip(ref[r["id"]]["tags"], r["tags"]):
            if a != "PUNCT":
                tot += 1; ok += (a == b)
    print(f"{nom:6} accord avec expert : {100*ok/tot:.1f} %")
