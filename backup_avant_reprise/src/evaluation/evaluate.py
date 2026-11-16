"""Évaluation d'un modèle sur plusieurs jeux de test.

Jeux de test :
  test_in       test Bayelemabaga tel quel (écrit, ponctué)
  test_in_norm  même phrases, minuscules et sans ponctuation (comme jeli)
  test_ood      test jeli (oral)
Comparer les trois sépare l'effet du FORMAT (test_in vs test_in_norm) de
l'effet du VOCABULAIRE / DOMAINE (test_in_norm vs test_ood).

Un "modèle" est ici une fonction : liste de phrases sources -> liste de
traductions. Cela permet de tester la chaîne de notation avec de faux modèles.
"""
import argparse
import json
import re
from pathlib import Path

from src.evaluation.metrics import bleu, chrf

_DROP = re.compile(r"[^\w\s'\-]", re.UNICODE)


def normalize_for_eval(text):
    """Minuscules, ponctuation retirée (sauf apostrophe et trait d'union)."""
    text = _DROP.sub(" ", text.lower().replace("_", " "))
    return re.sub(r"\s+", " ", text).strip()


def make_normalized_testset(records):
    """Même phrases, même id, texte normalisé des deux côtés."""
    return [{**r, "id": r["id"] + ":norm", "fr": normalize_for_eval(r["fr"]),
             "bam": normalize_for_eval(r["bam"])} for r in records]


def fields(direction):
    """(champ source, champ référence)."""
    if direction == "fr2bam":
        return "fr", "bam"
    if direction == "bam2fr":
        return "bam", "fr"
    raise ValueError(direction)


def load_testsets(splits_dir="data/splits"):
    def read(name):
        p = Path(splits_dir) / f"{name}.jsonl"
        return [json.loads(l) for l in open(p, encoding="utf-8")]
    t_in = read("test_in")
    return {"test_in": t_in, "test_in_norm": make_normalized_testset(t_in),
            "test_ood": read("test_ood")}


def translate_all(translate_fn, sources, batch_size=32):
    out = []
    for i in range(0, len(sources), batch_size):
        out += translate_fn(sources[i:i + batch_size])
    assert len(out) == len(sources), "le modèle doit rendre autant de phrases que reçues"
    return out


def evaluate_model(translate_fn, testsets, direction, batch_size=32):
    """Retourne (lignes de scores, traductions par jeu de test).
    Les hypothèses et références sont normalisées de la même façon que le jeu
    de test lui-même pour test_in_norm (le modèle peut ajouter de la ponctuation)."""
    src_f, ref_f = fields(direction)
    rows, all_hyps = [], {}
    for name, recs in testsets.items():
        sources = [r[src_f] for r in recs]
        refs = [r[ref_f] for r in recs]
        hyps = translate_all(translate_fn, sources, batch_size)
        if name.endswith("_norm"):
            hyps = [normalize_for_eval(h) for h in hyps]
        rows.append({"testset": name, "direction": direction, "n": len(recs),
                     "chrf": round(chrf(hyps, refs), 2),
                     "bleu": round(bleu(hyps, refs), 2)})
        all_hyps[name] = hyps
    return rows, all_hyps


# ---- faux modèles : servent UNIQUEMENT à vérifier la chaîne de notation ----
def fake_model(kind, testsets, direction):
    src_f, ref_f = fields(direction)
    if kind == "copy":       # recopie la source : plancher naïf
        return lambda xs: list(xs)
    if kind == "empty":      # ne répond rien : doit donner 0
        return lambda xs: ["" for _ in xs]
    if kind == "oracle":     # rend la référence : doit donner 100
        table = {r[src_f]: r[ref_f] for recs in testsets.values() for r in recs}
        return lambda xs: [table[x] for x in xs]
    raise ValueError(kind)

def evaluate_fake(kind, testsets, direction):
    """Évalue un faux modèle jeu par jeu : l'oracle a sa propre table pour
    chaque jeu, sinon deux jeux qui partagent une source identique se
    marchent dessus (ex. un français déjà en minuscules sans ponctuation)."""
    rows, hyps = [], {}
    for name, recs in testsets.items():
        one = {name: recs}
        r, h = evaluate_model(fake_model(kind, one, direction), one, direction)
        rows += r
        hyps.update(h)
    return rows, hyps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", choices=["copy", "empty", "oracle"], required=True)
    ap.add_argument("--direction", choices=["fr2bam", "bam2fr"], default="fr2bam")
    ap.add_argument("--splits", default="data/splits")
    a = ap.parse_args()
    ts = load_testsets(a.splits)
    rows, _ = evaluate_fake(a.fake, ts, a.direction)
    print(f"Modèle factice : {a.fake} | direction : {a.direction}")
    for r in rows:
        print(f"  {r['testset']:<13} n={r['n']:<5} chrF++={r['chrf']:<7} BLEU={r['bleu']}")