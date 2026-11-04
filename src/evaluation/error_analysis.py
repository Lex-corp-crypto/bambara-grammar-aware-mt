"""Analyse ciblée sur des phénomènes grammaticaux choisis à la main.

Fichier CSV (à écrire par toi, ~100 à 200 phrases), colonnes :
    id, phenomenon, fr, bam_reference, marker
  phenomenon : négation_te, négation_ma, postposition, pluriel_w, ye, ...
  marker     : le mot (ou les variantes, séparées par |) que la bonne
               traduction doit contenir, ex. "tɛ|te". Un marqueur qui
               commence par "-" est un suffixe, ex. "-w" pour le pluriel.

On rapporte, par phénomène : le chrF++ ET le taux de présence du marqueur.
Le second dit directement si le modèle produit la bonne structure.
"""
import csv
from collections import defaultdict

from src.data.preprocess import tokenize
from src.evaluation.evaluate import normalize_for_eval
from src.evaluation.metrics import chrf


def load_targeted(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"id", "phenomenon", "fr", "bam_reference", "marker"}
    missing = need - set(rows[0].keys()) if rows else need
    if missing:
        raise KeyError(f"Colonnes manquantes : {sorted(missing)}")
    return [r for r in rows if r["fr"].strip() and r["bam_reference"].strip()]


def has_marker(hyp, marker):
    toks = [t.lower() for t in tokenize(hyp) if t.isalpha()]
    for m in (x.strip().lower() for x in marker.split("|") if x.strip()):
        if m.startswith("-"):
            if any(t.endswith(m[1:]) and len(t) > len(m) - 1 for t in toks):
                return True
        elif m in toks:
            return True
    return False


def score_by_phenomenon(hyps, rows):
    """Retourne {phénomène: {n, chrf, marker_rate}}."""
    groups = defaultdict(list)
    for h, r in zip(hyps, rows):
        groups[r["phenomenon"]].append((h, r))
    out = {}
    for ph, items in groups.items():
        hs = [normalize_for_eval(h) for h, _ in items]
        rs = [normalize_for_eval(r["bam_reference"]) for _, r in items]
        marked = [(h, r["marker"]) for h, r in items if r["marker"].strip()]
        rate = (sum(has_marker(h, m) for h, m in marked) / len(marked)) if marked else None
        out[ph] = {"n": len(items), "chrf": round(chrf(hs, rs), 2),
                   "marker_rate": None if rate is None else round(rate, 3)}
    return out