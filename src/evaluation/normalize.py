"""Normalisation de test_in_norm (minuscules, sans ponctuation). Module VOLONTAIREMENT
léger (aucune dépendance à sacrebleu) : build_tags.py tourne avec le Python de l'ancien
projet POS, qui n'a pas sacrebleu. Une seule définition, réutilisée par evaluate.py."""
import re

_DROP = re.compile(r"[^\w\s'\-]", re.UNICODE)


def normalize_for_eval(text):
    """Minuscules, ponctuation retirée (sauf apostrophe et trait d'union)."""
    text = _DROP.sub(" ", text.lower().replace("_", " "))
    return re.sub(r"\s+", " ", text).strip()


def make_normalized_testset(records):
    """Même phrases, même id, texte normalisé des deux côtés."""
    return [{**r, "id": r["id"] + ":norm", "fr": normalize_for_eval(r["fr"]),
             "bam": normalize_for_eval(r["bam"])} for r in records]
