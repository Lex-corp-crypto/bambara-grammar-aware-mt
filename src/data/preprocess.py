"""Tokenisation, nettoyage et détection des doublons / chevauchements.

Un enregistrement est un dict : {"id", "source", "fr", "bam"}.
"""
import re
import unicodedata
from collections import Counter

# Même tokenisation que le module 01 du projet POS.
TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿɛƐɔƆɲƝŋŊ]+|[.,!?'\";:()\[\]]")
_LETTERS_RE = re.compile(r"[^\w]|_", re.UNICODE)


def tokenize(text):
    return TOKEN_RE.findall(text)


def normalize(text):
    """NFC, apostrophes uniformes, espaces propres. Garde la casse."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip()


def key(text):
    """Clé de comparaison : minuscules, sans ponctuation ni espaces.
    Deux phrases qui ne diffèrent que par la casse ou la ponctuation
    ont la même clé."""
    text = unicodedata.normalize("NFC", text).lower()
    return _LETTERS_RE.sub("", text)


def clean_records(records, min_tokens=2, max_tokens=100, max_ratio=3.0):
    """Normalise puis filtre. Retourne (gardés, compteur des raisons de rejet)."""
    kept, why = [], Counter()
    for r in records:
        fr, bam = normalize(r["fr"] or ""), normalize(r["bam"] or "")
        if not fr or not bam:
            why["vide"] += 1
            continue
        nb, nf = len(tokenize(bam)), len(tokenize(fr))
        if nb < min_tokens or nf < min_tokens:
            why["trop_court"] += 1
        elif nb > max_tokens or nf > max_tokens:
            why["trop_long"] += 1
        elif max(nb, nf) / max(min(nb, nf), 1) > max_ratio:
            why["longueurs_incoherentes"] += 1
        elif key(fr) == key(bam):
            why["fr_egal_bam"] += 1
        else:
            kept.append({**r, "fr": fr, "bam": bam})
    return kept, why


def dedupe(records, blocked_bam=frozenset(), blocked_fr=frozenset()):
    """Retire un enregistrement si sa clé bambara OU sa clé française est déjà
    vue (dans `records` ou dans les ensembles bloqués).
    Retourne (gardés, nb_retirés)."""
    seen_b, seen_f = set(blocked_bam), set(blocked_fr)
    kept, dropped = [], 0
    for r in records:
        kb, kf = key(r["bam"]), key(r["fr"])
        if kb in seen_b or kf in seen_f:
            dropped += 1
            continue
        seen_b.add(kb)
        seen_f.add(kf)
        kept.append(r)
    return kept, dropped


def keys_of(records):
    return {key(r["bam"]) for r in records}, {key(r["fr"]) for r in records}


def _shingles(text, n):
    toks = [t.lower() for t in tokenize(text) if t.isalpha() or t.isalnum()]
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def drop_near_duplicates(records, reference, n=4, thresh=0.8, min_tokens=6):
    """Retire les phrases dont >= `thresh` des groupes de n mots (côté bambara
    OU français) apparaissent dans `reference`. Ne regarde que les phrases
    d'au moins `min_tokens` mots ; les courtes sont couvertes par `key`."""
    ref_b = set().union(*[_shingles(r["bam"], n) for r in reference]) if reference else set()
    ref_f = set().union(*[_shingles(r["fr"], n) for r in reference]) if reference else set()
    kept, dropped = [], 0
    for r in records:
        bad = False
        for text, ref in ((r["bam"], ref_b), (r["fr"], ref_f)):
            if len(tokenize(text)) < min_tokens:
                continue
            sh = _shingles(text, n)
            if sh and len(sh & ref) / len(sh) >= thresh:
                bad = True
                break
        if bad:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped