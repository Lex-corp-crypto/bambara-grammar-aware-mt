"""Étiquettes aléatoires ou bruitées, reproductibles (expérience E2).

Le tirage dépend de l'identifiant de la phrase (crc32, stable d'une machine à
l'autre, contrairement à hash()), donc deux exécutions donnent les mêmes tags.
"""
import random
import zlib

TAGSET_11 = ["ADJ", "ADV", "AUX", "CONJ", "DET", "NOM", "PART", "POSTP",
             "PRON", "PUNCT", "VERBE"]


def sentence_rng(sent_id, base_seed=0):
    return random.Random(zlib.crc32(sent_id.encode("utf-8")) + 1_000_003 * base_seed)


def random_tags(n, rng, tagset=TAGSET_11):
    """n étiquettes tirées uniformément, sans lien avec le mot."""
    return [rng.choice(tagset) for _ in range(n)]


def corrupt_tags(tags, rate, rng, tagset=TAGSET_11):
    """Remplace chaque étiquette, avec probabilité `rate`, par une AUTRE
    étiquette tirée uniformément."""
    out = []
    for t in tags:
        if rng.random() < rate:
            out.append(rng.choice([x for x in tagset if x != t]))
        else:
            out.append(t)
    return out
