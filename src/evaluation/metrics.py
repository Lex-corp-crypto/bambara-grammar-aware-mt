"""Métriques de traduction : chrF++ (principale), BLEU (indicatif), bootstrap.

chrF++ compare des n-grammes de caractères ET de mots (ordre 2) : mieux
adapté à une langue à morphologie riche que BLEU seul.
"""
import numpy as np
from sacrebleu.metrics import BLEU, CHRF


def chrf(hyps, refs):
    """chrF++ au niveau du corpus (0 à 100)."""
    return CHRF(word_order=2).corpus_score(list(hyps), [list(refs)]).score


def bleu(hyps, refs):
    """BLEU au niveau du corpus. Indicatif seulement : instable sur phrases courtes."""
    return BLEU().corpus_score(list(hyps), [list(refs)]).score


def sentence_chrf(hyps, refs):
    m = CHRF(word_order=2)
    return np.array([m.sentence_score(h, [r]).score for h, r in zip(hyps, refs)])


def paired_bootstrap(hyps_a, hyps_b, refs, n_samples=1000, seed=0):
    """Bootstrap apparié A contre B sur la moyenne des chrF++ par phrase.

    Approximation assumée : on rééchantillonne les scores PAR PHRASE (rapide)
    au lieu de recalculer le chrF++ de corpus à chaque tirage. Les deux
    systèmes sont comparés sur les mêmes phrases tirées.

    Retourne : moyennes, différence A-B, intervalle de confiance à 95 %,
    part des tirages où A bat B, et `significant` (l'intervalle exclut 0).
    """
    a, b = sentence_chrf(hyps_a, refs), sentence_chrf(hyps_b, refs)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_samples, len(d)))
    diffs = d[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "prob_a_better": float((diffs > 0).mean()),
            "significant": bool(lo > 0 or hi < 0)}