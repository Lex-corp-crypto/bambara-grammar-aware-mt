"""Texte étiqueté « en ligne » : chaque mot est suivi de |ETIQUETTE|.

    Amadou bɛ kalan kɛ.   ->   Amadou|NOM| bɛ|AUX| kalan|VERBE| kɛ|AUX|.|PUNCT|

Propriété essentielle : en retirant les étiquettes (strip_tags) on retrouve le
texte d'origine EXACTEMENT, caractère pour caractère (chiffres, traits d'union,
guillemets, espaces compris). Les étiquettes sont insérées juste après chaque
mot, sans rien déplacer ; le « | » final évite toute ambiguïté quand le mot
suivant commence par une majuscule collée (ex. «'Amadou»).

La tokenisation est celle de l'ancien projet POS (bamanankan_tokenizer) : mots
= suites de lettres, ponctuation = un caractère. On la reproduit ici à
l'identique ; build_tags.py vérifie l'égalité sur chaque phrase.
"""
import re

TOKEN_PATTERN = r"[a-zA-ZÀ-ÿɛƐɔƆɲƝŋŊ]+|[.,!?'\";:()\[\]]"
_TOKEN_RE = re.compile(TOKEN_PATTERN)
TAG_RE = re.compile(r"\|[A-Z][A-Z0-9_]*\|")
_TAG_OK = re.compile(r"[A-Z][A-Z0-9_]*")


def token_spans(text):
    """[(début, fin)] de chaque jeton, positions dans `text` d'origine."""
    lead = len(text) - len(text.lstrip())
    return [(m.start() + lead, m.end() + lead) for m in _TOKEN_RE.finditer(text.strip())]


def tokens_of(text):
    return [text[s:e] for s, e in token_spans(text)]


def inline(text, spans, tags):
    """Insère |TAG| après chaque jeton. Les étiquettes doivent être en MAJUSCULES."""
    if len(spans) != len(tags):
        raise ValueError("autant d'étiquettes que de jetons")
    if "|" in text:
        raise ValueError("le texte contient déjà « | »")
    out, pos = [], 0
    for (s, e), t in zip(spans, tags):
        if not _TAG_OK.fullmatch(t):
            raise ValueError(f"étiquette invalide : {t!r}")
        out.append(text[pos:e])
        out.append(f"|{t}|")
        pos = e
    out.append(text[pos:])
    return "".join(out)


def strip_tags(text):
    """Retire les étiquettes ; sans effet sur un texte qui n'en contient pas."""
    return TAG_RE.sub("", text)


def parse_tagged(text):
    """[(mot, étiquette)] à partir d'un texte étiqueté (pour l'analyse d'erreurs)."""
    return [(m.group(1), m.group(2)) for m in
            re.finditer(r"([^\s|]+)\|([A-Z][A-Z0-9_]*)\|", text)]
