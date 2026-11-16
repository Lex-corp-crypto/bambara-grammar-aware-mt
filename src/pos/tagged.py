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


# ---- format COMPACT (par défaut pour NLLB) : mot|N  -----------------------------------------
# Une seule lettre MAJUSCULE après « | », sans barre fermante ; la ponctuation n'est jamais
# étiquetée (son étiquette ne porte aucune information). Coût mesuré avec le tokeniseur NLLB :
# 2 sous-mots par mot étiqueté (contre 4-5 pour |NOM|), soit x2,3 la longueur au lieu de x4,3.
# Réversible exactement : le texte d'origine ne contient jamais « | » (inline le refuse), et
# l'étiquette fait toujours exactement une lettre ASCII, donc « |X » se retire sans ambiguïté.
COMPACT_RE = re.compile(r"\|[A-Z]")
_PUNCT_TOKEN = re.compile(r"[.,!?'\";:()\[\]]")


def is_punct_token(tok):
    return _PUNCT_TOKEN.fullmatch(tok) is not None


def inline_compact(text, spans, letters):
    """letters[i] : une lettre A-Z, ou None (jeton non étiqueté)."""
    if len(spans) != len(letters):
        raise ValueError("autant de lettres que de jetons")
    if "|" in text:
        raise ValueError("le texte contient déjà « | »")
    out, pos = [], 0
    for (s, e), l in zip(spans, letters):
        out.append(text[pos:e])
        if l is not None:
            if not (len(l) == 1 and "A" <= l <= "Z"):
                raise ValueError(f"lettre invalide : {l!r}")
            out.append("|" + l)
        pos = e
    out.append(text[pos:])
    return "".join(out)


def strip_compact(text):
    return COMPACT_RE.sub("", text)


def strip_any(text, style="compact"):
    return strip_compact(text) if style == "compact" else strip_tags(text)
