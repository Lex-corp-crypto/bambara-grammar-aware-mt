"""Étape 6 : texte bambara étiqueté en ligne (mot|ETIQ|) à partir des fichiers
data/tags/<source>.jsonl, avec vérifications strictes (jamais d'écart silencieux).

Sources : rules_v1, rules_v2, bilstm, random, noise10, noise30, noise50,
expert (11 étiquettes), expert_fine (24 + PUNCT).
"""
import json
import re
from pathlib import Path

from src.pos.tagged import (COMPACT_RE, TAG_RE, inline, inline_compact, is_punct_token, strip_any,
                            strip_tags, tokens_of, token_spans)

TAG_SOURCES = ["rules_v1", "rules_v2", "bilstm", "random", "noise10", "noise30", "noise50",
               "expert", "expert_fine"]


def clean_tag(t):
    """Étiquette utilisable dans |ETIQ| : majuscules, chiffres, « _ » (ex. n.prop -> N_PROP)."""
    return re.sub(r"[^A-Z0-9_]", "_", t.upper())


def available_sources(tags_dir="data/tags"):
    return [s for s in TAG_SOURCES if (Path(tags_dir) / f"{s}.jsonl").exists()]


def load_tag_source(name, tags_dir="data/tags"):
    """id -> (jetons, positions, étiquettes nettoyées)."""
    p = Path(tags_dir) / f"{name}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} introuvable (sources : {TAG_SOURCES})")
    out = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        out[r["id"]] = (r["tokens"], [tuple(s) for s in r["spans"]], [clean_tag(t) for t in r["tags"]])
    return out


# Lettres du format compact. Jeu de 11 étiquettes : lettres FIXES (celles mesurées avec le tokeniseur) ;
# jeu fin (24 + PUNCT) : A..Z attribuées dans l'ordre alphabétique des étiquettes.
LETTERS_11 = {"ADJ": "J", "ADV": "B", "AUX": "X", "CONJ": "C", "DET": "D", "NOM": "N", "PART": "T",
              "POSTP": "P", "PRON": "R", "PUNCT": "U", "VERBE": "V"}


def letter_map(tag_map):
    """étiquette -> lettre, pour TOUTES les étiquettes d'une source (déterministe)."""
    tags = sorted({t for e in tag_map.values() for t in e[2]})
    if set(tags) <= set(LETTERS_11):
        return {t: LETTERS_11[t] for t in tags}
    if len(tags) > 26:
        raise ValueError(f"{len(tags)} étiquettes : le format compact en admet 26 au plus")
    return {t: chr(65 + i) for i, t in enumerate(tags)}


def tagged_text(text, entry, rec_id="", style="compact", lmap=None):
    toks, spans, tags = entry
    if tokens_of(text) != toks or token_spans(text) != spans:
        raise ValueError(f"le texte de {rec_id!r} ne correspond plus aux jetons étiquetés "
                         f"(refaire build_tags après tout changement des données)")
    if style == "compact":
        letters = [None if is_punct_token(w) else lmap[t] for w, t in zip(toks, tags)]
        out = inline_compact(text, spans, letters)
    else:
        out = inline(text, spans, tags)
    assert strip_any(out, style) == text
    return out


def tag_records(recs, tag_map, field="bam", style="compact"):
    """Copie des enregistrements dont `field` est étiqueté. Échoue s'il manque des id."""
    missing = [r["id"] for r in recs if r["id"] not in tag_map]
    if missing:
        raise KeyError(f"{len(missing)} phrases sans étiquettes (ex. {missing[:3]}) : "
                       f"relance build_tags (il étiquette aussi test_in_norm), make_variants, "
                       f"et l'étiqueteur expert")
    lmap = letter_map(tag_map) if style == "compact" else None
    return [{**r, field: tagged_text(r[field], tag_map[r["id"]], r["id"], style, lmap)} for r in recs]


def entries_for(recs, tag_map, field="bam"):
    """Étiquettes de chaque enregistrement, vérifiées contre son texte (id manquant ou texte
    changé : erreur explicite)."""
    out = []
    for r in recs:
        if r["id"] not in tag_map:
            raise KeyError(f"phrase sans étiquettes : {r['id']!r} (relance build_tags / make_variants / étiqueteur)")
        e = tag_map[r["id"]]
        if tokens_of(r[field]) != e[0] or token_spans(r[field]) != e[1]:
            raise ValueError(f"le texte de {r['id']!r} ne correspond plus aux jetons étiquetés")
        out.append(e)
    return out


def tag_stats(raw_outputs, style="compact"):
    """Forme des sorties étiquetées : sans « | » égaré ; autant d'étiquettes que de mots
    (en format compact, la ponctuation n'est pas étiquetée)."""
    n = len(raw_outputs)
    pat = COMPACT_RE if style == "compact" else TAG_RE
    clean = same = 0
    for o in raw_outputs:
        plain = strip_any(o, style)
        clean += "|" not in plain
        words = [w for w in tokens_of(plain) if not (style == "compact" and is_punct_token(w))]
        same += len(pat.findall(o)) == len(words)
    return {"tags_bien_formes": round(clean / max(n, 1), 4),
            "tags_autant_que_mots": round(same / max(n, 1), 4)}


def check_tagged(codec, plain, tagged, max_len, style="compact"):
    """Diagnostic du tokeniseur sur du texte étiqueté (à lancer sur ta machine)."""
    import statistics
    rep = {"phrases": len(plain)}
    ids_t = codec.encode_old(tagged, "bam_Latn")
    ids_p = codec.encode_old(plain, "bam_Latn")
    lt, lp = [len(x) for x in ids_t], [len(x) for x in ids_p]
    rep["longueur_sous_mots"] = {"sans_etiquettes_moyenne": round(statistics.mean(lp), 1),
                                 "avec_etiquettes_moyenne": round(statistics.mean(lt), 1),
                                 "avec_etiquettes_p95": sorted(lt)[int(.95 * len(lt))],
                                 "part_au_dessus_de_max_len": round(sum(x > max_len for x in lt) / len(lt), 4)}
    ok = rt = 0
    mixed, bars = set(), set()
    for t, ids in zip(tagged, ids_t):
        back = codec.tok.decode(ids, skip_special_tokens=True).strip()
        ok += back == t
        pat = COMPACT_RE if style == "compact" else TAG_RE
        rt += strip_any(back, style) == strip_any(t, style) and len(pat.findall(back)) == len(pat.findall(t))
        for i in ids:
            s = codec.tok.convert_ids_to_tokens(i)
            if "|" in s:
                bars.add(s)
                if s.replace("|", "").replace("▁", "") != "":
                    mixed.add(s)
    rep["aller_retour_identique"] = round(ok / len(tagged), 4)
    rep["texte_et_etiquettes_retrouves"] = round(rt / len(tagged), 4)
    rep["pieces_contenant_barre"] = sorted(bars)[:10]
    rep["pieces_barre_melangees_a_d_autres_caracteres"] = sorted(mixed)[:10]
    return rep
