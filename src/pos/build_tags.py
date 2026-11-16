"""Étiquette TOUTES les phrases bambara des splits avec le code de l'ancien
projet POS (importé, jamais copié), avec un même étiqueteur pour tout le monde.

À lancer avec le Python de l'ancien projet (il a torch + scikit-learn) :
  PYTHONPATH=. /home/…/bambara-pos-tagging/venv/bin/python -m src.pos.build_tags \
      --pos-project /home/…/bambara-pos-tagging \
      --checkpoint /home/…/bambara-pos-tagging/06_final_training_and_inference/models/bambara_pos_best.pth \
      --conll /home/…/bambara-pos-tagging/04_bambara_pos_pipeline/bambara_pos_prep_retagged.conll

Sources produites dans data/tags/ (11 étiquettes) :
  rules_v1  lexique AVANT révision CorBaMa + règle contextuelle (celui du CoNLL)
  rules_v2  lexique révisé (actuel) + règle contextuelle
  bilstm    ponctuation -> lexique révisé -> BiLSTM pour les mots inconnus
Ces fichiers dérivent en partie de CorBaMa (lexique révisé) : usage local seulement.
"""
import argparse
import ast
import collections
import importlib
import json
import sys
from pathlib import Path

from src.pos.noise import TAGSET_11
from src.pos.tagged import token_spans

SPLITS = ["train_bay", "dev", "test_in", "test_ood", "train_jeli"]


def lexicon_versions(utils_path):
    """Toutes les définitions littérales de BAMBARA_EXTENDED_LEXICON, dans l'ordre."""
    tree = ast.parse(Path(utils_path).read_text(encoding="utf-8"))
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "BAMBARA_EXTENDED_LEXICON"
                for t in node.targets):
            try:
                found.append(ast.literal_eval(node.value))
            except Exception:
                found.append(None)
    return found


def rules_tag(u, lexicon, tokens):
    """Réutilise tag_with_lexicon de l'ancien projet avec le lexique voulu."""
    u.BAMBARA_EXTENDED_LEXICON = lexicon
    tags, prev = [], None
    for w in tokens:
        t = u.tag_with_lexicon(w, prev)
        tags.append(t)
        prev = t
    return tags


def read_splits(splits_dir):
    rows = []
    for name in SPLITS:
        p = Path(splits_dir) / f"{name}.jsonl"
        if p.exists():
            part = [json.loads(l) for l in open(p, encoding="utf-8")]
            rows += part
            if name == "test_in":      # test_in_norm (minuscules, sans ponctuation) a aussi besoin d'étiquettes
                from src.evaluation.normalize import make_normalized_testset
                rows += make_normalized_testset(part)
    return rows


def compare_with_conll(conll_path, rows, sources):
    """Accord (par jeton) de chaque source avec le CoNLL, sur les phrases dont
    les jetons sont identiques. N'affiche que des mots isolés, jamais de phrases."""
    from src.data.preprocess import key
    by_key = {}
    for i, r in enumerate(rows):
        by_key.setdefault(key("".join(r["tokens"])), i)
    sents, cur = [], []
    for line in open(conll_path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if cur:
                sents.append(cur)
                cur = []
        elif not line.startswith("#"):
            cur.append(tuple(line.split("\t")[:2]))
    if cur:
        sents.append(cur)
    res, changed = {}, {}
    for src, tagsets in sources.items():
        n_sent = n_tok = agree = 0
        diff = collections.Counter()
        for s in sents:
            i = by_key.get(key("".join(t for t, _ in s)))
            if i is None or [t for t, _ in s] != rows[i]["tokens"]:
                continue
            n_sent += 1
            for (w, old), new in zip(s, tagsets[i]):
                n_tok += 1
                if old == new:
                    agree += 1
                else:
                    diff[(w.lower(), old, new)] += 1
        res[src] = {"phrases_comparables": n_sent, "jetons": n_tok,
                    "accord": round(agree / max(n_tok, 1), 4)}
        changed[src] = [(f"{w} {o}->{n}", c) for (w, o, n), c in diff.most_common(12)]
    return res, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-project", required=True)
    ap.add_argument("--checkpoint", default=None, help="bambara_pos_best.pth (source bilstm)")
    ap.add_argument("--conll", default=None, help="CoNLL de l'ancien projet, pour vérifier")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="data/tags")
    ap.add_argument("--fix-lexicon", action="append", default=[], metavar="MOT=ETIQUETTE",
                    help="corrige une entrée du lexique révisé, ex. --fix-lexicon bɛ=AUX "
                         "(notée dans report.json ; répétable)")
    a = ap.parse_args()

    sys.path.insert(0, a.pos_project)
    u = importlib.import_module("bambara_pos_utils")
    try:
        import torch
        torch.set_num_threads(1)           # ne pas gêner un entraînement en cours
    except ImportError:
        pass

    lex = lexicon_versions(Path(a.pos_project) / "bambara_pos_utils.py")
    lex = [x for x in lex if x]
    print(f"définitions du lexique trouvées : {len(lex)} "
          f"(tailles : {[len(x) for x in lex]})")
    lex_v1, lex_v2 = (lex[0], lex[-1]) if len(lex) >= 2 else (None, lex[-1])
    if lex_v2 != u.BAMBARA_EXTENDED_LEXICON:
        print("ATTENTION : la dernière définition littérale diffère du lexique importé ; "
              "on utilise celui importé")
        lex_v2 = dict(u.BAMBARA_EXTENDED_LEXICON)
    lex_v2_orig = dict(lex_v2)
    fixes = {}
    for item in a.fix_lexicon:
        w, _, tag = item.partition("=")
        if tag not in TAGSET_11:
            raise SystemExit(f"étiquette inconnue dans --fix-lexicon : {item!r} (attendu : {TAGSET_11})")
        fixes[w.lower()] = (lex_v2_orig.get(w.lower()), tag)
        lex_v2_orig[w.lower()] = tag
    if fixes:
        print("corrections du lexique v2 :", {w: f"{old}->{new}" for w, (old, new) in fixes.items()})

    rows = read_splits(a.splits)
    for r in rows:
        if "|" in r["bam"]:
            raise ValueError(f"« | » dans le texte {r['id']} : à traiter avant d'étiqueter")
        sp = token_spans(r["bam"])
        r["spans"] = sp
        r["tokens"] = [r["bam"][s:e] for s, e in sp]
        if r["tokens"] != u.bamanankan_tokenizer(r["bam"]):
            raise AssertionError(f"tokenisation différente de l'ancien projet : {r['id']}")
    print(f"{len(rows)} phrases bambara à étiqueter")

    sources = {}
    if lex_v1 is not None:
        sources["rules_v1"] = [rules_tag(u, lex_v1, r["tokens"]) for r in rows]
    sources["rules_v2"] = [rules_tag(u, lex_v2_orig, r["tokens"]) for r in rows]
    u.BAMBARA_EXTENDED_LEXICON = lex_v2_orig
    if a.checkpoint:
        device = torch.device("cpu")
        model, w2i, _ = u.load_checkpoint(a.checkpoint, device)
        id2label = u.id2label
        sources["bilstm"] = []
        for r in rows:
            if not r["tokens"]:
                sources["bilstm"].append([])
                continue
            out = u.predict_hybrid(r["tokens"], model, w2i, id2label, lex_v2_orig, device)
            sources["bilstm"].append([t if t != "<PAD>" else "NOM" for _, t in out])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"lexicon_fixes": {w: {"avant": old, "après": new} for w, (old, new) in fixes.items()}}
    for name, tagsets in sources.items():
        cnt = collections.Counter(t for ts in tagsets for t in ts)
        total = sum(cnt.values())
        report[name] = {t: round(c / total, 4) for t, c in cnt.most_common()}
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r, ts in zip(rows, tagsets):
                f.write(json.dumps({"id": r["id"], "tokens": r["tokens"],
                                    "spans": r["spans"], "tags": ts},
                                   ensure_ascii=False) + "\n")
        print(f"écrit {out / (name + '.jsonl')} | répartition : "
              + ", ".join(f"{t} {100*p:.1f}%" for t, p in list(report[name].items())[:6]) + " …")
    if a.conll:
        res, changed = compare_with_conll(a.conll, rows, {k: v for k, v in sources.items()})
        report["accord_conll"] = res
        for k in res:
            print(f"accord avec le CoNLL | {k:<9} {res[k]}")
            print("   principaux écarts (mot ancien->nouveau) :", changed[k][:8])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
