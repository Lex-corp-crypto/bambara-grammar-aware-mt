"""Précision de chaque source d'étiquettes contre CorBaMa (annotation de
linguistes), ramenée aux 11 étiquettes. C'est l'axe « vraie qualité » de E2.

Local uniquement, n'affiche QUE des chiffres (jamais de phrases ni de mots).
Python de l'ancien projet (torch + bs4 + scikit-learn) :

  PYTHONPATH=. $P/venv/bin/python -m src.pos.accuracy_corbama --pos-project $P \
     --checkpoint $P/06_final_training_and_inference/models/bambara_pos_best.pth \
     --corbama-dir $P/08_real_data_evaluation/corbama-disamb --fix-lexicon bɛ=AUX

Réserves à garder dans le mémoire :
  - le lexique révisé (rules_v2, bilstm) a été confronté au vocabulaire de
    CorBaMa : sa précision ici est donc OPTIMISTE (non indépendante) ;
  - rules_v1 est indépendant de CorBaMa ;
  - le mapping fin -> 11 étiquettes (CORBAMA_TAG_MAPPING) est fait main.
"""
import argparse
import collections
import glob
import importlib
import json
import sys
from pathlib import Path

from src.pos.build_tags import lexicon_versions, rules_tag
from src.pos.noise import TAGSET_11, corrupt_tags, random_tags, sentence_rng


def score(gold, preds):
    n = ok = n_np = ok_np = 0
    per = collections.defaultdict(lambda: [0, 0, 0])      # tp, fp, fn
    conf = collections.Counter()
    for g, p in zip(gold, preds):
        for a, b in zip(g, p):
            n += 1
            ok += a == b
            if a != "PUNCT":
                n_np += 1
                ok_np += a == b
            if a == b:
                per[a][0] += 1
            else:
                per[b][1] += 1
                per[a][2] += 1
                conf[(a, b)] += 1
    f1 = {}
    for t, (tp, fp, fn) in per.items():
        d = 2 * tp + fp + fn
        f1[t] = round(2 * tp / d, 3) if d else 0.0
    return {"jetons": n, "accuracy": round(ok / max(n, 1), 4),
            "accuracy_sans_PUNCT": round(ok_np / max(n_np, 1), 4),
            "f1_par_etiquette": dict(sorted(f1.items())),
            "principales_confusions": [(f"{a}->{b}", c) for (a, b), c in conf.most_common(6)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-project", required=True)
    ap.add_argument("--corbama-dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--fix-lexicon", action="append", default=[])
    ap.add_argument("--max-files", type=int, default=0, help="debug : n premiers fichiers")
    ap.add_argument("--out", default="data/tags/accuracy_corbama.json")
    a = ap.parse_args()

    sys.path.insert(0, a.pos_project)
    u = importlib.import_module("bambara_pos_utils")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    lexs = [x for x in lexicon_versions(Path(a.pos_project) / "bambara_pos_utils.py") if x]
    lex_v1 = lexs[0] if len(lexs) >= 2 else None
    lex_v2 = dict(u.BAMBARA_EXTENDED_LEXICON)
    for item in a.fix_lexicon:
        w, _, tag = item.partition("=")
        if tag not in TAGSET_11:
            raise SystemExit(f"étiquette inconnue : {item!r}")
        lex_v2[w.lower()] = tag

    files = sorted(glob.glob(str(Path(a.corbama_dir) / "**" / "*.dis.html"), recursive=True))
    if a.max_files:
        files = files[:a.max_files]
    sents = []
    for f in files:
        sents += [(w, m) for w, _, m in u.parse_corbama_file(f) if w]
    words = [w for w, _ in sents]
    gold = [m for _, m in sents]
    print(f"CorBaMa : {len(files)} fichiers, {len(sents)} phrases, {sum(map(len, gold))} jetons")

    preds = {}
    if lex_v1 is not None:
        preds["rules_v1"] = [rules_tag(u, lex_v1, w) for w in words]
    preds["rules_v2"] = [rules_tag(u, lex_v2, w) for w in words]
    if a.checkpoint:
        import torch
        dev = torch.device("cpu")
        model, w2i, _ = u.load_checkpoint(a.checkpoint, dev)
        preds["bilstm"] = [[t if t != "<PAD>" else "NOM" for _, t in
                            u.predict_hybrid(w, model, w2i, u.id2label, lex_v2, dev)] if w else []
                           for w in words]
    base = preds["rules_v2"]
    for name, rate in (("noise10", .10), ("noise30", .30), ("noise50", .50)):
        preds[name] = [corrupt_tags(t, rate, sentence_rng(f"cb:{i}")) for i, t in enumerate(base)]
    preds["random"] = [random_tags(len(t), sentence_rng(f"cb:{i}")) for i, t in enumerate(base)]

    res = {k: score(gold, v) for k, v in preds.items()}
    for k, r in res.items():
        indep = {"rules_v1": "indépendant de CorBaMa", "rules_v2": "NON indépendant (lexique révisé avec CorBaMa)",
                 "bilstm": "NON indépendant (lexique révisé avec CorBaMa)"}.get(k, "dérivé de rules_v2")
        print(f"{k:<9} accuracy {100*r['accuracy']:5.1f}% | hors PUNCT {100*r['accuracy_sans_PUNCT']:5.1f}% | {indep}")
        print(f"          confusions : {r['principales_confusions'][:4]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("écrit", a.out)


if __name__ == "__main__":
    main()
