"""Étape 5b : étiqueteur « expert » entraîné sur CorBaMa (annotation de linguistes).

BiLSTM 2 couches, mot (minuscules) + caractères, entraîné sur CorBaMa, découpé
PAR FICHIER (train/dev/test) pour éviter les fuites entre phrases voisines.
Deux jeux d'étiquettes : coarse (11, ce que le NMT utilisera) et fine (24 + PUNCT,
expérience E3). Tout est LOCAL. Aucune phrase CorBaMa n'est affichée ni copiée :
le rapport ne contient que des chiffres.

Python de l'ancien projet (torch + bs4) :
  PYTHONPATH=. $P/venv/bin/python -m src.pos.train_corbama_tagger --pos-project $P \
      --corbama-dir $P/08_real_data_evaluation/corbama-disamb --fix-lexicon "bɛ=AUX"

Sorties (toutes hors GitHub : data/tags/ et results/tagger/ sont ignorés) :
  results/tagger/<mode>/{model.pt,last.pt,vocab.json,report.json}
  data/tags/expert.jsonl (11 étiquettes) / expert_fine.jsonl (24, + champ tags11)
Le modèle et ces étiquettes sont DÉRIVÉS de CorBaMa : accord du superviseur requis
avant toute publication.
"""
import argparse
import collections
import glob
import importlib
import json
import random
import re
import sys
import time
from pathlib import Path

PUNCT_RE = re.compile(r"^[.,!?'\";:()\[\]]+$")
MAX_CHARS = 24


# ---------------------------------------------------------------- données
def load_docs(u, corbama_dir, max_files=0):
    files = sorted(glob.glob(str(Path(corbama_dir) / "**" / "*.dis.html"), recursive=True))
    if max_files:
        files = files[:max_files]
    docs = []
    for f in files:
        sents = []
        for words, fine, mapped in u.parse_corbama_file(f):
            if words:
                fine = ["PUNCT" if m == "PUNCT" else ft for ft, m in zip(fine, mapped)]
                sents.append((list(words), list(fine), list(mapped)))
        if sents:
            docs.append(sents)
    return docs


def split_docs(docs, seed=42, frac=(0.8, 0.1, 0.1)):
    idx = list(range(len(docs)))
    random.Random(seed).shuffle(idx)
    a, b = int(len(idx) * frac[0]), int(len(idx) * (frac[0] + frac[1]))
    pick = lambda ids: [s for i in ids for s in docs[i]]
    return pick(idx[:a]), pick(idx[a:b]), pick(idx[b:])


def fine_to_coarse(train):
    """fine -> 11 étiquettes, par vote majoritaire sur le train (pas besoin du dico)."""
    c = collections.defaultdict(collections.Counter)
    for _, fine, mapped in train:
        for f, m in zip(fine, mapped):
            c[f][m] += 1
    return {f: cnt.most_common(1)[0][0] for f, cnt in c.items()}


# ---------------------------------------------------------------- modèle
def build_vocab(train, labels_of):
    wc = collections.Counter(w.lower() for words, *_ in train for w in words)
    words = ["<pad>", "<unk>"] + sorted(wc)
    chars = ["<pad>", "<unk>"] + sorted({ch for w in wc for ch in w})
    labels = sorted({t for s in train for t in labels_of(s)})
    return {"words": words, "chars": chars, "labels": labels}


def make_model(nw, nc, nt, torch):
    nn = torch.nn

    class Tagger(nn.Module):
        def __init__(s, ew=100, ec=32, hc=48, h=128, drop=0.3):
            super().__init__()
            s.we = nn.Embedding(nw, ew, padding_idx=0)
            s.ce = nn.Embedding(nc, ec, padding_idx=0)
            s.cl = nn.LSTM(ec, hc, batch_first=True, bidirectional=True)
            s.lstm = nn.LSTM(ew + 2 * hc, h, num_layers=2, batch_first=True,
                             bidirectional=True, dropout=drop)
            s.drop, s.out = nn.Dropout(drop), nn.Linear(2 * h, nt)

        def forward(s, w, c):
            B, T, L = c.shape
            cm = c.view(B * T, L)
            o, _ = s.cl(s.ce(cm))
            mask = cm != 0
            o = o.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values * mask.any(1, keepdim=True)
            x = torch.cat([s.we(w), o.view(B, T, -1)], -1)
            x, _ = s.lstm(s.drop(x))
            return s.out(s.drop(x))

    return Tagger()


def encode(batch_words, vocab_idx, torch, drop_p=0.0, rng=None):
    wi, ci = vocab_idx
    B, T = len(batch_words), max(len(w) for w in batch_words)
    w = torch.zeros(B, T, dtype=torch.long)
    c = torch.zeros(B, T, MAX_CHARS, dtype=torch.long)
    for b, words in enumerate(batch_words):
        for t, tok in enumerate(words):
            low = tok.lower()
            i = wi.get(low, 1)
            if drop_p and rng.random() < drop_p:
                i = 1
            w[b, t] = i
            for k, ch in enumerate(low[:MAX_CHARS]):
                c[b, t, k] = ci.get(ch, 1)
    return w, c


def batches(sents, size, rng=None):
    order = sorted(range(len(sents)), key=lambda i: len(sents[i][0]))
    bs = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(bs)
    return bs


def predict(model, vocab, words_list, torch, size=64):
    wi = {w: i for i, w in enumerate(vocab["words"])}
    ci = {c: i for i, c in enumerate(vocab["chars"])}
    labels = vocab["labels"]
    model.eval()
    out = [None] * len(words_list)
    order = sorted(range(len(words_list)), key=lambda i: len(words_list[i]))
    with torch.no_grad():
        for s in range(0, len(order), size):
            ids = [i for i in order[s:s + size] if words_list[i]]
            for i in order[s:s + size]:
                if not words_list[i]:
                    out[i] = []
            if not ids:
                continue
            w, c = encode([words_list[i] for i in ids], (wi, ci), torch)
            pred = model(w, c).argmax(-1).tolist()
            for r, i in enumerate(ids):
                out[i] = [("PUNCT" if PUNCT_RE.match(tok) and "PUNCT" in labels else labels[pred[r][t]])
                          for t, tok in enumerate(words_list[i])]
    return out


# ---------------------------------------------------------------- évaluation
def evaluate(gold, pred, words, seen):
    n = ok = nu = oku = 0
    for g, p, ws in zip(gold, pred, words):
        for a, b, w in zip(g, p, ws):
            n += 1
            ok += a == b
            if w.lower() not in seen:
                nu += 1
                oku += a == b
    return {"accuracy": round(ok / max(n, 1), 4), "jetons": n,
            "part_mots_inconnus": round(nu / max(n, 1), 4),
            "accuracy_mots_connus": round((ok - oku) / max(n - nu, 1), 4),
            "accuracy_mots_inconnus": round(oku / max(nu, 1), 4)}


def train_one(mode, train, dev, test, args, u, lex_v2, log):
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.results) / mode
    out.mkdir(parents=True, exist_ok=True)
    labels_of = (lambda s: s[2]) if mode == "coarse" else (lambda s: s[1])
    vocab = build_vocab(train, labels_of)
    if "PUNCT" not in vocab["labels"]:
        vocab["labels"].append("PUNCT")
    wi = {w: i for i, w in enumerate(vocab["words"])}
    ci = {c: i for i, c in enumerate(vocab["chars"])}
    li = {t: i for i, t in enumerate(vocab["labels"])}
    model = make_model(len(wi), len(ci), len(li), torch)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log(f"[{mode}] {len(train)} phrases train / {len(dev)} dev / {len(test)} test | "
        f"{len(wi)} mots, {len(ci)} caractères, {len(li)} étiquettes, "
        f"{sum(p.numel() for p in model.parameters())/1e6:.2f} M paramètres")

    def dev_acc():
        pr = predict(model, vocab, [s[0] for s in dev], torch)
        g = [labels_of(s) for s in dev]
        return sum(a == b for x, y in zip(g, pr) for a, b in zip(x, y)) / max(sum(map(len, g)), 1)

    st = {"epoch": 0, "best": -1.0, "bad": 0}
    last, best = out / "last.pt", out / "model.pt"
    if last.exists() and not args.no_resume:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); st = ck["st"]
        log(f"[{mode}] reprise après l'époque {st['epoch']} (meilleure dev {st['best']:.4f})")
    while st["epoch"] < args.epochs and st["bad"] < args.patience:
        t0 = time.monotonic()
        rng = random.Random(args.seed * 1000 + st["epoch"])
        model.train()
        tot = cnt = 0
        for b in batches(train, args.batch, rng):
            ws = [train[i][0] for i in b]
            w, c = encode(ws, (wi, ci), torch, drop_p=0.1, rng=rng)
            y = torch.full(w.shape, -100, dtype=torch.long)
            for r, i in enumerate(b):
                for t, tg in enumerate(labels_of(train[i])):
                    y[r, t] = li[tg]
            loss = torch.nn.functional.cross_entropy(model(w, c).view(-1, len(li)), y.view(-1),
                                                     ignore_index=-100)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); cnt += 1
        da = dev_acc()
        st["epoch"] += 1
        if da > st["best"] + 1e-4:
            st["best"], st["bad"] = da, 0
            torch.save({"model": model.state_dict()}, best)
        else:
            st["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "st": st}, last)
        log(f"[{mode}] époque {st['epoch']:>2} | perte {tot/max(cnt,1):.3f} | dev {da:.4f} "
            f"(meilleure {st['best']:.4f}) | {(time.monotonic()-t0)/60:.1f} min")
    model.load_state_dict(torch.load(best, map_location="cpu")["model"])
    json.dump(vocab, open(out / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    return model, vocab, labels_of, torch


def report_and_tag(mode, model, vocab, labels_of, torch, train, test, f2c, args, u, lex_v2, log):
    from src.pos.accuracy_corbama import score
    from src.pos.build_tags import rules_tag
    seen = {w.lower() for words, *_ in train for w in words}
    words = [s[0] for s in test]
    pred = predict(model, vocab, words, torch)
    rep = {"mode": mode, "phrases_test": len(test), "graine": args.seed}
    gold_own = [labels_of(s) for s in test]
    rep["etiquettes_propres"] = evaluate(gold_own, pred, words, seen)
    pred11 = pred if mode == "coarse" else [[f2c.get(t, "NOM") if t != "PUNCT" else "PUNCT" for t in p] for p in pred]
    gold11 = [s[2] for s in test]
    rep["en_11_etiquettes"] = score(gold11, pred11)
    rep["en_11_etiquettes"].update(evaluate(gold11, pred11, words, seen))
    if lex_v2 is not None:
        rv2 = [rules_tag(u, lex_v2, w) for w in words]
        rep["rules_v2_memes_phrases"] = score(gold11, rv2)
    else:
        log("comparaison aux règles : lexique indisponible (non calculée)")
    # couverture sur le texte cible (Bayelemabaga) : part de jetons connus
    src = Path(args.tags_in)
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    ntok = sum(len(r["tokens"]) for r in rows)
    nseen = sum(t.lower() in seen for r in rows for t in r["tokens"])
    rep["couverture_bayelemabaga"] = {"jetons": ntok, "part_connus_de_CorBaMa_train": round(nseen / ntok, 4)}
    Path(args.results, mode, "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    e = rep["en_11_etiquettes"]
    log(f"[{mode}] TEST (fichiers jamais vus) : accuracy 11 étiq. {100*e['accuracy']:.1f} % "
        f"| hors PUNCT {100*e['accuracy_sans_PUNCT']:.1f} % | mots inconnus {100*e['part_mots_inconnus']:.1f} % "
        f"des jetons (accuracy dessus {100*e['accuracy_mots_inconnus']:.1f} %)")
    if "rules_v2_memes_phrases" in rep:
        r = rep["rules_v2_memes_phrases"]
        log(f"[{mode}] mêmes phrases, rules_v2 : {100*r['accuracy']:.1f} % (hors PUNCT {100*r['accuracy_sans_PUNCT']:.1f} %)")
    if mode == "fine":
        log(f"[{mode}] accuracy sur les 24+1 étiquettes fines : {100*rep['etiquettes_propres']['accuracy']:.1f} %")
    log(f"[{mode}] couverture : {100*rep['couverture_bayelemabaga']['part_connus_de_CorBaMa_train']:.1f} % des jetons "
        f"de Bayelemabaga existent dans CorBaMa-train")
    # étiquetage du corpus
    pr = predict(model, vocab, [r["tokens"] for r in rows], torch)
    name = "expert" if mode == "coarse" else "expert_fine"
    with open(Path(args.tags_out) / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r, p in zip(rows, pr):
            d = {"id": r["id"], "tokens": r["tokens"], "spans": r["spans"], "tags": p}
            if mode == "fine":
                d["tags11"] = [f2c.get(t, "NOM") if t != "PUNCT" else "PUNCT" for t in p]
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    log(f"[{mode}] écrit {Path(args.tags_out) / (name + '.jsonl')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-project", required=True)
    ap.add_argument("--corbama-dir", required=True)
    ap.add_argument("--mode", choices=["coarse", "fine", "both"], default="both")
    ap.add_argument("--fix-lexicon", action="append", default=[])
    ap.add_argument("--tags-in", default="data/tags/rules_v2.jsonl", help="jetons de Bayelemabaga à étiqueter")
    ap.add_argument("--tags-out", default="data/tags")
    ap.add_argument("--results", default="results/tagger")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=0, help="essai rapide : n premiers fichiers")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.pos_project)
    u = importlib.import_module("bambara_pos_utils")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    Path(args.tags_out).mkdir(parents=True, exist_ok=True)

    from src.pos.build_tags import lexicon_versions
    from src.pos.noise import TAGSET_11
    lex_v2 = None
    try:
        lex_v2 = dict(u.BAMBARA_EXTENDED_LEXICON)
        for item in args.fix_lexicon:
            w, _, tag = item.partition("=")
            if tag not in TAGSET_11:
                raise SystemExit(f"étiquette inconnue : {item!r}")
            lex_v2[w.lower()] = tag
    except AttributeError:
        lex_v2 = None

    docs = load_docs(u, args.corbama_dir, args.max_files)
    train, dev, test = split_docs(docs, seed=42)       # découpage FIXE, indépendant de --seed
    log(f"CorBaMa : {len(docs)} fichiers -> train {len(train)} / dev {len(dev)} / test {len(test)} phrases")
    f2c = fine_to_coarse(train)
    for mode in (["coarse", "fine"] if args.mode == "both" else [args.mode]):
        model, vocab, labels_of, torch = train_one(mode, train, dev, test, args, u, lex_v2, log)
        report_and_tag(mode, model, vocab, labels_of, torch, train, test, f2c, args, u, lex_v2, log)
    log("terminé. Modèles et étiquettes dérivés de CorBaMa : NE PAS publier sans l'accord du superviseur.")


if __name__ == "__main__":
    main()
