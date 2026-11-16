"""Fine-tuning de NLLB (CPU) et évaluation, reprenable.

Ordre conseillé (depuis la racine du projet) :
  python -m src.training.train_nllb --check                       # tokeniseur : aller-retour, jetons inconnus
  python -m src.training.train_nllb --direction fr2bam --benchmark   # vitesse + mémoire réelles
  python -m src.training.train_nllb --direction fr2bam --zero-shot   # NLLB sans entraînement (repère)
  python -m src.training.train_nllb --direction fr2bam               # fine-tuning (relancer = reprendre)
"""
import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import torch
import yaml

from src.data.split_dataset import nested_subsample
from src.evaluation.evaluate import evaluate_model, fields, load_testsets
from src.models.nllb import (LANG, NllbCodec, TagAwareNoRepeat, apply_freeze, bar_counts,
                             build_keep_ids, check_tokenizer, load_keep_ids, load_pretrained,
                             load_trainable, merge_keep_ids, save_keep_ids, save_trainable,
                             translate_nllb, trim_vocab)
from src.pos.tagged import strip_any
from src.pos.tagged_data import (available_sources, check_tagged, entries_for, load_tag_source,
                                 tag_records, tag_stats)
from src.training.nllb_trainer import benchmark_nllb, dev_loss_nllb, fit_nllb, tag_head_accuracy
from src.utils.logging import append_run, get_logger
from src.utils.reproducibility import set_seed


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def all_texts(splits_dir):
    """Tous les textes des splits (les deux langues) : sert à choisir les jetons."""
    fr, bam = [], []
    for p in sorted(Path(splits_dir).glob("*.jsonl")):
        for r in read_jsonl(p):
            fr.append(r["fr"])
            bam.append(r["bam"])
    return {LANG["fr"]: fr, LANG["bam"]: bam}


def tagged_vocab_texts(splits_dir, tags_dir, style="compact"):
    """Textes bambara étiquetés par TOUTES les sources disponibles (+ test_in_norm) : on garde
    les sous-mots des étiquettes quelle que soit la source utilisée ensuite."""
    from src.evaluation.evaluate import load_testsets
    recs = []
    for p in sorted(Path(splits_dir).glob("*.jsonl")):
        recs += read_jsonl(p)
    recs += load_testsets(splits_dir)["test_in_norm"]
    out, srcs = [], available_sources(tags_dir)
    if not srcs:
        raise SystemExit(f"aucune source d'étiquettes dans {tags_dir}")
    for s in srcs:
        tm = load_tag_source(s, tags_dir)
        out += [r["bam"] for r in tag_records(recs, tm, style=style)]
    return out, srcs


def encode_pairs_mt(codec, recs, direction, max_len, tag_map, tag_index):
    """Multitâche : texte NON étiqueté ; chaque paire porte en plus l'étiquette de chaque
    sous-mot bambara (côté cible « dec » pour fr2bam, côté source « enc » pour bam2fr)."""
    src_f, tgt_f = fields(direction)
    ent = entries_for(recs, tag_map)
    if direction == "fr2bam":
        src = codec.encode([r[src_f] for r in recs], LANG[src_f])
        tgt_tl = codec.encode_with_tags([r[tgt_f] for r in recs], LANG[tgt_f], ent, tag_index)
        trip = [(s, t, ("dec", tl)) for s, (t, tl) in zip(src, tgt_tl)]
    else:
        src_tl = codec.encode_with_tags([r[src_f] for r in recs], LANG[src_f], ent, tag_index)
        tgt = codec.encode([r[tgt_f] for r in recs], LANG[tgt_f])
        trip = [(s, t, ("enc", tl)) for (s, tl), t in zip(src_tl, tgt)]
    pairs = [p for p in trip if len(p[0]) <= max_len and len(p[1]) <= max_len]
    return pairs, len(recs) - len(pairs)


def encode_pairs(codec, recs, direction, max_len):
    src_f, tgt_f = fields(direction)
    sc, tc = LANG[src_f], LANG[tgt_f]
    src = codec.encode([r[src_f] for r in recs], sc)
    tgt = codec.encode([r[tgt_f] for r in recs], tc)
    pairs = [(s, t) for s, t in zip(src, tgt) if len(s) <= max_len and len(t) <= max_len]
    return pairs, len(recs) - len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nllb.yaml")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--direction", choices=["fr2bam", "bam2fr"], default="fr2bam")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug : n phrases d'entraînement")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="temps de calcul max (hors veille) puis pause reprenable")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto : GPU s'il y en a un, sinon processeur")
    ap.add_argument("--freeze", choices=["none", "encoder", "decoder"], default=None)
    ap.add_argument("--train-embed", choices=["yes", "no"], default=None)
    ap.add_argument("--optim", choices=["adamw", "adafactor"], default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="diagnostic du tokeniseur puis arrêt")
    ap.add_argument("--benchmark", action="store_true", help="mesure la vitesse puis arrêt")
    ap.add_argument("--zero-shot", action="store_true", help="évalue NLLB sans entraînement")
    ap.add_argument("--dev-loss-only", action="store_true",
                    help="mesure la perte de validation du modèle de départ (quelques minutes) puis arrêt")
    ap.add_argument("--rebuild-vocab", action="store_true")
    ap.add_argument("--method", choices=["baseline", "interleaved", "tags_input", "multitask"],
                    default="baseline",
                    help="baseline : sans étiquettes | interleaved : fr->bam, cible étiquetée mot|ETIQ| | "
                         "tags_input : bam->fr, source étiquetée | multitask : textes inchangés + tête "
                         "d'étiquettes auxiliaire (décodeur si fr->bam, encodeur si bam->fr)")
    ap.add_argument("--aux-weight", type=float, default=0.3,
                    help="multitask : poids de la perte d'étiquettes (hyperparamètre à explorer)")
    ap.add_argument("--tags", default=None,
                    help="source d'étiquettes : rules_v1 rules_v2 bilstm random noise10 noise30 noise50 expert expert_fine")
    ap.add_argument("--tags-dir", default="data/tags")
    ap.add_argument("--tag-format", choices=["compact", "closed"], default="compact",
                    help="compact : mot|N (1 lettre, sans barre fermante, ponctuation non étiquetée, "
                         "x2,3 la longueur) | closed : mot|NOM| (x4,3, ancien format)")
    ap.add_argument("--max-len", type=int, default=None,
                    help="longueur max en sous-mots (défaut : config ; 256 pour les méthodes étiquetées)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-save-final", action="store_true",
                    help="ne garde PAS les poids entraînés (gardés par défaut, avant l'évaluation)")
    ap.add_argument("--weights", default=None,
                    help="évalue des poids déjà entraînés, sans entraîner (étude du décodage)")
    ap.add_argument("--eval-sets", default=None,
                    help="jeux de test à évaluer, séparés par des virgules (défaut : les trois)")
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--no-repeat-ngram", type=int, default=None,
                    help="interdit de répéter un n-gramme de sous-mots (0 = désactivé)")
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--length-penalty", type=float, default=None)
    ap.add_argument("--keep-ckpt", action="store_true",
                    help="garde les fichiers de reprise (≈ 3 Go) après la fin du run")
    ap.add_argument("--out", default="results/nllb")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    t = cfg["training"]
    for k, v in (("epochs", a.epochs), ("lr", a.lr), ("max_tokens", a.max_tokens),
                 ("accum", a.accum), ("optim", a.optim)):
        if v is not None:
            t[k] = v
    if a.method == "interleaved" and a.direction != "fr2bam":
        raise SystemExit("--method interleaved : les étiquettes sont dans la cible bambara, donc --direction fr2bam")
    if a.method == "tags_input" and a.direction != "bam2fr":
        raise SystemExit("--method tags_input : les étiquettes sont dans la source bambara, donc --direction bam2fr")
    if a.method != "baseline" and not a.tags:
        raise SystemExit(f"--method {a.method} demande --tags SOURCE")
    tagged = a.method in ("interleaved", "tags_input")      # étiquettes DANS le texte
    multitask = a.method == "multitask"
    t["max_len"] = a.max_len or (256 if tagged else t["max_len"])
    t["aux_weight"] = a.aux_weight if multitask else 0.0
    freeze = a.freeze or cfg["freeze"]
    train_embed = (a.train_embed == "yes") if a.train_embed else cfg["train_embed"]
    if a.eval_limit is not None:
        cfg["eval"]["eval_limit"] = a.eval_limit

    ev = cfg["eval"]
    beam = a.beam or ev["beam"]
    nr = a.no_repeat_ngram if a.no_repeat_ngram is not None else ev.get("no_repeat_ngram_size", 0)
    rp = a.repetition_penalty or ev.get("repetition_penalty", 1.0)
    lp = a.length_penalty or ev.get("length_penalty", 1.0)
    gen = {k: v for k, v in (("no_repeat_ngram_size", nr), ("repetition_penalty", rp),
                             ("length_penalty", lp)) if v not in (0, 1.0)}
    lim = ev["eval_limit"]
    dec_tag = f"b{beam}_nr{nr}_rp{rp:g}_lp{lp:g}_n{lim}"
    if a.zero_shot:
        tag = f"zeroshot_{dec_tag}"
    elif a.weights:
        tag = f"decode_{Path(a.weights).stem[-30:]}_{dec_tag}"
    else:
        tag = f"{freeze}"
    if tagged or multitask:
        tag = f"{tag}_{a.method}-{a.tags}" if (a.zero_shot or a.weights) else f"{a.method}-{a.tags}-{freeze}"
    run_id = f"nllb_{a.direction}_{tag}_f{a.fraction}_s{a.seed}"
    log = get_logger(run_id, f"{a.out}/logs/{run_id}.log")
    set_seed(a.seed)
    torch.set_num_threads(a.threads or os.cpu_count() or 4)
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda demandé mais aucun GPU visible")
    log.info(f"{run_id} | appareil : {device} | fils : {torch.get_num_threads()}")

    # --- tokeniseur + modèle ---
    tok, model = load_pretrained(cfg["model_name"])
    codec = NllbCodec(tok, max_len=t["max_len"])
    base_kp = Path(cfg["keep_ids"])
    tag_kp = Path(cfg.get("keep_ids_tagged") or str(base_kp).replace(".json", "_tagged.json"))
    kp = tag_kp.with_name(f"{tag_kp.stem}_{a.tag_format}.json") if tagged else base_kp
    style = a.tag_format
    if a.check:
        recs = read_jsonl(f"{a.splits}/dev.jsonl")[:300]
        rep = check_tokenizer(codec, {"fr": [r["fr"] for r in recs], "bam": [r["bam"] for r in recs]})
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        if tagged:
            tm = load_tag_source(a.tags, a.tags_dir)
            rep2 = check_tagged(codec, [r["bam"] for r in recs],
                                [r["bam"] for r in tag_records(recs, tm, style=style)], t["max_len"], style)
            print(f"--- texte étiqueté ({a.tags}) ---")
            print(json.dumps(rep2, ensure_ascii=False, indent=1))
        return

    if a.rebuild_vocab or not kp.exists():
        log.info("construction de la liste de jetons à garder (tous les textes des splits)...")
        if tagged:
            texts, srcs = tagged_vocab_texts(a.splits, a.tags_dir, style)
            keep = merge_keep_ids(load_keep_ids(base_kp, cfg["model_name"]),
                                  build_keep_ids(codec, {LANG["bam"]: texts}))
            log.info(f"jetons des étiquettes ajoutés pour les sources : {srcs}")
        else:
            keep = build_keep_ids(codec, all_texts(a.splits))
        save_keep_ids(kp, keep, cfg["model_name"])
    keep = load_keep_ids(kp, cfg["model_name"])
    codec.set_keep(keep)
    n0 = sum(p.numel() for p in model.parameters())
    trim_vocab(model, keep)
    n1 = sum(p.numel() for p in model.parameters())
    log.info(f"vocabulaire : {len(keep)} jetons gardés | paramètres {n0/1e6:.0f} M -> {n1/1e6:.0f} M")

    # --- données ---
    train_all = read_jsonl(f"{a.splits}/train_bay.jsonl")
    dev = read_jsonl(f"{a.splits}/dev.jsonl")[:1000]
    train = nested_subsample(train_all, a.fraction, a.seed)
    if a.limit:
        train = train[:a.limit]
    tag_map = load_tag_source(a.tags, a.tags_dir) if tagged else None
    if tagged:                                   # cible (interleaved) ou source (tags_input) étiquetée
        train, dev = tag_records(train, tag_map, style=style), tag_records(dev, tag_map, style=style)
    tag_index = None
    if multitask:
        tag_map = load_tag_source(a.tags, a.tags_dir)
        tag_index = {x: i for i, x in enumerate(sorted({x for e in tag_map.values() for x in e[2]}))}
        side = "dec" if a.direction == "fr2bam" else "enc"
        if (side == "dec" and freeze == "decoder") or (side == "enc" and freeze == "encoder"):
            raise SystemExit(f"multitask : la tête d'étiquettes est du côté {side}, ce côté ne doit pas être gelé "
                             f"(--freeze none)")
        tr_pairs, drop_tr = encode_pairs_mt(codec, train, a.direction, t["max_len"], tag_map, tag_index)
        dv_pairs, _ = encode_pairs_mt(codec, dev, a.direction, t["max_len"], tag_map, tag_index)
        model.tag_head = torch.nn.Linear(model.config.d_model, len(tag_index))
        model.tag_side = side
        log.info(f"multitask : tête sur le {'décodeur' if side == 'dec' else 'encodeur'}, "
                 f"{len(tag_index)} étiquettes, poids {t['aux_weight']}")
    else:
        tr_pairs, drop_tr = encode_pairs(codec, train, a.direction, t["max_len"])
        dv_pairs, _ = encode_pairs(codec, dev, a.direction, t["max_len"])
    if codec.n_oov:
        raise RuntimeError(f"{codec.n_oov} jetons hors liste : relance avec --rebuild-vocab")
    log.info(f"train : {len(tr_pairs)} paires ({drop_tr} trop longues écartées) | dev : {len(dv_pairs)}")

    model.to(device)                             # après la tête multitâche, avant l'optimiseur
    trainable, total, frozen = apply_freeze(model, freeze, train_embed)
    log.info(f"gel : {freeze} | embeddings entraînés : {train_embed} | "
             f"entraînable {trainable/1e6:.0f} M / {total/1e6:.0f} M")

    if a.benchmark:
        info = benchmark_nllb(model, tr_pairs, t, device, frozen)
        log.info(f"BENCHMARK entraînement : {info}")
        src_f, tgt_f = fields(a.direction)
        sample = [r[src_f] for r in dev[:16]]
        t1 = time.monotonic()
        translate_nllb(model, codec, sample, LANG[src_f], LANG[tgt_f],
                       beam, t["max_len"], batch_size=8, gen=gen)
        per = (time.monotonic() - t1) / len(sample)
        log.info(f"BENCHMARK traduction : {per:.2f} s/phrase -> 3 x 500 phrases ≈ {per*1500/60:.0f} min")
        return

    if a.dev_loss_only:
        t1 = time.monotonic()
        dl0 = dev_loss_nllb(model, dv_pairs, t["max_tokens"], device)
        log.info(f"PERTE DEV AVANT ENTRAÎNEMENT : {dl0:.3f} ({(time.monotonic()-t1)/60:.1f} min)")
        return

    # --- entraînement (sauf zero-shot) ---
    stop = {"flag": False}

    def _stop(sig, frm):
        stop["flag"] = True
        log.info("signal d'arrêt reçu : sauvegarde puis pause...")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    hist, train_min = [], 0.0
    if a.weights:
        n_w = load_trainable(model, a.weights)
        log.info(f"poids rechargés : {n_w} tenseurs depuis {a.weights}")
    if not a.zero_shot and not a.weights:
        ckpt_dir = Path(a.out) / "ckpt" / run_id
        t0 = time.monotonic()
        status, hist = fit_nllb(model, tr_pairs, dv_pairs, t, a.seed, log, device, ckpt_dir,
                                frozen, a.max_minutes, not a.no_resume, lambda: stop["flag"])
        train_min = (time.monotonic() - t0) / 60
        signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl-C normal pendant l'évaluation
        if status == "paused":
            sys.exit(3)
        if not a.no_save_final:                      # AVANT l'évaluation : jamais perdus
            wp = Path(a.out) / "weights" / f"{run_id}.pt"
            save_trainable(model, wp)
            log.info(f"poids entraînés sauvegardés : {wp}")

    tag_acc = None
    if multitask and not a.zero_shot:
        tag_acc = round(tag_head_accuracy(model, dv_pairs, t["max_tokens"], device), 4)
        log.info(f"précision de la tête d'étiquettes (validation, sous-mots) : {100*tag_acc:.1f} %")

    # --- évaluation ---
    tests = {k: (v[:lim] if lim else v) for k, v in load_testsets(a.splits).items()}
    if a.eval_sets:
        wanted = a.eval_sets.split(",")
        tests = {k: v for k, v in tests.items() if k in wanted}
    if a.method == "tags_input":                 # la source bambara de test est étiquetée comme à l'entraînement
        tests = {k: tag_records(v, tag_map, style=style) for k, v in tests.items()}
    src_f, ref_f = fields(a.direction)
    procs, gen_eval = None, dict(gen)
    if a.method == "interleaved" and nr:         # blocage des répétitions qui ignore les étiquettes
        gen_eval.pop("no_repeat_ngram_size", None)
        procs = [TagAwareNoRepeat(nr, bar_counts(codec), style)]
    raw_out = []

    def translate_fn(xs):
        outs = translate_nllb(model, codec, xs, LANG[src_f], LANG[ref_f], beam, t["max_len"],
                              gen=gen_eval, processors=procs)
        raw_out.extend(outs)
        return [strip_any(o, style) for o in outs] if a.method == "interleaved" else outs

    t1 = time.monotonic()
    rows, hyps = evaluate_model(translate_fn, tests, a.direction, batch_size=16)
    stats, pos = {}, 0
    for name, recs in tests.items():
        if a.method == "interleaved":
            stats[name] = tag_stats(raw_out[pos:pos + len(recs)], style)
        pos += len(recs)
    eval_min = (time.monotonic() - t1) / 60
    for r in rows:
        log.info(f"{r['testset']:<13} n={r['n']:<5} chrF++={r['chrf']:<6} BLEU={r['bleu']}")
    hdir = Path(a.out) / "hyps"
    hdir.mkdir(parents=True, exist_ok=True)
    with open(hdir / f"{run_id}.jsonl", "w", encoding="utf-8") as f:
        for name, hs in hyps.items():
            off = sum(len(tests[k]) for k in list(tests)[:list(tests).index(name)])
            for j, (rec, h) in enumerate(zip(tests[name], hs)):
                row = {"set": name, "id": rec["id"], "hyp": h,
                       "ref": rec[ref_f]}
                if a.method == "interleaved":
                    row["hyp_tagged"] = raw_out[off + j]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for r in rows:
        append_run({"run_id": run_id,
                    "method": "zeroshot" if a.zero_shot else ("decode" if a.weights else "baseline"),
                    "beam": beam, "no_repeat": nr, "rep_pen": rp, "len_pen": lp,
                    "weights": Path(a.weights).name if a.weights else None,
                    "format": a.method, "tags": a.tags, "tag_format": style if tagged else None,
                    "max_len": t["max_len"],
                    "aux_weight": t["aux_weight"] or None, "tag_head_acc_dev": tag_acc,
                    "n_ecartees_trop_longues": drop_tr, **stats.get(r["testset"], {}),
                    "model": "nllb600M", "device": device, "freeze": freeze, "direction": a.direction,
                    "fraction": a.fraction, "seed": a.seed, "n_train": len(tr_pairs),
                    "epochs_run": len(hist),
                    "best_dev_loss": round(min(h["dev_loss"] for h in hist), 4) if hist else None,
                    "train_min": round(train_min, 1), "eval_min": round(eval_min, 1),
                    "params_M": round(total / 1e6), "trainable_M": round(trainable / 1e6), **r},
                   f"{a.out}/runs.jsonl")
    if not a.zero_shot and not a.weights and not a.keep_ckpt:        # résultats déjà écrits : on libère le disque
        for f in (Path(a.out) / "ckpt" / run_id).glob("*.pt"):
            f.unlink()
    log.info(f"terminé : entraînement {train_min:.0f} min, évaluation {eval_min:.0f} min")


if __name__ == "__main__":
    main()
