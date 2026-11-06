"""Entraîne la baseline (sans grammaire) et l'évalue.

Exemples (depuis la racine du projet) :
  python -m src.training.train_baseline --direction fr2bam --benchmark
  python -m src.training.train_baseline --direction fr2bam --limit 2000 --epochs 2 --eval-limit 100
  python -m src.training.train_baseline --direction fr2bam --fraction 1.0 --seed 0
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import yaml

from src.data.split_dataset import nested_subsample
from src.evaluation.evaluate import evaluate_model, fields, load_testsets
from src.models.baseline_mt import (SPTokenizer, build_model, count_params,
                                    train_tokenizer, translate)
from src.training.trainer import fit
from src.utils.logging import append_run, get_logger
from src.utils.reproducibility import set_seed


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--direction", choices=["fr2bam", "bam2fr"], required=True)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug : n phrases d'entraînement")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--threads", type=int, default=0,
                    help="fils de calcul (0 = tous les cœurs logiques)")
    ap.add_argument("--benchmark", action="store_true",
                    help="mesure la vitesse puis s'arrête")
    ap.add_argument("--out", default="results/metrics")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.epochs:
        cfg["training"]["epochs"] = a.epochs
    if a.eval_limit is not None:
        cfg["eval"]["eval_limit"] = a.eval_limit
    run_id = f"baseline_{a.direction}_f{a.fraction}_s{a.seed}"
    log = get_logger(run_id, f"{a.out}/logs/{run_id}.log")
    set_seed(a.seed)
    torch.set_num_threads(a.threads or os.cpu_count() or 4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"{run_id} | appareil : {device} | fils : {torch.get_num_threads()}")

    train_all = read_jsonl(f"{a.splits}/train_bay.jsonl")
    dev = read_jsonl(f"{a.splits}/dev.jsonl")

    # Tokeniseur : appris UNE fois sur tout train_bay (les deux langues).
    tdir = Path(cfg["tokenizer"]["dir"])
    if not (tdir / "spm.model").exists():
        log.info("entraînement du tokeniseur SentencePiece...")
        texts = [r["fr"] for r in train_all] + [r["bam"] for r in train_all]
        train_tokenizer(texts, tdir, cfg["tokenizer"]["vocab_size"])
    tok = SPTokenizer.load(tdir)

    train = nested_subsample(train_all, a.fraction, a.seed)
    if a.limit:
        train = train[:a.limit]
    src_f, ref_f = fields(a.direction)
    max_len = cfg["training"]["max_len"]

    def to_pairs(recs):
        pairs = [(tok.encode(r[src_f]), tok.encode(r[ref_f])) for r in recs]
        return [(s, t) for s, t in pairs if len(s) <= max_len and len(t) <= max_len]

    tr_pairs, dv_pairs = to_pairs(train), to_pairs(dev[:1000])
    log.info(f"train : {len(tr_pairs)} paires (sur {len(train)}) | dev : {len(dv_pairs)}")

    model = build_model(cfg["model"], tok.vocab_size, max_len).to(device)
    log.info(f"paramètres : {count_params(model)/1e6:.1f} M")
    rng = random.Random(a.seed)

    if a.benchmark:
        _, info = fit(model, tr_pairs, dv_pairs, cfg, rng, log, device, benchmark_steps=20)
        log.info(f"vitesse : {info['sec_per_step']:.2f} s/pas | "
                 f"{info['batches_per_epoch']} pas/époque | "
                 f"≈ {info['est_epoch_min']:.1f} min par époque")
        return

    t0 = time.time()
    state, hist = fit(model, tr_pairs, dv_pairs, cfg, rng, log, device, a.max_minutes)
    train_min = (time.time() - t0) / 60
    model.load_state_dict(state)
    ckpt_dir = Path(a.out) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "config": cfg, "run_id": run_id},
               ckpt_dir / f"{run_id}.pt")

    # Évaluation sur les trois jeux de test (éventuellement un sous-ensemble).
    lim = cfg["eval"]["eval_limit"]
    tests = {k: (v[:lim] if lim else v) for k, v in load_testsets(a.splits).items()}
    t1 = time.time()
    rows, hyps = evaluate_model(
        lambda xs: translate(model, tok, xs, cfg["eval"]["beam"], max_len),
        tests, a.direction)
    eval_min = (time.time() - t1) / 60
    for r in rows:
        log.info(f"{r['testset']:<13} n={r['n']:<5} chrF++={r['chrf']:<6} BLEU={r['bleu']}")

    hdir = Path(a.out) / "hyps"
    hdir.mkdir(parents=True, exist_ok=True)
    with open(hdir / f"{run_id}.jsonl", "w", encoding="utf-8") as f:
        for name, hs in hyps.items():
            for rec, h in zip(tests[name], hs):
                f.write(json.dumps({"set": name, "id": rec["id"], "hyp": h,
                                    "ref": rec[ref_f]}, ensure_ascii=False) + "\n")
    for r in rows:
        append_run({"run_id": run_id, "method": "baseline", "model": "small",
                    "direction": a.direction, "fraction": a.fraction, "seed": a.seed,
                    "n_train": len(tr_pairs), "epochs_run": len(hist),
                    "best_dev_loss": round(min(h["dev_loss"] for h in hist), 4),
                    "train_min": round(train_min, 1), "eval_min": round(eval_min, 1),
                    "params_M": round(count_params(model) / 1e6, 1), **r},
                   f"{a.out}/runs.jsonl")
    log.info(f"terminé : entraînement {train_min:.1f} min, évaluation {eval_min:.1f} min")


if __name__ == "__main__":
    main()
