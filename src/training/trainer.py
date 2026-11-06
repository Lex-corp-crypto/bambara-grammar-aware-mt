"""Boucle d'entraînement commune à la baseline et aux variantes grammaticales."""
import math
import time

import torch
import torch.nn.functional as F

from src.models.baseline_mt import BOS, PAD


def make_batches(lengths, max_tokens, rng=None, chunk=2000):
    """Regroupe les phrases de longueurs proches (moins de remplissage, donc
    plus rapide sur CPU), avec un budget de jetons par lot."""
    idx = list(range(len(lengths)))
    if rng is not None:
        rng.shuffle(idx)
    batches = []
    for c in range(0, len(idx), chunk):
        cur, mx = [], 0
        for i in sorted(idx[c:c + chunk], key=lambda j: lengths[j]):
            new_mx = max(mx, lengths[i])
            if cur and new_mx * (len(cur) + 1) > max_tokens:
                batches.append(cur)
                cur, new_mx = [], lengths[i]
            cur.append(i)
            mx = new_mx
        if cur:
            batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def collate(pairs, device):
    """pairs : liste de (ids source, ids cible avec EOS)."""
    n = len(pairs)
    ls, lt = max(len(s) for s, _ in pairs), max(len(t) for _, t in pairs)
    src = torch.full((n, ls), PAD, dtype=torch.long)
    dec_in = torch.full((n, lt), PAD, dtype=torch.long)
    labels = torch.full((n, lt), -100, dtype=torch.long)
    for r, (s, t) in enumerate(pairs):
        src[r, :len(s)] = torch.tensor(s)
        dec_in[r, 0] = BOS
        if len(t) > 1:
            dec_in[r, 1:len(t)] = torch.tensor(t[:-1])
        labels[r, :len(t)] = torch.tensor(t)
    return (src.to(device), (src != PAD).long().to(device),
            dec_in.to(device), labels.to(device))


def batch_loss(model, batch, label_smoothing=0.0):
    src, mask, dec_in, labels = batch
    logits = model(input_ids=src, attention_mask=mask,
                   decoder_input_ids=dec_in).logits
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                           ignore_index=-100, label_smoothing=label_smoothing)


@torch.no_grad()
def dev_loss(model, pairs, max_tokens, device):
    model.eval()
    lengths = [max(len(s), len(t)) for s, t in pairs]
    total, count = 0.0, 0
    for b in make_batches(lengths, max_tokens):
        batch = collate([pairs[i] for i in b], device)
        n = int((batch[3] != -100).sum())
        total += batch_loss(model, batch).item() * n
        count += n
    return total / max(count, 1)


def fit(model, train_pairs, dev_pairs, cfg, rng, logger, device,
        max_minutes=None, benchmark_steps=0):
    """Entraîne avec arrêt anticipé. Retourne (meilleur état, historique)."""
    t = cfg["training"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"],
                            weight_decay=t["weight_decay"], betas=(0.9, 0.98))
    warm = t["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, math.sqrt(warm / (s + 1))))
    lengths = [max(len(s), len(tg)) for s, tg in train_pairs]
    best, best_state, bad, step = 1e9, None, 0, 0
    hist, t0 = [], time.time()

    for epoch in range(1, t["epochs"] + 1):
        model.train()
        batches = make_batches(lengths, t["max_tokens"], rng)
        run, ntok, e0 = 0.0, 0, time.time()
        for bi, b in enumerate(batches):
            batch = collate([train_pairs[i] for i in b], device)
            loss = batch_loss(model, batch, t["label_smoothing"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step(); sched.step(); opt.zero_grad()
            n = int((batch[3] != -100).sum())
            run += loss.item() * n
            ntok += n
            step += 1
            if benchmark_steps and step == 3:
                tb = time.time()
            if benchmark_steps and step == 3 + benchmark_steps:
                per = (time.time() - tb) / benchmark_steps
                return None, {"sec_per_step": per, "batches_per_epoch": len(batches),
                              "est_epoch_min": per * len(batches) / 60}
        dl = dev_loss(model, dev_pairs, t["max_tokens"], device)
        hist.append({"epoch": epoch, "train_loss": run / max(ntok, 1),
                     "dev_loss": dl, "epoch_sec": time.time() - e0})
        logger.info(f"epoch {epoch:>2} | train {run/max(ntok,1):.3f} | dev {dl:.3f} "
                    f"| {time.time()-e0:.0f}s")
        if dl < best - 1e-4:
            best, bad = dl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            # La perte peut rester sur un palier avant de chuter (alignement
            # source-cible) : on n'arrête jamais avant `min_epochs`.
            if bad >= t["patience"] and epoch >= t.get("min_epochs", 0):
                logger.info("arrêt anticipé : la validation ne s'améliore plus")
                break
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            logger.info(f"budget de {max_minutes} min atteint, arrêt")
            break
    return best_state, hist
