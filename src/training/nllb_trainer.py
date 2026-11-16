"""Entraînement de NLLB sur CPU : reprenable, sans jamais perdre plus de
quelques minutes de calcul.

- Les lots sont reconstruits de façon déterministe à chaque époque (graine
  seed*100003 + époque) : un entraînement interrompu (arrêt, plantage, budget de
  temps, Ctrl-C) reprend au lot suivant, avec l'état exact de l'optimiseur.
- Le temps est mesuré avec time.monotonic(), qui ne compte PAS la mise en veille.
- Une interruption propre rend le statut "paused" ; relancer la même commande
  reprend là où on s'était arrêté.
"""
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.nllb import EOS, PAD
from src.training.trainer import make_batches


def collate_nllb(pairs, device):
    """pairs : [(ids source, ids cible)] ou [(ids source, ids cible, (côté, étiquettes))],
    cible = [code_langue] jetons [</s>]. Entrée du décodeur = </s> + cible décalée.
    Avec le 3e élément (multitâche), le lot a une 5e partie : les étiquettes de sous-mots,
    côté « dec » (alignées sur la cible) ou « enc » (alignées sur la source)."""
    n = len(pairs)
    ls, lt = max(len(p[0]) for p in pairs), max(len(p[1]) for p in pairs)
    src = torch.full((n, ls), PAD, dtype=torch.long)
    dec_in = torch.full((n, lt), PAD, dtype=torch.long)
    labels = torch.full((n, lt), -100, dtype=torch.long)
    for r, p in enumerate(pairs):
        s, t = p[0], p[1]
        src[r, :len(s)] = torch.tensor(s)
        dec_in[r, 0] = EOS
        if len(t) > 1:
            dec_in[r, 1:len(t)] = torch.tensor(t[:-1])
        labels[r, :len(t)] = torch.tensor(t)
    batch = (src.to(device), (src != PAD).long().to(device), dec_in.to(device), labels.to(device))
    if len(pairs[0]) == 3:
        side = pairs[0][2][0]
        width = lt if side == "dec" else ls
        tl = torch.full((n, width), -100, dtype=torch.long)
        for r, p in enumerate(pairs):
            tl[r, :len(p[2][1])] = torch.tensor(p[2][1])
        batch += (tl.to(device),)
    return batch


def ce_sum(model, batch, label_smoothing=0.0, aux=0.0):
    """Somme de l'entropie croisée de traduction (+ aux x celle de la tête d'étiquettes
    si le lot en contient et si aux > 0). La perte de validation n'utilise jamais aux."""
    src, mask, dec_in, labels = batch[:4]
    want = len(batch) == 5 and aux > 0
    out = model(input_ids=src, attention_mask=mask, decoder_input_ids=dec_in,
                output_hidden_states=want and model.tag_side == "dec")
    logits = out.logits
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                           ignore_index=-100, label_smoothing=label_smoothing, reduction="sum")
    if want:
        h = out.decoder_hidden_states[-1] if model.tag_side == "dec" else out.encoder_last_hidden_state
        tl = batch[4]
        loss = loss + aux * F.cross_entropy(model.tag_head(h).reshape(-1, model.tag_head.out_features),
                                            tl.reshape(-1), ignore_index=-100, reduction="sum")
    return loss


@torch.no_grad()
def tag_head_accuracy(model, pairs, max_tokens, device):
    """Précision de la tête d'étiquettes (sous-mots étiquetés), avec la cible fournie."""
    model.eval()
    lengths = [max(len(p[0]), len(p[1])) for p in pairs]
    ok = n = 0
    for b in make_batches(lengths, max_tokens):
        src, mask, dec_in, labels, tl = collate_nllb([pairs[i] for i in b], device)
        out = model(input_ids=src, attention_mask=mask, decoder_input_ids=dec_in,
                    output_hidden_states=model.tag_side == "dec")
        h = out.decoder_hidden_states[-1] if model.tag_side == "dec" else out.encoder_last_hidden_state
        pred = model.tag_head(h).argmax(-1)
        m = tl != -100
        ok += int((pred[m] == tl[m]).sum())
        n += int(m.sum())
    return ok / max(n, 1)


@torch.no_grad()
def dev_loss_nllb(model, pairs, max_tokens, device):
    model.eval()
    lengths = [max(len(p[0]), len(p[1])) for p in pairs]
    total, count = 0.0, 0
    for b in make_batches(lengths, max_tokens):
        batch = collate_nllb([pairs[i] for i in b], device)
        total += ce_sum(model, batch).item()
        count += int((batch[3] != -100).sum())
    return total / max(count, 1)


def make_optimizer(params, t):
    if t.get("optim", "adamw") == "adafactor":     # états minuscules : économise la mémoire
        return torch.optim.Adafactor(params, lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))
    return torch.optim.AdamW(params, lr=t["lr"], weight_decay=t.get("weight_decay", 0.0),
                             betas=(0.9, 0.98))


def _trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _set_modes(model, frozen):
    model.train()
    for m in frozen:          # un module gelé reste en mode eval (pas de dropout)
        m.eval()


def fit_nllb(model, train_pairs, dev_pairs, t, seed, logger, device, ckpt_dir,
             frozen=(), max_minutes=None, resume=True, stop_flag=None, log_every=50):
    """Retourne (statut, historique). statut : 'done' ou 'paused'.
    Après 'done', le meilleur état (sur la validation) est rechargé dans model."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    params = [p for _, p in _trainable(model)]
    opt = make_optimizer(params, t)
    lengths = [max(len(p[0]), len(p[1])) for p in train_pairs]
    accum, epochs = t["accum"], t["epochs"]
    aux = t.get("aux_weight", 0.0)
    n_groups = math.ceil(len(make_batches(lengths, t["max_tokens"], random.Random(0))) / accum)
    total_steps, warm = n_groups * epochs, t["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else max(0.05, 1.0 - (s - warm) / max(total_steps - warm, 1)))

    st = dict(epoch=1, group=0, run=0.0, ntok=0, step=0, hist=[], best=float("inf"),
              bad=0, finished=False)
    if resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["train"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"])
        st = ck["state"]
        if st["finished"]:
            logger.info("run déjà terminé : on réévalue seulement (--no-resume pour tout refaire)")
        else:
            logger.info(f"reprise : époque {st['epoch']}, lot {st['group']} (pas {st['step']})")

    def save():
        tmp = last.with_suffix(".tmp")
        torch.save({"train": {n: p.detach().cpu() for n, p in _trainable(model)},
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "state": st, "rng": torch.get_rng_state()}, tmp)
        os.replace(tmp, last)            # remplacement atomique : jamais de fichier à moitié écrit

    t0 = last_save = last_log = time.monotonic()
    ckpt_every = t.get("ckpt_minutes", 30) * 60
    status = "done"
    while st["epoch"] <= epochs and not st["finished"]:
        _set_modes(model, frozen)
        rng = random.Random(seed * 100003 + st["epoch"])
        batches = make_batches(lengths, t["max_tokens"], rng)
        groups = [batches[i:i + accum] for i in range(0, len(batches), accum)]
        e0, g0 = time.monotonic(), st["group"]
        paused = False
        for gi in range(st["group"], len(groups)):
            data = [collate_nllb([train_pairs[i] for i in b], device) for b in groups[gi]]
            ntok = sum(int((d[3] != -100).sum()) for d in data)
            tot = 0.0
            for d in data:
                l = ce_sum(model, d, t["label_smoothing"], aux)
                (l / ntok).backward()
                tot += l.item()
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            st["run"] += tot
            st["ntok"] += ntok
            st["step"] += 1
            st["group"] = gi + 1
            now = time.monotonic()
            if log_every and st["group"] % log_every == 0 and now - last_log > 1:
                sps = (now - e0) / max(st["group"] - g0, 1)
                logger.info(f"  époque {st['epoch']} | pas {st['group']}/{len(groups)} | "
                            f"perte {st['run']/max(st['ntok'],1):.3f} | {sps:.1f} s/pas | "
                            f"reste ≈ {(len(groups)-st['group'])*sps/3600:.1f} h")
                last_log = now
            if (stop_flag and stop_flag()) or (max_minutes and (now - t0) / 60 > max_minutes):
                save()
                paused = True
                break
            if now - last_save > ckpt_every:
                save()
                last_save = now
        if paused:
            logger.info("pause : état sauvegardé. Relance la même commande pour reprendre.")
            return "paused", st["hist"]
        dl = dev_loss_nllb(model, dev_pairs, t["max_tokens"], device)
        tr = st["run"] / max(st["ntok"], 1)
        st["hist"].append({"epoch": st["epoch"], "train_loss": tr, "dev_loss": dl,
                           "epoch_sec": time.monotonic() - e0})
        logger.info(f"époque {st['epoch']:>2} | train {tr:.3f} | dev {dl:.3f} | "
                    f"{(time.monotonic()-e0)/60:.0f} min")
        if dl < st["best"] - 1e-4:
            st["best"], st["bad"] = dl, 0
            torch.save({"train": {n: p.detach().cpu() for n, p in _trainable(model)}}, best_path)
        else:
            st["bad"] += 1
            if st["bad"] >= t["patience"]:
                logger.info("arrêt anticipé : la validation ne s'améliore plus")
                st["finished"] = True
        st["epoch"] += 1
        st["group"], st["run"], st["ntok"] = 0, 0.0, 0
        if st["epoch"] > epochs:
            st["finished"] = True
        save()
        last_save = time.monotonic()
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location="cpu")["train"], strict=False)
    return status, st["hist"]


def benchmark_nllb(model, train_pairs, t, device, frozen=(), n=6, seed=0):
    """Mesure la vitesse réelle : secondes par lot, lots par époque, mémoire."""
    import resource
    params = [p for _, p in _trainable(model)]
    opt = make_optimizer(params, t)
    lengths = [max(len(p[0]), len(p[1])) for p in train_pairs]
    batches = make_batches(lengths, t["max_tokens"], random.Random(seed))
    _set_modes(model, frozen)
    times, toks = [], []
    for k, b in enumerate(batches[:n + 2]):
        batch = collate_nllb([train_pairs[i] for i in b], device)
        t1 = time.monotonic()
        l = ce_sum(model, batch, t["label_smoothing"], t.get("aux_weight", 0.0))
        (l / max(int((batch[3] != -100).sum()), 1)).backward()
        torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        if k >= 2:                               # on ignore les 2 premiers (échauffement)
            times.append(time.monotonic() - t1)
            toks.append(int((batch[3] != -100).sum()))
    per_batch = sum(times) / len(times)
    epoch_h = per_batch * len(batches) / 3600
    return {"s_par_lot": round(per_batch, 2), "lots_par_epoque": len(batches),
            "tokens_cible_par_lot": round(sum(toks) / len(toks)),
            "epoque_heures": round(epoch_h, 1),
            "ram_pic_Go": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)}
