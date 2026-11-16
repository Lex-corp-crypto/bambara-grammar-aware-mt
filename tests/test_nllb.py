"""Tests NLLB sans téléchargement : petit M2M100 aléatoire + faux tokeniseur.
Ce qu'on vérifie : la réduction du vocabulaire ne change aucun logit, la
reprise après interruption donne exactement le même résultat, le gel fonctionne.
"""
import random

import pytest
import torch
from transformers import M2M100Config, M2M100ForConditionalGeneration

from src.models.nllb import (EOS, PAD, NllbCodec, apply_freeze, build_keep_ids,
                             load_trainable, save_trainable, translate_nllb, trim_vocab)
from src.training.nllb_trainer import benchmark_nllb, collate_nllb, fit_nllb

ALPHA = "abcdefghijklmnopqrstuvwxyz ɛɔɲŋ'.,"
LANGS = ["fra_Latn", "bam_Latn"]


class FakeTok:
    """Imite l'interface du tokeniseur NLLB : 0 <s>, 1 <pad>, 2 </s>, 3 <unk>,
    puis des caractères, des codes de langue et beaucoup de jetons inutilisés."""

    def __init__(self, n_filler=300):
        self.vocab = ["<s>", "<pad>", "</s>", "<unk>"] + list(ALPHA) + LANGS \
            + [f"<f{i}>" for i in range(n_filler)]
        self.ix = {t: i for i, t in enumerate(self.vocab)}
        self.n_special = 4 + len(ALPHA) + len(LANGS)

    def convert_tokens_to_ids(self, t):
        return self.ix.get(t, 3)

    def __call__(self, texts, add_special_tokens=False):
        one = isinstance(texts, str)
        out = [[self.ix.get(c, 3) for c in x] for x in ([texts] if one else texts)]
        return {"input_ids": out[0] if one else out}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab[i] for i in ids
                       if 4 <= i < 4 + len(ALPHA))


def tiny_model(vocab, dropout=0.0, seed=0):
    torch.manual_seed(seed)
    cfg = M2M100Config(vocab_size=vocab, d_model=32, encoder_layers=2, decoder_layers=2,
                       encoder_attention_heads=4, decoder_attention_heads=4,
                       encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=64,
                       pad_token_id=1, bos_token_id=0, eos_token_id=2,
                       decoder_start_token_id=2, dropout=dropout, attention_dropout=dropout,
                       activation_dropout=dropout)
    return M2M100ForConditionalGeneration(cfg)


FR = ["il part demain.", "le chien dort.", "elle mange du riz.", "nous allons au marché."]
BAM = ["a bɛna taa sini.", "wulu be sunogo.", "a be malo dun.", "an bɛna taa sugu la."]


def setup(dropout=0.0):
    tok = FakeTok()
    codec = NllbCodec(tok, max_len=64)
    keep = build_keep_ids(codec, {"fra_Latn": FR, "bam_Latn": BAM})
    model = tiny_model(len(tok.vocab), dropout)
    return tok, codec, keep, model


def test_keep_ids_small_and_specials_first():
    tok, codec, keep, _ = setup()
    assert keep[:4] == [0, 1, 2, 3]
    assert len(keep) < len(tok.vocab) / 3
    assert tok.ix["fra_Latn"] in keep and tok.ix["bam_Latn"] in keep


def test_trim_keeps_logits_identical():
    tok, codec, keep, model = setup()
    codec.set_keep(keep)
    old_ids = torch.tensor([codec.encode_old(FR[:2], "fra_Latn")[0]])
    dec_old = torch.tensor([[EOS] + codec.encode_old(BAM[:1], "bam_Latn")[0][:-1]])
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=old_ids, decoder_input_ids=dec_old).logits
    trim_vocab(model, keep)
    new_ids = torch.tensor([codec.to_new(old_ids[0].tolist())])
    dec_new = torch.tensor([codec.to_new(dec_old[0].tolist())])
    with torch.no_grad():
        out = model(input_ids=new_ids, decoder_input_ids=dec_new).logits
    assert out.shape[-1] == len(keep)
    assert torch.allclose(out, ref[..., torch.tensor(keep)], atol=1e-5)
    assert model.lm_head.weight is model.model.shared.weight
    assert codec.n_oov == 0


def test_encode_decode_roundtrip():
    _, codec, keep, _ = setup()
    codec.set_keep(keep)
    ids = codec.encode(BAM, "bam_Latn")
    assert all(i[0] == codec.lang_new("bam_Latn") and i[-1] == EOS for i in ids)
    assert [codec.decode(i) for i in ids] == BAM


def test_freeze_modes():
    _, codec, keep, model = setup()
    trim_vocab(model, keep)
    tr, tot, frozen = apply_freeze(model, "encoder", train_embed=False)
    assert tr < tot and len(frozen) == 1
    assert not any(p.requires_grad for p in model.model.encoder.parameters())
    assert all(p.requires_grad for p in model.model.decoder.layers.parameters())
    assert not model.model.shared.weight.requires_grad
    tr2, tot2, _ = apply_freeze(model, "none", True)
    assert tr2 == tot2


def make_pairs(codec, n=24, seed=0):
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        k = rng.randrange(len(FR))
        pairs.append((codec.encode([FR[k]], "fra_Latn")[0], codec.encode([BAM[k]], "bam_Latn")[0]))
    return pairs


T = dict(optim="adamw", lr=0.01, warmup_steps=2, weight_decay=0.0, label_smoothing=0.0,
         max_tokens=60, accum=2, epochs=3, patience=5, grad_clip=1.0, ckpt_minutes=1000)


class Log:
    def info(self, *a):
        pass


def trainable_state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def test_training_reduces_loss(tmp_path):
    _, codec, keep, model = setup()
    codec.set_keep(keep)
    trim_vocab(model, keep)
    apply_freeze(model, "none", True)
    pairs = make_pairs(codec)
    from src.training.nllb_trainer import dev_loss_nllb
    before = dev_loss_nllb(model, pairs, 60, "cpu")
    status, hist = fit_nllb(model, pairs, pairs, dict(T, epochs=8), 0, Log(), "cpu", tmp_path)
    assert status == "done"
    assert hist[-1]["dev_loss"] < before * 0.6


def test_resume_gives_identical_result(tmp_path):
    results = []
    for mode in ("straight", "interrupted"):
        _, codec, keep, model = setup(dropout=0.1)       # avec dropout : l'état aléatoire compte
        codec.set_keep(keep)
        trim_vocab(model, keep)
        apply_freeze(model, "none", True)
        pairs = make_pairs(codec)
        d = tmp_path / mode
        torch.manual_seed(7)
        if mode == "straight":
            fit_nllb(model, pairs, pairs, T, 0, Log(), "cpu", d)
        else:
            calls = {"n": 0}

            def stop():
                calls["n"] += 1
                return calls["n"] == 4                   # s'arrête au milieu d'une époque
            st, _ = fit_nllb(model, pairs, pairs, T, 0, Log(), "cpu", d, stop_flag=stop)
            assert st == "paused"
            # "nouveau processus" : modèle reconstruit à neuf, état rechargé du disque
            _, codec, keep, model = setup(dropout=0.1)
            codec.set_keep(keep)
            trim_vocab(model, keep)
            apply_freeze(model, "none", True)
            st, _ = fit_nllb(model, pairs, pairs, T, 0, Log(), "cpu", d)
            assert st == "done"
        results.append(trainable_state(model))
    for k in results[0]:
        assert torch.allclose(results[0][k], results[1][k], atol=1e-6), k


def test_frozen_parts_do_not_change(tmp_path):
    _, codec, keep, model = setup()
    codec.set_keep(keep)
    trim_vocab(model, keep)
    apply_freeze(model, "encoder", False)
    enc0 = {n: p.clone() for n, p in model.model.encoder.named_parameters()}
    emb0 = model.model.shared.weight.clone()
    pairs = make_pairs(codec)
    fit_nllb(model, pairs, pairs, dict(T, epochs=2), 0, Log(), "cpu", tmp_path,
             frozen=[model.model.encoder])
    assert all(torch.equal(enc0[n], p) for n, p in model.model.encoder.named_parameters())
    assert torch.equal(emb0, model.model.shared.weight)


def test_translate_and_benchmark_run(tmp_path):
    _, codec, keep, model = setup()
    codec.set_keep(keep)
    trim_vocab(model, keep)
    out = translate_nllb(model, codec, FR, "fra_Latn", "bam_Latn", beam=2, max_len=20, batch_size=2)
    assert len(out) == len(FR) and all(isinstance(x, str) for x in out)
    apply_freeze(model, "encoder", False)
    info = benchmark_nllb(model, make_pairs(codec, 40), T, "cpu", [model.model.encoder], n=3)
    assert info["lots_par_epoque"] > 0 and info["s_par_lot"] >= 0


def test_collate_shift():
    src, mask, dec_in, labels = collate_nllb([([5, 6, 2], [9, 7, 8, 2])], "cpu")
    assert dec_in.tolist() == [[2, 9, 7, 8]] and labels.tolist() == [[9, 7, 8, 2]]


def test_save_load_trainable_and_decoding_options(tmp_path):
    _, codec, keep, m1 = setup()
    codec.set_keep(keep)
    trim_vocab(m1, keep)
    apply_freeze(m1, "encoder", False)
    for p in m1.parameters():                      # on "entraîne" : valeurs différentes
        if p.requires_grad:
            p.data.add_(0.5)
    save_trainable(m1, tmp_path / "w.pt")
    _, codec2, keep2, m2 = setup()
    codec2.set_keep(keep2)
    trim_vocab(m2, keep2)
    apply_freeze(m2, "encoder", False)
    assert load_trainable(m2, tmp_path / "w.pt") > 0
    a = translate_nllb(m1, codec, FR, "fra_Latn", "bam_Latn", beam=2, max_len=20)
    b = translate_nllb(m2, codec2, FR, "fra_Latn", "bam_Latn", beam=2, max_len=20)
    assert a == b                                   # mêmes poids -> mêmes traductions
    # n-gramme interdit de taille 1 : aucun jeton répété, donc aucun caractère répété
    out = translate_nllb(m1, codec, FR, "fra_Latn", "bam_Latn", beam=1, max_len=30,
                         gen={"no_repeat_ngram_size": 1})
    assert all(len(set(o)) == len(o) for o in out)
    # un fichier de checkpoint d'entraînement (clé "train") se recharge aussi
    torch.save({"train": {n: p for n, p in m1.named_parameters() if p.requires_grad}}, tmp_path / "best.pt")
    assert load_trainable(m2, tmp_path / "best.pt") > 0
    with pytest.raises(ValueError):
        torch.save({"trainable": {"inconnu.weight": torch.zeros(1)}}, tmp_path / "bad.pt")
        load_trainable(m2, tmp_path / "bad.pt")
