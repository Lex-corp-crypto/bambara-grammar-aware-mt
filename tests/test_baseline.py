import random

import pytest

torch = pytest.importorskip("torch")

from src.evaluation.metrics import chrf
from src.models.baseline_mt import (SPTokenizer, build_model, train_tokenizer,
                                    translate)
from src.training.trainer import collate, fit, make_batches
from src.utils.logging import get_logger

FR = "chat chien maison arbre homme femme enfant eau feu pain riz lait mil bœuf ciel".split()
BAM = "sa wulu so jiri cɛ muso den ji tasuma buru malo nɔgɔ ɲɔ misi sanfɛ".split()
CFG = {"training": {"lr": 0.0005, "warmup_steps": 300, "weight_decay": 0.0,
                    "label_smoothing": 0.0, "max_tokens": 300, "max_len": 30,
                    "epochs": 30, "min_epochs": 0, "patience": 12, "grad_clip": 1.0}}


def toy(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        idx = [rng.randrange(len(FR)) for _ in range(rng.randint(2, 5))]
        out.append((" ".join(FR[i] for i in idx), " ".join(BAM[i] for i in idx)))
    return out


def test_make_batches_respects_budget_and_covers_everything():
    lengths = [3, 9, 4, 20, 5, 5, 7, 2, 11]
    batches = make_batches(lengths, max_tokens=30, rng=random.Random(0))
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert max(lengths[i] for i in b) * len(b) <= 30 or len(b) == 1


def test_collate_shapes_and_shift():
    src, mask, dec_in, labels = collate([([5, 6, 3], [7, 8, 3]), ([5, 3], [9, 3])], "cpu")
    assert src.shape == (2, 3) and labels.shape == (2, 3)
    assert dec_in[0].tolist() == [2, 7, 8]          # BOS + cible décalée
    assert labels[1].tolist() == [9, 3, -100]       # remplissage ignoré
    assert mask[1].tolist() == [1, 1, 0]


def test_tokenizer_roundtrip_keeps_special_letters(tmp_path):
    texts = [f for f, _ in toy(300, 0)] + [b for _, b in toy(300, 0)]
    train_tokenizer(texts, tmp_path, vocab_size=80)
    tok = SPTokenizer.load(tmp_path)
    s = "cɛ muso ɲɔ misi"
    assert tok.decode(tok.encode(s)) == s


def test_model_learns_toy_translation(tmp_path):
    torch.manual_seed(0)
    train, dev, test = toy(4000, 1), toy(100, 2), toy(60, 3)
    train_tokenizer([x for p in train for x in p], tmp_path, vocab_size=80)
    tok = SPTokenizer.load(tmp_path)
    enc = lambda ps: [(tok.encode(f), tok.encode(b)) for f, b in ps]
    model = build_model({"d_model": 128, "layers": 2, "heads": 4, "ffn": 512,
                         "dropout": 0.1}, tok.vocab_size, 30)
    state, hist = fit(model, enc(train), enc(dev), CFG, random.Random(0),
                      get_logger("toy"), "cpu")
    model.load_state_dict(state)
    assert min(h["dev_loss"] for h in hist) < 0.5 * hist[0]["dev_loss"]
    hyps = translate(model, tok, [f for f, _ in test], beam=2, max_len=30)
    score = chrf(hyps, [b for _, b in test])
    assert score > 90, f"chrF++ = {score}"
