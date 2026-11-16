"""Étape 6 : texte étiqueté, blocage des répétitions conscient des étiquettes, et
une exécution complète de train_nllb (faux tokeniseur + petit modèle) pour les trois
méthodes. Aucun téléchargement."""
import json
import sys

import pytest
import torch
import yaml

from src.models.nllb import NllbCodec, TagAwareNoRepeat, bar_counts, build_keep_ids, trim_vocab, translate_nllb
from src.pos.tagged import strip_any, strip_tags, token_spans, tokens_of
from src.pos.tagged_data import check_tagged, clean_tag, letter_map, load_tag_source, tag_records, tag_stats
from tests.test_nllb import ALPHA, LANGS, FakeTok, tiny_model

ALPHA2 = ALPHA + "ABCDEFGHIJKLMNOPQRSTUVWXYZ_|"


class FakeTok2(FakeTok):
    def __init__(self):
        self.vocab = ["<s>", "<pad>", "</s>", "<unk>"] + list(ALPHA2) + LANGS + [f"<f{i}>" for i in range(200)]
        self.ix = {t: i for i, t in enumerate(self.vocab)}

    def __call__(self, texts, add_special_tokens=False, return_offsets_mapping=False):
        one = isinstance(texts, str)
        xs = [texts] if one else list(texts)
        ids = [[self.ix.get(c, 3) for c in x] for x in xs]
        out = {"input_ids": ids[0] if one else ids}
        if return_offsets_mapping:                       # un sous-mot par caractère
            offs = [[(i, i + 1) for i in range(len(x))] for x in xs]
            out["offset_mapping"] = offs[0] if one else offs
        return out

    def convert_ids_to_tokens(self, i):
        return self.vocab[i]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab[i] for i in ids if 4 <= i < 4 + len(ALPHA2))


def write_tags(path, rows, tag_for=lambda w, i: "NOM"):
    with open(path, "w", encoding="utf-8") as f:
        for rid, text in rows:
            toks, spans = tokens_of(text), token_spans(text)
            f.write(json.dumps({"id": rid, "tokens": toks, "spans": spans,
                                "tags": [tag_for(w, i) for i, w in enumerate(toks)]}, ensure_ascii=False) + "\n")


def test_tag_records_strict_and_clean(tmp_path):
    write_tags(tmp_path / "rules_v2.jsonl", [("a:1", "a ye ni bɛ taa.")],
               lambda w, i: ["n.prop", "pp", "conj", "pm", "v", "PUNCT"][i])
    tm = load_tag_source("rules_v2", tmp_path)
    assert tm["a:1"][2][0] == "N_PROP" and clean_tag("ptcp.x-y") == "PTCP_X_Y"
    out = tag_records([{"id": "a:1", "fr": "x", "bam": "a ye ni bɛ taa."}], tm, style="closed")
    assert out[0]["bam"] == "a|N_PROP| ye|PP| ni|CONJ| bɛ|PM| taa|V|.|PUNCT|"
    assert strip_tags(out[0]["bam"]) == "a ye ni bɛ taa."
    with pytest.raises(KeyError):                                              # id sans étiquettes : jamais silencieux
        tag_records([{"id": "zzz", "fr": "x", "bam": "a"}], tm)
    with pytest.raises(ValueError):                                            # texte changé depuis l'étiquetage
        tag_records([{"id": "a:1", "fr": "x", "bam": "a ye ni bɛ taa sini."}], tm)
    s = tag_stats(["a|NOM| b|NOM|", "a|NOM| b", "a|NOM| b|NOM| |", "a b"], "closed")
    assert s == {"tags_bien_formes": 0.75, "tags_autant_que_mots": 0.5}


def test_compact_format_exact_and_punct_untagged(tmp_path):
    write_tags(tmp_path / "x.jsonl", [("a:1", "A bɛ taa."), ("a:2", "'Amadou sɔrɔ-ya, ko «i»."), ("a:3", "cœur Œil")],
               lambda w, i: {"A": "PRON", "bɛ": "AUX", "taa": "VERBE"}.get(w, "NOM"))
    tm = load_tag_source("x", tmp_path)
    recs = [{"id": f"a:{i}", "fr": "x", "bam": b} for i, b in
            ((1, "A bɛ taa."), (2, "'Amadou sɔrɔ-ya, ko «i»."), (3, "cœur Œil"))]
    out = tag_records(recs, tm)
    assert out[0]["bam"] == "A|R bɛ|X taa|V."                                  # ponctuation non étiquetée, pas de barre fermante
    assert out[1]["bam"].startswith("'Amadou|N sɔrɔ|N-ya|N,")                  # « ' » collé au mot : sans ambiguïté
    for r, o in zip(recs, out):                                                # retrait exact, caractère pour caractère
        assert strip_any(o["bam"]) == r["bam"]
    assert letter_map(tm) == {"AUX": "X", "NOM": "N", "PRON": "R", "VERBE": "V"}
    s = tag_stats(["A|R bɛ|X taa|V.", "A|R bɛ taa|V.", "A|R bɛ|X taa|V|.", "a b"])
    assert s == {"tags_bien_formes": 0.75, "tags_autant_que_mots": 0.5}
    big = {f"s{i}": (["w"], [(0, 1)], [f"T{i}"]) for i in range(24)}           # jeu fin : A..Z dans l'ordre alphabétique
    lm = letter_map(big)
    assert len(set(lm.values())) == 24 and lm["T0"] == "A"
    with pytest.raises(ValueError):
        letter_map({f"s{i}": (["w"], [(0, 1)], [f"T{i}"]) for i in range(27)})


def test_tag_aware_no_repeat():
    bars = [0] * 30
    bars[20] = 1                                   # « | »
    ninf = -float("inf")

    def run(seq, n=3, style="closed"):
        sc = torch.zeros(1, 30)
        return TagAwareNoRepeat(n, bars, style)(torch.tensor([seq]), sc)[0]

    # mots a b c ... puis a b : le 3-gramme (a b c) est interdit, malgré une étiquette entre les mots
    r = run([2, 10, 11, 12, 20, 21, 20, 10, 11])
    assert r[12] == ninf and (r != ninf).sum() == 29
    # les étiquettes répétées ne sont jamais interdites
    assert (run([2, 10, 20, 21, 20, 11, 20, 21, 20]) == ninf).sum() == 0
    # à l'intérieur d'une étiquette : rien n'est bloqué
    assert (run([2, 10, 11, 12, 10, 11, 20, 21]) == ninf).sum() == 0
    # sans étiquettes : même comportement que no_repeat_ngram_size
    assert run([2, 10, 11, 12, 10, 11])[12] == ninf
    # format compact : « | » + 1 jeton (la lettre) sont ignorés ; juste après la barre rien n'est bloqué
    assert run([2, 10, 20, 21, 11, 12, 20, 21, 10, 11], style="compact")[12] == ninf
    assert (run([2, 10, 20, 21, 10, 20, 21], style="compact") == ninf).sum() == 0
    assert (run([2, 10, 11, 12, 10, 11, 20], style="compact") == ninf).sum() == 0


def test_check_tagged_and_translate_with_processor():
    tok = FakeTok2()
    codec = NllbCodec(tok, 64)
    plain = ["a bɛ taa."]
    tagged = ["a|NOM| bɛ|AUX| taa|VERBE|.|PUNCT|"]
    rep = check_tagged(codec, plain, tagged, 64, "closed")
    assert rep["aller_retour_identique"] == 1.0 and rep["texte_et_etiquettes_retrouves"] == 1.0
    assert rep["pieces_barre_melangees_a_d_autres_caracteres"] == []
    keep = build_keep_ids(codec, {"fra_Latn": plain, "bam_Latn": tagged})
    codec.set_keep(keep)
    model = tiny_model(len(tok.vocab))
    trim_vocab(model, keep)
    bars = bar_counts(codec)
    assert sum(1 for b in bars if b) == 1
    out = translate_nllb(model, codec, plain * 3, "fra_Latn", "bam_Latn", beam=2, max_len=20,
                         gen={}, processors=[TagAwareNoRepeat(3, bars)])
    assert len(out) == 3 and all(isinstance(x, str) for x in out)


def make_project(tmp):
    FR = ["il part demain.", "le chien dort.", "elle mange du riz.", "nous allons au marche."]
    BAM = ["a bɛna taa sini.", "wulu be sunogo.", "a be malo dun.", "an bɛna taa sugu la."]
    sp = tmp / "splits"
    sp.mkdir()
    ids = {}

    def put(name, n, tag):
        rows = [{"id": f"{tag}:{i}", "source": tag, "fr": FR[i % 4], "bam": BAM[i % 4]} for i in range(n)]
        (sp / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        ids[name] = rows
    put("train_bay", 24, "bayelemabaga:train")
    put("dev", 4, "bayelemabaga:dev")
    put("test_in", 4, "bayelemabaga:test")
    put("test_ood", 4, "jeli:test")
    from src.evaluation.evaluate import make_normalized_testset
    tags = tmp / "tags"
    tags.mkdir()
    allrows = [r for v in ids.values() for r in v] + make_normalized_testset(ids["test_in"])
    write_tags(tags / "rules_v2.jsonl", [(r["id"], r["bam"]) for r in allrows],
               lambda w, i: "VERBE" if w == "taa" else "NOM")
    cfg = {"model_name": "fake", "keep_ids": str(tmp / "keep.json"), "freeze": "none", "train_embed": True,
           "training": dict(optim="adamw", lr=0.01, warmup_steps=2, weight_decay=0.0, label_smoothing=0.0,
                            max_tokens=200, accum=1, max_len=60, epochs=1, patience=2, grad_clip=1.0,
                            ckpt_minutes=1000),
           "eval": {"beam": 2, "eval_limit": 4, "no_repeat_ngram_size": 3}}
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return sp, tags


def run_cli(monkeypatch, tmp, sp, tags, *extra):
    import src.training.train_nllb as tn
    tok = FakeTok2()
    monkeypatch.setattr(tn, "load_pretrained", lambda name: (tok, tiny_model(len(tok.vocab))))
    monkeypatch.setattr(sys, "argv", ["train_nllb", "--config", str(tmp / "cfg.yaml"), "--splits", str(sp),
                                      "--tags-dir", str(tags), "--out", str(tmp / "res"), "--threads", "1",
                                      "--max-len", "60", *extra])
    tn.main()


def test_train_nllb_three_methods_end_to_end(tmp_path, monkeypatch):
    sp, tags = make_project(tmp_path)
    run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "fr2bam")                                   # baseline
    run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "fr2bam", "--method", "interleaved",
            "--tags", "rules_v2", "--rebuild-vocab")
    run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "bam2fr", "--method", "tags_input",
            "--tags", "rules_v2", "--rebuild-vocab")
    rows = [json.loads(l) for l in open(tmp_path / "res" / "runs.jsonl", encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(r["format"], []).append(r)
    assert set(by) == {"baseline", "interleaved", "tags_input"}
    assert {r["testset"] for r in by["interleaved"]} == {"test_in", "test_in_norm", "test_ood"}
    assert all("tags_bien_formes" in r and r["tags"] == "rules_v2" for r in by["interleaved"])
    assert all("tags_bien_formes" not in r for r in by["baseline"] + by["tags_input"])
    hy = [json.loads(l) for l in open(tmp_path / "res" / "hyps" / "nllb_fr2bam_interleaved-rules_v2-none_f1.0_s0.jsonl")]
    assert all("hyp_tagged" in h and strip_any(h["hyp"]) == h["hyp"] and "|" not in h["ref"] for h in hy)
    assert all(strip_any(h["hyp_tagged"]) == h["hyp"] for h in hy if h["set"] != "test_in_norm")   # (test_in_norm : normalisé ensuite)
    hy2 = [json.loads(l) for l in open(tmp_path / "res" / "hyps" / "nllb_bam2fr_tags_input-rules_v2-none_f1.0_s0.jsonl")]
    assert len(hy2) == 12 and all("|" not in h["ref"] for h in hy2)
    keep_b = json.load(open(tmp_path / "keep.json"))["n"]
    keep_t = json.load(open(tmp_path / "keep_tagged_compact.json"))["n"]
    assert keep_t > keep_b                                       # les jetons des étiquettes ont été ajoutés
    with pytest.raises(SystemExit):                              # mauvaise direction : refus explicite
        run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "bam2fr", "--method", "interleaved", "--tags", "rules_v2")
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "fr2bam", "--method", "interleaved")


def test_encode_with_tags_alignment():
    from src.pos.tagged_data import entries_for
    tok = FakeTok2()
    codec = NllbCodec(tok, 64)
    codec.set_keep(build_keep_ids(codec, {"fra_Latn": ["a"], "bam_Latn": ["a bɛ taa."]}))
    text = "a bɛ taa."
    entry = (tokens_of(text), token_spans(text), ["NOM", "AUX", "VERBE", "PUNCT"])
    idx = {"AUX": 0, "NOM": 1, "PUNCT": 2, "VERBE": 3}
    (ids, lab), = codec.encode_with_tags([text], "bam_Latn", [entry], idx)
    assert len(ids) == len(lab) == len(text) + 2
    assert lab == [-100, 1, -100, 0, 0, -100, 3, 3, 3, 2, -100]          # langue, a, ' ', b ɛ, ' ', t a a, '.', </s>
    with pytest.raises(ValueError):
        entries_for([{"id": "x", "bam": "a bɛ"}], {"x": entry})


def test_aux_loss_only_in_training_loss():
    from src.training.nllb_trainer import ce_sum, collate_nllb
    tok = FakeTok2()
    codec = NllbCodec(tok, 64)
    keep = build_keep_ids(codec, {"fra_Latn": ["il part"], "bam_Latn": ["a taa"]})
    codec.set_keep(keep)
    model = tiny_model(len(tok.vocab))
    trim_vocab(model, keep)
    model.tag_head, model.tag_side = torch.nn.Linear(32, 3), "dec"
    model.eval()                                  # sans « layerdrop » aléatoire : deux calculs comparables
    src = codec.encode(["il part"], "fra_Latn")[0]
    tgt = codec.encode(["a taa"], "bam_Latn")[0]
    pairs = [(src, tgt, ("dec", [-100] + [1] * (len(tgt) - 2) + [-100]))]
    b = collate_nllb(pairs, "cpu")
    assert len(b) == 5 and b[4].shape == b[3].shape
    base = ce_sum(model, b)
    assert float(ce_sum(model, b, 0.0, 0.0)) == float(base)               # validation : aucune perte auxiliaire
    assert float(ce_sum(model, b, 0.0, 0.5)) > float(base)
    ce_sum(model, b, 0.0, 0.5).backward()
    assert model.tag_head.weight.grad is not None and model.tag_head.weight.grad.abs().sum() > 0


def test_train_nllb_multitask_end_to_end(tmp_path, monkeypatch):
    sp, tags = make_project(tmp_path)
    run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "fr2bam", "--method", "multitask", "--tags", "rules_v2")
    run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "bam2fr", "--method", "multitask", "--tags", "rules_v2")
    rows = [json.loads(l) for l in open(tmp_path / "res" / "runs.jsonl", encoding="utf-8")]
    assert {r["format"] for r in rows} == {"multitask"} and len(rows) == 6
    assert all(0.0 <= r["tag_head_acc_dev"] <= 1.0 and r["aux_weight"] == 0.3 for r in rows)
    assert {r["direction"] for r in rows} == {"fr2bam", "bam2fr"}
    w = torch.load(tmp_path / "res" / "weights" / "nllb_fr2bam_multitask-rules_v2-none_f1.0_s0.pt", weights_only=False)
    assert "tag_head.weight" in w["trainable"]
    hy = [json.loads(l) for l in open(tmp_path / "res" / "hyps" / "nllb_fr2bam_multitask-rules_v2-none_f1.0_s0.jsonl")]
    assert all("hyp_tagged" not in h for h in hy)                         # sortie normale, sans étiquettes
    with pytest.raises(SystemExit):                                       # tête côté encodeur + encodeur gelé : refus
        run_cli(monkeypatch, tmp_path, sp, tags, "--direction", "bam2fr", "--method", "multitask",
                "--tags", "rules_v2", "--freeze", "encoder")
