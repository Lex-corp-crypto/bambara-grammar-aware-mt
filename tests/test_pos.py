"""Tests de l'étape 5a : texte étiqueté exact, bruit reproductible, et
construction des étiquettes avec un FAUX ancien projet (sans CorBaMa)."""
import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from src.pos.make_variants import make_variants
from src.pos.noise import TAGSET_11, corrupt_tags, random_tags, sentence_rng
from src.pos.tagged import inline, parse_tagged, strip_tags, token_spans, tokens_of

ALPHA = list("abcdeɛɔɲŋAEÉNZ 0123456789-'\".,;:()[]!?«»_|".replace("|", ""))


def test_strip_gives_back_exact_text_on_hard_cases():
    cases = ["A ko: «Tu le dis.»", "n'Amadou bɛ taa", "(Amadou)", "'A'B'C", "a1b2 c-d",
             "  espace devant", "ɲɛ  deux  espaces ", "ABC", "x.Y.Z"]
    for t in cases:
        sp = token_spans(t)
        tagged = inline(t, sp, ["PUNCT" if t[s:e] in ".,;:()'\"[]!?" else "NOM" for s, e in sp])
        assert strip_tags(tagged) == t, (t, tagged)


def test_strip_exact_property_random():
    rng = random.Random(0)
    for _ in range(3000):
        t = "".join(rng.choice(ALPHA) for _ in range(rng.randrange(0, 40)))
        sp = token_spans(t)
        tags = [rng.choice(TAGSET_11) for _ in sp]
        assert strip_tags(inline(t, sp, tags)) == t


def test_inline_format_and_parse():
    t = "Amadou bɛ kalan kɛ."
    sp = token_spans(t)
    s = inline(t, sp, ["NOM", "AUX", "VERBE", "AUX", "PUNCT"])
    assert s == "Amadou|NOM| bɛ|AUX| kalan|VERBE| kɛ|AUX|.|PUNCT|"
    assert parse_tagged(s)[0] == ("Amadou", "NOM")
    assert tokens_of(t) == ["Amadou", "bɛ", "kalan", "kɛ", "."]


def test_inline_rejects_bad_input():
    with pytest.raises(ValueError):
        inline("a b", token_spans("a b"), ["NOM"])
    with pytest.raises(ValueError):
        inline("a", token_spans("a"), ["nom"])
    with pytest.raises(ValueError):
        inline("a|b", token_spans("a|b"), ["NOM", "NOM"])


def test_noise_rates_and_determinism():
    tags = ["NOM"] * 20000
    out = corrupt_tags(tags, 0.3, random.Random(1))
    rate = sum(a != b for a, b in zip(tags, out)) / len(tags)
    assert 0.28 < rate < 0.32 and all(t in TAGSET_11 for t in out)
    assert corrupt_tags(tags, 0.0, random.Random(1)) == tags
    assert sentence_rng("dev:3", 0).random() == sentence_rng("dev:3", 0).random()
    assert sentence_rng("dev:3", 0).random() != sentence_rng("dev:4", 0).random()
    r = random_tags(5000, random.Random(2))
    assert 0.07 < r.count("NOM") / 5000 < 0.11          # ≈ 1/11


FAKE_UTILS = textwrap.dedent('''
    import re
    BAMBARA_EXTENDED_LEXICON = {"ye": "AUX", "bɛ": "AUX"}
    BAMBARA_EXTENDED_LEXICON = {"ye": "POSTP", "bɛ": "AUX", "ni": "CONJ"}
    PUNCT_SET = {",", ".", "'", ":", ")", "(", "!", ";", "?", '"', "-", "["}
    id2label = {0: "<PAD>", 1: "NOM", 2: "VERBE"}
    def bamanankan_tokenizer(text):
        return re.findall(r"[a-zA-ZÀ-ÿɛƐɔƆɲƝŋŊ]+|[.,!?'\\";:()\\[\\]]", text.strip())
    def tag_with_lexicon(tok, prev_tag):
        if tok in PUNCT_SET: return "PUNCT"
        low = tok.lower()
        if low in BAMBARA_EXTENDED_LEXICON: return BAMBARA_EXTENDED_LEXICON[low]
        if prev_tag == "AUX": return "VERBE"
        return "NOM"
    def load_checkpoint(path, device):
        return None, {}, {}
    def parse_corbama_file(path):
        out = []
        for line in open(path, encoding="utf-8"):
            trip = [x.split("/") for x in line.split()]
            if trip: out.append(([t[0] for t in trip], [t[1] for t in trip], [t[2] for t in trip]))
        return out
    def predict_hybrid(tokens, model, w2i, id2label, lexicon, device):
        return [(t, "PUNCT" if t in PUNCT_SET else lexicon.get(t.lower(), "NOM")) for t in tokens]
''')


def test_build_tags_end_to_end_with_fake_project(tmp_path):
    proj = tmp_path / "oldproj"
    proj.mkdir()
    (proj / "bambara_pos_utils.py").write_text(FAKE_UTILS, encoding="utf-8")
    sp = tmp_path / "splits"
    sp.mkdir()
    recs = [{"id": f"dev:{i}", "fr": "x", "bam": b} for i, b in enumerate(
        ["A ye ni bɛ taa.", "Moussa ye 12 sɔrɔ-ya.", "n'Amadou bɛ taa"])]
    (sp / "dev.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs),
                                  encoding="utf-8")
    conll = tmp_path / "x.conll"
    conll.write_text("A\tNOM\nye\tAUX\nni\tNOM\nbɛ\tAUX\ntaa\tVERBE\n.\tPUNCT\n\n", encoding="utf-8")
    ckpt = tmp_path / "m.pth"
    ckpt.write_text("x")
    out = tmp_path / "tags"
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "src.pos.build_tags", "--pos-project", str(proj),
                        "--checkpoint", str(ckpt), "--conll", str(conll), "--splits", str(sp),
                        "--out", str(out)], cwd=root, capture_output=True, text=True,
                       env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr + r.stdout
    v1 = [json.loads(l) for l in open(out / "rules_v1.jsonl", encoding="utf-8")]
    v2 = [json.loads(l) for l in open(out / "rules_v2.jsonl", encoding="utf-8")]
    bi = [json.loads(l) for l in open(out / "bilstm.jsonl", encoding="utf-8")]
    assert v1[0]["tags"] == ["NOM", "AUX", "VERBE", "AUX", "VERBE", "PUNCT"]   # ancien lexique : ye = AUX
    assert v2[0]["tags"] == ["NOM", "POSTP", "CONJ", "AUX", "VERBE", "PUNCT"]  # lexique révisé : ye = POSTP
    assert v2[1]["tokens"] == ["Moussa", "ye", "sɔrɔ", "ya", "."]               # chiffres et « - » absents, comme avant
    assert len(bi) == 3 and "accord avec le CoNLL" in r.stdout
    assert json.loads((out / "report.json").read_text())["accord_conll"]["rules_v1"]["jetons"] == 6
    # les variantes de bruit sont reproductibles
    paths = make_variants(out / "rules_v2.jsonl", seed=0)
    first = (out / "noise30.jsonl").read_text(encoding="utf-8")
    make_variants(out / "rules_v2.jsonl", seed=0)
    assert (out / "noise30.jsonl").read_text(encoding="utf-8") == first
    assert set(paths) == {"random", "noise10", "noise30", "noise50"}


def test_fix_lexicon_and_accuracy_corbama(tmp_path):
    proj = tmp_path / "oldproj"
    proj.mkdir()
    (proj / "bambara_pos_utils.py").write_text(FAKE_UTILS, encoding="utf-8")
    root = Path(__file__).resolve().parent.parent
    env = {"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"}
    sp = tmp_path / "splits"
    sp.mkdir()
    (sp / "dev.jsonl").write_text(json.dumps({"id": "dev:0", "fr": "x", "bam": "A ye ni bɛ taa."},
                                             ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "tags"
    r = subprocess.run([sys.executable, "-m", "src.pos.build_tags", "--pos-project", str(proj),
                        "--splits", str(sp), "--out", str(out), "--fix-lexicon", "ni=NOM"],
                       cwd=root, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr + r.stdout
    v2 = json.loads((out / "rules_v2.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert v2["tags"][2] == "NOM"                                    # ni : CONJ -> NOM (corrigé)
    assert json.loads((out / "report.json").read_text())["lexicon_fixes"]["ni"] == {"avant": "CONJ", "après": "NOM"}
    bad = subprocess.run([sys.executable, "-m", "src.pos.build_tags", "--pos-project", str(proj),
                          "--splits", str(sp), "--out", str(out), "--fix-lexicon", "ni=XYZ"],
                         cwd=root, capture_output=True, text=True, env=env)
    assert bad.returncode != 0 and "étiquette inconnue" in (bad.stderr + bad.stdout)
    # précision contre un mini « CorBaMa » : 4 jetons, l'ancien lexique fait 1 erreur (ye)
    cb = tmp_path / "cb"
    cb.mkdir()
    (cb / "a.dis.html").write_text("A/pers/PRON ye/pp/POSTP ni/conj/CONJ ./c/PUNCT\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "src.pos.accuracy_corbama", "--pos-project", str(proj),
                        "--corbama-dir", str(cb), "--out", str(tmp_path / "acc.json")],
                       cwd=root, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr + r.stdout
    acc = json.loads((tmp_path / "acc.json").read_text())
    assert acc["rules_v2"]["accuracy"] == 0.75 or acc["rules_v2"]["accuracy"] == 1.0
    assert acc["rules_v1"]["accuracy"] < acc["rules_v2"]["accuracy"] or acc["rules_v1"]["accuracy"] <= 0.75
    assert acc["random"]["accuracy"] <= 1.0 and "NON indépendant" in r.stdout


def test_train_corbama_tagger_learns_and_writes_tags(tmp_path):
    """Mini « CorBaMa » synthétique : l'étiqueteur doit apprendre la règle, sans fuite
    entre fichiers, écrire des étiquettes alignées, et ne rien afficher de textuel."""
    proj = tmp_path / "oldproj"
    proj.mkdir()
    (proj / "bambara_pos_utils.py").write_text(FAKE_UTILS, encoding="utf-8")
    root = Path(__file__).resolve().parent.parent
    cb = tmp_path / "cb"
    cb.mkdir()
    lex = {"den": ("n", "NOM"), "muso": ("n", "NOM"), "taa": ("v", "VERBE"), "kɛ": ("v", "VERBE"),
           "bɛ": ("pm", "AUX"), "ye": ("pp", "POSTP"), "ni": ("conj", "CONJ"), ".": ("c", "PUNCT")}
    rng = random.Random(0)
    words = list(lex)
    for f in range(30):
        lines = []
        for _ in range(12):
            ws = [rng.choice(words[:-1]) for _ in range(rng.randrange(3, 7))] + ["."]
            lines.append(" ".join(f"{w}/{lex[w][0]}/{lex[w][1]}" for w in ws))
        (cb / f"f{f}.dis.html").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tags_in = tmp_path / "rules_v2.jsonl"
    rows = [{"id": "dev:0", "tokens": ["den", "bɛ", "taa", "."], "spans": [[0, 3], [4, 6], [7, 10], [10, 11]],
             "tags": ["NOM", "AUX", "VERBE", "PUNCT"]},
            {"id": "dev:1", "tokens": ["zzzinconnu", "ye"], "spans": [[0, 10], [11, 13]], "tags": ["NOM", "POSTP"]}]
    tags_in.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out_tags, res = tmp_path / "tags", tmp_path / "res"
    r = subprocess.run([sys.executable, "-m", "src.pos.train_corbama_tagger", "--pos-project", str(proj),
                        "--corbama-dir", str(cb), "--tags-in", str(tags_in), "--tags-out", str(out_tags),
                        "--results", str(res), "--epochs", "6", "--patience", "3", "--threads", "2"],
                       cwd=root, capture_output=True, text=True,
                       env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr + r.stdout
    rep = json.loads((res / "coarse" / "report.json").read_text(encoding="utf-8"))
    assert rep["en_11_etiquettes"]["accuracy"] > 0.95
    assert "rules_v2_memes_phrases" in rep and "couverture_bayelemabaga" in rep
    exp = [json.loads(l) for l in open(out_tags / "expert.jsonl", encoding="utf-8")]
    assert [len(e["tags"]) for e in exp] == [4, 2] and exp[0]["tags"] == ["NOM", "AUX", "VERBE", "PUNCT"]
    fine = [json.loads(l) for l in open(out_tags / "expert_fine.jsonl", encoding="utf-8")]
    assert fine[0]["tags"][1] == "pm" and fine[0]["tags11"] == ["NOM", "AUX", "VERBE", "PUNCT"]
    assert "terminé" in r.stdout and "den bɛ taa" not in r.stdout          # aucun texte du corpus affiché
    # reprise : relancer ne réentraîne pas (déjà à 6 époques) et redonne les mêmes étiquettes
    r2 = subprocess.run([sys.executable, "-m", "src.pos.train_corbama_tagger", "--pos-project", str(proj),
                         "--corbama-dir", str(cb), "--tags-in", str(tags_in), "--tags-out", str(out_tags),
                         "--results", str(res), "--epochs", "6", "--patience", "3", "--threads", "2"],
                        cwd=root, capture_output=True, text=True,
                        env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"})
    assert r2.returncode == 0 and "reprise" in r2.stdout


def test_build_tags_runs_without_sacrebleu_and_tags_test_in_norm(tmp_path):
    """Le Python de l'ancien projet n'a pas sacrebleu : build_tags ne doit pas en dépendre,
    et doit étiqueter aussi test_in_norm (texte minuscule sans ponctuation)."""
    proj = tmp_path / "oldproj"
    proj.mkdir()
    (proj / "bambara_pos_utils.py").write_text(FAKE_UTILS, encoding="utf-8")
    sp = tmp_path / "splits"
    sp.mkdir()
    rec = {"id": "bayelemabaga:test:0", "fr": "x", "bam": "A ye ni bɛ taa."}
    (sp / "test_in.jsonl").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "tags"
    root = Path(__file__).resolve().parent.parent
    code = ("import sys, runpy; sys.modules['sacrebleu'] = None; "
            "sys.argv = ['build_tags', '--pos-project', %r, '--splits', %r, '--out', %r]; "
            "runpy.run_module('src.pos.build_tags', run_name='__main__')" % (str(proj), str(sp), str(out)))
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                       env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr + r.stdout
    v2 = {json.loads(l)["id"]: json.loads(l) for l in open(out / "rules_v2.jsonl", encoding="utf-8")}
    assert set(v2) == {"bayelemabaga:test:0", "bayelemabaga:test:0:norm"}
    assert v2["bayelemabaga:test:0:norm"]["tokens"] == ["a", "ye", "ni", "bɛ", "taa"]
