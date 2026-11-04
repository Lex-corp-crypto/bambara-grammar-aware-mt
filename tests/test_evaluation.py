import csv

import pytest

from src.evaluation.error_analysis import has_marker, load_targeted, score_by_phenomenon
from src.evaluation.evaluate import (evaluate_model, fake_model,
                                     make_normalized_testset, normalize_for_eval)
from src.evaluation.metrics import bleu, chrf, paired_bootstrap

from src.evaluation.evaluate import (evaluate_fake, evaluate_model, fake_model,
                                     make_normalized_testset, normalize_for_eval)

def recs(n=40, prefix="t"):
    return [{"id": f"{prefix}:{i}", "source": "x", "split": "test",
             "fr": f"Phrase numéro {i}, je vais à la maison de mon père.",
             "bam": f"N bɛna taa fa ka so {i}, a ye ɲɛ ye."} for i in range(n)]


def test_chrf_bounds():
    refs = ["n ka taa so", "a ye ɲɛ ye"]
    assert chrf(refs, refs) == pytest.approx(100.0)
    assert chrf(["", ""], refs) == pytest.approx(0.0)
    assert 0 < chrf(["n ka taa", "a ye"], refs) < 100
    assert bleu(refs, refs) == pytest.approx(100.0)


def test_normalize_for_eval():
    assert normalize_for_eval("A b'a dun, ɲɛ !") == "a b'a dun ɲɛ"
    assert normalize_for_eval("apportons-le.") == "apportons-le"


def test_normalized_testset_keeps_alignment():
    r = recs(3)
    n = make_normalized_testset(r)
    assert [x["id"] for x in n] == [x["id"] + ":norm" for x in r]
    assert "," not in n[0]["fr"] and n[0]["fr"] == n[0]["fr"].lower()


def test_fake_models_give_expected_extremes():
    ts = {"test_in": recs(30), "test_in_norm": make_normalized_testset(recs(30))}
    for direction in ("fr2bam", "bam2fr"):
        o, _ = evaluate_fake("oracle", ts, direction)
        e, _ = evaluate_fake("empty", ts, direction)
        c, _ = evaluate_fake("copy", ts, direction)
        assert all(r["chrf"] == 100.0 for r in o)
        assert all(r["chrf"] == 0.0 for r in e)
        assert all(0 < r["chrf"] < 100 for r in c)


def test_bootstrap_detects_real_difference_and_no_difference():
    refs = [f"n ka taa fa ka so {i} a ye ɲɛ ye" for i in range(60)]
    good = list(refs)
    bad = [r.split(" a ye")[0] for r in refs]
    same = paired_bootstrap(good, list(good), refs, n_samples=200)
    assert same["diff"] == 0 and not same["significant"]
    diff = paired_bootstrap(good, bad, refs, n_samples=200)
    assert diff["significant"] and diff["prob_a_better"] == 1.0
    assert paired_bootstrap(good, bad, refs, 200, seed=1) == \
        paired_bootstrap(good, bad, refs, 200, seed=1)


def test_has_marker():
    assert has_marker("a tɛ taa", "tɛ|te")
    assert has_marker("a te taa", "tɛ|te")
    assert not has_marker("a ka taa", "tɛ|te")
    assert has_marker("denw bɛ taa", "-w")
    assert not has_marker("den bɛ taa", "-w")
    assert not has_marker("w", "-w")  # le seul "w" n'est pas un pluriel


def test_error_analysis_roundtrip(tmp_path):
    p = tmp_path / "t.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "phenomenon", "fr", "bam_reference", "marker"])
        w.writerow([1, "negation_te", "il ne part pas", "a tɛ taa", "tɛ|te"])
        w.writerow([2, "negation_te", "elle ne mange pas", "a tɛ dun", "tɛ|te"])
        w.writerow([3, "pluriel_w", "les enfants", "denw", "-w"])
    rows = load_targeted(p)
    res = score_by_phenomenon(["a tɛ taa", "a ka dun", "denw"], rows)
    assert res["negation_te"]["marker_rate"] == 0.5
    assert res["pluriel_w"]["marker_rate"] == 1.0 and res["pluriel_w"]["chrf"] == 100.0
    
def test_oracle_exact_even_when_source_is_already_normalized():
    r = [{"id": "a", "source": "x", "split": "t", "fr": "bonjour", "bam": "I ni ce."},
         {"id": "b", "source": "x", "split": "t", "fr": "Il part, oui.", "bam": "A taara."}]
    ts = {"test_in": r, "test_in_norm": make_normalized_testset(r)}
    rows, _ = evaluate_fake("oracle", ts, "fr2bam")
    assert all(x["chrf"] == 100.0 for x in rows)