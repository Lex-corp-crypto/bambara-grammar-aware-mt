import pytest

from src.data.preprocess import clean_records, dedupe, drop_near_duplicates, key, normalize
from src.data.split_dataset import build_splits, nested_subsample, verify_no_overlap


def rec(i, bam, fr, source="bayelemabaga", split="train"):
    return {"id": f"{source}:{split}:{i}", "source": source, "split": split,
            "bam": bam, "fr": fr}


def test_key_ignores_case_and_punctuation():
    assert key("I ye ɲɛ, ye !") == key("i ye ɲɛ ye")


def test_clean_records_reasons():
    recs = [rec(0, "", "bonjour tout le monde"),
            rec(1, "a", "bonjour tout le monde"),
            rec(2, "n ka taa so", "je vais à la maison"),
            rec(3, "n ka taa so " * 3, "oui oui"),
            rec(4, "bonjour tout le monde", "Bonjour tout le monde")]
    kept, why = clean_records(recs)
    assert [r["id"] for r in kept] == ["bayelemabaga:train:2"]
    assert why["vide"] == 1 and why["trop_court"] == 1
    assert why["longueurs_incoherentes"] == 1 and why["fr_egal_bam"] == 1


def test_dedupe_either_side():
    recs = [rec(0, "n ka taa", "je pars"), rec(1, "N ka taa.", "je m'en vais"),
            rec(2, "a ye ɲɛ", "Je pars !")]
    kept, d = dedupe(recs)
    assert d == 2 and len(kept) == 1


def test_near_duplicate_detected():
    ref = [rec(0, "a b c d e f g h", "un deux trois quatre cinq six sept huit")]
    cand = [rec(1, "a b c d e f g h i", "autre chose complètement différente ici là bas"),
            rec(2, "x y z w v u t s", "rien à voir avec la référence du tout non")]
    kept, d = drop_near_duplicates(cand, ref)
    assert d == 1 and kept[0]["id"].endswith(":2")


def _corpus():
    def mk(src, split, n, start):
        return [rec(i, f"mot{i} ka taa so{i}", f"phrase{i} je vais maison{i}",
                    src, split) for i in range(start, start + n)]
    bay = {"train": mk("bayelemabaga", "train", 60, 0),
           "test": mk("bayelemabaga", "test", 10, 1000)}
    jeli = {"train": mk("jeli", "train", 30, 2000),
            "test": mk("jeli", "test", 10, 3000)}
    return bay, jeli


def test_build_splits_no_overlap_even_with_planted_leaks():
    bay, jeli = _corpus()
    leak_test = dict(bay["test"][0])                    # phrase de test_in...
    bay["train"].append({**leak_test, "id": "leak1"})   # ...glissée dans le train
    jeli["train"].append({**jeli["test"][0], "id": "leak2"})  # test_ood dans train jeli
    jeli["train"].append({**bay["train"][5], "id": "leak3", "source": "jeli"})  # doublon inter-train
    splits, report = build_splits(bay, jeli)
    ids = {n: {r["id"] for r in recs} for n, recs in splits.items()}
    assert "leak1" not in ids["train_bay"] and "leak2" not in ids["train_jeli"]
    assert "leak3" not in ids["train_jeli"]
    verify_no_overlap(splits)
    assert len(splits["test_in"]) == 10 and len(splits["test_ood"]) == 10


def test_verify_detects_overlap():
    a = [rec(0, "n ka taa", "je pars")]
    b = [rec(1, "N ka taa", "autre phrase ici")]
    with pytest.raises(AssertionError):
        verify_no_overlap({"x": a, "y": b})


def test_nested_subsample():
    recs = [rec(i, f"b{i}", f"f{i}") for i in range(200)]
    s10, s25, s50 = (nested_subsample(recs, f, seed=1) for f in (0.1, 0.25, 0.5))
    ids = lambda s: {r["id"] for r in s}
    assert len(s10) == 20 and ids(s10) <= ids(s25) <= ids(s50)
    assert ids(nested_subsample(recs, 0.1, 1)) == ids(s10)
    assert ids(nested_subsample(recs, 0.1, 2)) != ids(s10)
    
from src.data.load_corpus import data_files_for, split_of


def test_split_of():
    assert split_of("fr-bam/train/0000.parquet") == "train"
    assert split_of("fr-bam/test-00000.parquet") == "test"
    assert split_of("fr-bam/validation/x.csv") == "validation"
    assert split_of("fr-bam/dev.tsv") == "validation"
    assert split_of("fr-bam/README.md") is None


def test_data_files_for_filters_config_and_extension():
    files = ["README.md", "bayelemabaga.py", "fr-bam/train/0.parquet",
             "fr-bam/test/0.parquet", "bam-fr/train/0.parquet", "fr-bam/notes.md"]
    assert data_files_for(files, "fr-bam") == ["fr-bam/train/0.parquet",
                                               "fr-bam/test/0.parquet"]
    
class _FakeDS(list):
    def __init__(self, rows, cols):
        super().__init__(rows)
        self.column_names = cols


def test_to_records_translation_column():
    from src.data.load_corpus import _to_records
    ds = _FakeDS([{"translation": {"bam": "n ka taa", "fr": "je pars"}}], ["translation"])
    r = _to_records(ds, "bayelemabaga", "train")
    assert r == [{"id": "bayelemabaga:train:0", "source": "bayelemabaga",
                  "split": "train", "fr": "je pars", "bam": "n ka taa"}]


def test_to_records_flat_columns():
    from src.data.load_corpus import _to_records
    ds = _FakeDS([{"bam": "a", "fr": "b"}], ["bam", "fr"])
    assert _to_records(ds, "x", "t")[0]["bam"] == "a"