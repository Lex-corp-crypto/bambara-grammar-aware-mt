"""Splits reproductibles et sans chevauchement.

Ordre de priorité (le premier qui réclame une phrase la garde) :
    1. test_in   : test officiel de Bayelemabaga (même domaine)
    2. test_ood  : test de jeli (domaine oral)
    3. dev       : 5 % de Bayelemabaga, graine fixe
    4. train_bay : reste de Bayelemabaga
    5. train_jeli: train de jeli (option "plus de données")
Une phrase est retirée d'un split si elle (ou presque) figure dans un split
de priorité supérieure, sur le côté bambara OU français.

Usage :  python -m src.data.split_dataset --out data/splits
"""
import argparse
import json
import random
from pathlib import Path

from src.data.preprocess import (clean_records, dedupe, drop_near_duplicates,
                                 key, keys_of)

ORDER = ["test_in", "test_ood", "dev", "train_bay", "train_jeli"]


def build_splits(bay, jeli, dev_frac=0.05, dev_seed=123):
    """bay, jeli : {split: [records]}. Retourne (splits, rapport)."""
    report = {}

    def prep(name, recs):
        recs, why = clean_records(recs)
        report[name] = {"après_nettoyage": len(recs), "rejets": dict(why)}
        return recs

    bay_train = prep("bay_train_brut", bay["train"])
    bay_test = prep("bay_test_brut", bay["test"])
    jeli_train = prep("jeli_train_brut", jeli["train"])
    jeli_test = prep("jeli_test_brut", jeli["test"])

    splits, claimed_b, claimed_f, claimed_recs = {}, set(), set(), []

    def claim(name, recs, near=True):
        recs, d1 = dedupe(recs, claimed_b, claimed_f)
        d2 = 0
        if near and claimed_recs:
            recs, d2 = drop_near_duplicates(recs, claimed_recs)
        splits[name] = recs
        report[name] = {"final": len(recs), "doublons_exacts_retirés": d1,
                        "quasi_doublons_retirés": d2}
        kb, kf = keys_of(recs)
        claimed_b.update(kb)
        claimed_f.update(kf)
        claimed_recs.extend(recs)

    claim("test_in", bay_test, near=False)
    claim("test_ood", jeli_test)

    # dev tiré de Bayelemabaga train, graine fixe indépendante des expériences
    pool = list(bay_train)
    random.Random(dev_seed).shuffle(pool)
    n_dev = int(len(pool) * dev_frac)
    claim("dev", pool[:n_dev])
    claim("train_bay", pool[n_dev:])
    claim("train_jeli", jeli_train)
    verify_no_overlap(splits)
    return splits, report


def verify_no_overlap(splits):
    """Lève une erreur si deux splits partagent une clé bambara ou française."""
    names = list(splits)
    ks = {n: keys_of(splits[n]) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for side, idx in (("bam", 0), ("fr", 1)):
                common = ks[a][idx] & ks[b][idx]
                if common:
                    raise AssertionError(
                        f"Chevauchement {a} / {b} ({side}) : {len(common)} phrases")
    # doublons internes
    for n in names:
        kb = [key(r["bam"]) for r in splits[n]]
        if len(kb) != len(set(kb)):
            raise AssertionError(f"Doublons internes dans {n}")


def nested_subsample(records, fraction, seed):
    """Sous-échantillon emboîté : pour une graine donnée, les 10 % sont inclus
    dans les 25 %, eux-mêmes inclus dans les 50 %, etc. Les variations entre
    fractions viennent donc de la quantité, pas du tirage."""
    idx = list(range(len(records)))
    random.Random(seed).shuffle(idx)
    k = int(round(len(records) * fraction))
    return [records[i] for i in sorted(idx[:k])]


def save(splits, report, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    from src.data.load_corpus import load_bayelemabaga, load_jeli
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--jeli-config", default="jeli-asr")
    a = ap.parse_args()
    splits, report = build_splits(load_bayelemabaga(), load_jeli(a.jeli_config))
    save(splits, report, a.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print({n: len(r) for n, r in splits.items()})