"""Fabrique les variantes de qualité d'étiquettes (E2) à partir d'une source.

  python -m src.pos.make_variants --base data/tags/rules_v2.jsonl

Écrit à côté : random.jsonl, noise10.jsonl, noise30.jsonl, noise50.jsonl
"""
import argparse
import json
from pathlib import Path

from src.pos.noise import TAGSET_11, corrupt_tags, random_tags, sentence_rng

VARIANTS = {"random": None, "noise10": 0.10, "noise30": 0.30, "noise50": 0.50}


def make_variants(base_path, seed=0):
    base = Path(base_path)
    rows = [json.loads(l) for l in open(base, encoding="utf-8")]
    out = {}
    for name, rate in VARIANTS.items():
        path = base.parent / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                rng = sentence_rng(r["id"], seed)
                tags = (random_tags(len(r["tags"]), rng, TAGSET_11) if rate is None
                        else corrupt_tags(r["tags"], rate, rng, TAGSET_11))
                f.write(json.dumps({**r, "tags": tags}, ensure_ascii=False) + "\n")
        out[name] = path
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/tags/rules_v2.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for name, p in make_variants(a.base, a.seed).items():
        print("écrit", p)
