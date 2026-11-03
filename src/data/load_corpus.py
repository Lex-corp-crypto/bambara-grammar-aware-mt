"""Chargement des corpus parallèles depuis Hugging Face.

Chaque fonction retourne {split: [ {"id","source","split","fr","bam"}, ... ]}.

Bayelemabaga est publié avec un script de chargement que `datasets` >= 4
refuse. On contourne : on liste les fichiers du dépôt, on télécharge ceux de
la config demandée, et on les lit avec le lecteur adapté (parquet, json, csv).
"""
from pathlib import Path

REPO_BAY = "RobotsMaliAI/bayelemabaga"
DATA_EXT = {".parquet": "parquet", ".jsonl": "json", ".json": "json",
            ".csv": "csv", ".tsv": "csv"}


def _pick(cols, prefixes):
    for c in cols:
        if c.lower().startswith(prefixes):
            return c
    raise KeyError(f"Aucune colonne ne commence par {prefixes} dans {list(cols)}")


def split_of(path):
    """Déduit le split (train / test / validation) du chemin d'un fichier."""
    parts = path.lower().replace("\\", "/").split("/")
    for p in parts:
        for name, split in (("train", "train"), ("test", "test"),
                            ("valid", "validation"), ("dev", "validation")):
            if p.startswith(name):
                return split
    return None


def data_files_for(all_files, config):
    """Fichiers de données (par extension) rangés sous `config/`."""
    return [f for f in all_files
            if f.startswith(config + "/") and Path(f).suffix.lower() in DATA_EXT]


def _to_records(ds, source, split):
    """Gère deux formats : colonnes `bam` / `fr` à plat, ou une colonne
    `translation` qui contient un dict {"bam": ..., "fr": ...}."""
    cols = list(ds.column_names)
    if "translation" in cols:
        keys = list(ds[0]["translation"].keys())
        bam, fr = _pick(keys, ("bam", "bm")), _pick(keys, ("fr",))
        pairs = ((r["translation"][fr], r["translation"][bam]) for r in ds)
    else:
        bam, fr = _pick(cols, ("bam", "bm")), _pick(cols, ("fr",))
        pairs = ((r[fr], r[bam]) for r in ds)
    return [{"id": f"{source}:{split}:{i}", "source": source, "split": split,
             "fr": f, "bam": b} for i, (f, b) in enumerate(pairs)]


def load_bayelemabaga(config="fr-bam"):
    """Corpus parallèle principal (CC-BY-SA-4.0)."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    files, revision = [], None
    for revision in (None, "refs/convert/parquet"):
        everything = HfApi().list_repo_files(REPO_BAY, repo_type="dataset",
                                             revision=revision)
        files = data_files_for(everything, config)
        if files:
            break
    if not files:
        print(f"Aucun fichier de données sous '{config}/'. Fichiers du dépôt :")
        for f in everything[:60]:
            print("  ", f)
        raise FileNotFoundError("Envoie-moi cette liste pour adapter le chargeur.")
    print(f"{len(files)} fichiers trouvés (revision={revision}) :")
    for f in files:
        print("  ", f, "->", split_of(f))

    by_split = {}
    for f in files:
        s = split_of(f)
        if s:
            by_split.setdefault(s, []).append(
                hf_hub_download(REPO_BAY, f, repo_type="dataset", revision=revision))
    out = {}
    for s, paths in by_split.items():
        ext = Path(paths[0]).suffix.lower()
        kw = {"delimiter": "\t"} if ext == ".tsv" else {}
        ds = load_dataset(DATA_EXT[ext], data_files=paths, split="train", **kw)
        out[s] = _to_records(ds, "bayelemabaga", s)
    if "validation" in out:  # le dev est re-tiré plus tard, avec graine fixe
        out["train"] = out.get("train", []) + out.pop("validation")
    if "train" not in out or "test" not in out:
        raise KeyError(f"Splits trouvés : {list(out)} ; il faut train et test.")
    return out


def load_jeli(config="jeli-asr"):
    """Corpus oral aligné (CC BY 4.0), lu en flux pour ne pas télécharger
    inutilement l'audio. Colonnes utilisées : bam et french."""
    from datasets import load_dataset
    try:
        dd = load_dataset("RobotsMali/jeli-asr", config, streaming=True)
    except ValueError as e:
        print("Config jeli introuvable :", e)
        raise
    out = {}
    for split, ds in dd.items():
        cols = list(ds.features) if ds.features else None
        if cols is None:
            raise KeyError("Colonnes inconnues en flux ; envoie-moi cette erreur.")
        bam, fr = _pick(cols, ("bam", "bm")), _pick(cols, ("fr",))
        ds = ds.select_columns([bam, fr])  # l'audio n'est pas décodé
        out[split] = [{"id": f"jeli:{split}:{i}", "source": "jeli", "split": split,
                       "fr": r[fr], "bam": r[bam]} for i, r in enumerate(ds)]
        print(f"jeli {split} : {len(out[split])} lignes")
    return out