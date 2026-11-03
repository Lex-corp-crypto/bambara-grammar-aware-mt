# src/data

Du téléchargement aux splits reproductibles.

| Fichier | Rôle |
|---|---|
| `load_corpus.py` | Charge les corpus parallèles (fr, bam) depuis Hugging Face |
| `preprocess.py` | Tokenisation bambara (regex du module 01), nettoyage, filtres, déduplication |
| `split_dataset.py` | Splits fixes train / dev / test, sous-échantillons par graine |

Sortie : `data/processed/` et `data/splits/`.
