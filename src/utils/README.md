# src/utils

| Fichier | Rôle |
|---|---|
| `reproducibility.py` | `set_seed(seed)` : fixe Python, NumPy et torch |
| `logging.py` | `get_logger()` et `append_run()` (un run = une ligne JSONL) |

Importer depuis la racine du projet (`from src.utils.logging import get_logger`),
jamais en lançant un script depuis ce dossier.
