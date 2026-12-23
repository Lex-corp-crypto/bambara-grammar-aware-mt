# src/utils

Socle utilitaire transverse utilisé par l'ensemble des autres modules.

## Fichiers
| Fichier | Rôle |
|---|---|
| `reproducibility.py` | `set_seed(seed)` : fixe simultanément `PYTHONHASHSEED`, `random`, `numpy` et `torch` (CPU/CUDA). |
| `logging.py` | `get_logger()` (console + fichier horodaté) et `append_run()` (écriture atomique d'une ligne par exécution dans `runs.jsonl`). |

Toujours importer depuis la racine du projet (`python -m ...` ou `from src.utils.logging import get_logger`).
