# src/training

| Fichier | Rôle |
|---|---|
| `trainer.py` | Boucle d'entraînement commune, sélection sur la perte de validation |
| `train_baseline.py` | Lancer un entraînement sans grammaire à partir de `configs/baseline.yaml` |
| `train_multitask.py` | Lancer un entraînement multitâche à partir de `configs/multitask.yaml` |

Chaque run écrit une ligne dans `results/metrics/runs.jsonl`.
