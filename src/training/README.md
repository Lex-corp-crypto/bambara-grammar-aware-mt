# src/training

Orchestration des entraînements, gestion des reprises après interruption et file d'attente multi-terminaux.

## Fichiers
| Fichier | Rôle |
|---|---|
| `trainer.py` | Boucle d'entraînement pour le Transformer de zéro (`make_batches` groupés par longueur, `collate`, `fit` avec arrêt précoce sur la perte de validation). |
| `train_baseline.py` | CLI pour entraîner et évaluer la baseline Marian à partir de `configs/baseline.yaml`. |
| `nllb_trainer.py` | Moteur d'entraînement NLLB-200 reprenable : lots déterministes par époque (`seed * 100003 + epoch`), accumulation de gradients, perte auxiliaire multitâche optionnelle, checkpoint périodique et mesure de temps hors mise en veille (`time.monotonic`). |
| `train_nllb.py` | CLI principale NLLB supportant `--check`, `--benchmark`, `--zero-shot` et les 4 méthodes (`baseline`, `interleaved`, `tags_input`, `multitask`), avec options de gel, d'étiquettes et de décodage. |
| `run_queue.py` | File d'attente parallélisable avec fichiers verrous (`claims/`) pour exécuter une grille de runs sans collision entre terminaux (`--dry-run`, `--max-hours`, `--reset-locks`). |
| `train_multitask.py` | Stub initial (remplacé par `python -m src.training.train_nllb --method multitask`). |

## Usage typique
```bash
python -m src.training.train_nllb --direction fr2bam --method baseline --fraction 1.0 --seed 0
python -m src.training.train_nllb --direction fr2bam --method interleaved --tags expert --fraction 0.1 --epochs 5
```
Chaque entraînement terminé enregistre ses métriques dans le `runs.jsonl` du répertoire cible (`--out`).
