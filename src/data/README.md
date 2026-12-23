# src/data

Couche d'ingestion, de normalisation et de découpage des corpus parallèles français–bambara.  
Ce module fournit des enregistrements JSONL normalisés sans dépendance aux couches modèle ou POS.

## Fichiers
| Fichier | Rôle |
|---|---|
| `load_corpus.py` | Télécharge et lit les corpus parallèles (**Bayelemabaga**, **jeli-asr**) depuis Hugging Face (contourne les restrictions de script `datasets >= 4` en lisant directement les fichiers Parquet/JSON/CSV). |
| `preprocess.py` | Tokenisation bambara (`TOKEN_RE`), nettoyage Unicode, filtrage des longueurs/ratios et détection de doublons exacts ou quasi-dupliqués (`key`, `clean_records`, `dedupe`, `drop_near_duplicates`). |
| `split_dataset.py` | Construit des splits strictement disjoints par ordre de priorité (`test_in` > `test_ood` > `dev` > `train_bay` > `train_jeli`) et génère les sous-échantillons emboîtés par fraction et graine. |

## Entrées / Sorties
- **Entrée :** dépôts Hugging Face (`RobotsMaliAI/bayelemabaga`, `RobotsMali/jeli-asr`).
- **Sortie :** `data/splits/{train_bay,train_jeli,dev,test_in,test_ood}.jsonl` et `report.json`.

## Usage
```bash
python -m src.data.split_dataset --out data/splits
```
