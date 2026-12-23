# data

Les données brutes, splits et annotations dérivées de CorBaMa ne sont **jamais poussées sur GitHub** (voir `.gitignore`).

## Structure locale
| Sous-dossier | Contenu |
|---|---|
| `raw/` | Données téléchargées telles quelles (Bayelemabaga, jeli-asr) |
| `processed/` | Vocabulaire réduit NLLB (`nllb_vocab/keep_ids.json`), tokeniseur SentencePiece baseline |
| `splits/` | Jeux disjoints (`train_bay.jsonl`, `train_jeli.jsonl`, `dev.jsonl`, `test_in.jsonl`, `test_ood.jsonl`, `report.json`) |
| `tags/` | Étiquettes POS par phrase (`rules_v1`, `rules_v2`, `bilstm`, `expert`, `expert_fine`, `noise*`, `random`, `const`, `hashw`) |
| `evaluation/` | Jeux ciblés pour l'analyse grammaticale (`candidats_cibles*.csv`, `verif_etiquettes*.csv`) |

## Sources et licences
| Source | Licence | Usage |
|---|---|---|
| **Bayelemabaga** | CC-BY-SA-4.0 | Corpus parallèle écrit principal |
| **jeli-asr (RobotsMali)** | CC BY 4.0 | Corpus oral pour l'évaluation hors-domaine (`test_ood`) |
| **CorBaMa** | Pas de redistribution | Local uniquement (entraînement du tagger `expert` et évaluation de précision) |
