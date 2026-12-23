# tests

Suite de tests unitaires et d'intégration `pytest` (58 tests, sans téléchargement Hugging Face ni dépendance à CorBaMa).

| Fichier | Couverture |
|---|---|
| `test_utils.py` | Reproductibilité (`set_seed`) et journalisation JSONL |
| `test_data.py` | Normalisation, déduplication, splits disjoints et sous-échantillons emboîtés |
| `test_evaluation.py` | `chrF++`, `BLEU`, bootstrap apparié, normalisation et analyse ciblée |
| `test_baseline.py` | Tokeniseur SentencePiece, modèle Marian et boucle `fit()` sur jeu synthétique |
| `test_queue.py` | File d'attente `run_queue.py`, verrous et cohérence des `run_id` |
| `test_pos.py` | Format `mot\|TAG\|`, bruit déterministe et construction simulée des étiquettes |
| `test_nllb.py` | Codec NLLB, `trim_vocab` sans changement de logits, reprise exacte et gel |
| `test_tagged_nllb.py` | `TagAwareNoRepeat`, variantes `interleaved` / `tags_input` / `multitask` de bout en bout |

Lancer depuis la racine du projet :
```bash
python -m pytest -q
```
