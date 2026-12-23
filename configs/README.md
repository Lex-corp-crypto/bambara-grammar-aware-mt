# configs

Fichiers YAML centralisant les hyperparamètres et chemins de référence. Aucune valeur de réglage n'est codée en dur dans les scripts d'entraînement.

| Fichier | Contenu |
|---|---|
| `baseline.yaml` | Paramètres du petit Transformer Marian de zéro (`tokenizer`, architecture `d_model=256 / 3 couches`, `lr=0.0007`, `epochs=40`, `beam=4`). |
| `nllb.yaml` | Paramètres de NLLB-200 600M (`model_name`, `keep_ids: data/processed/nllb_vocab/keep_ids.json`, `freeze`, `optim`, `max_len=128`, `beam=4`, `no_repeat_ngram_size=3`). |
| `multitask.yaml` | Emplacement prévu pour les réglages multitâches dédiés (actuellement pilotés via les options CLI `--method multitask --aux-weight` de `train_nllb.py`). |
| `experiments.yaml` | Emplacement prévu pour les grilles de campagnes (pilotées par les scripts de file et campagnes `results/nllb_ep*`). |
