# results

Stockage des résultats d'entraînement et d'évaluation (chaque campagne conserve son propre `runs.jsonl`, ses journaux `logs/` et ses prédictions `hyps/`). Les poids `.pt` et fichiers locaux volumineux restent exclus de GitHub.

| Sous-dossier | Contenu |
|---|---|
| `nllb/` | Entraînements NLLB principaux (dont le modèle 100 % `nllb_fr2bam_none_f1.0_s0.pt` servi par l'application web), études de décodage et zéro-shot |
| `nllb_ep1_blocs/` | Campagne par blocs appariés à 1 époque (coût du format intercalé) |
| `nllb_ep5_sess/`, `nllb_ep5_dose/`, `nllb_ep5_ctrl/` | Campagnes par blocs appariés à 5 époques (sources d'étiquettes, dose-réponse, contrôles `const`/`hashw`) |
| `colab/` | Répliques multi-graines (`s0`, `s1`, `s2`) de la baseline NLLB sur 10 / 25 / 50 / 100 % |
| `scratch/`, `scratch2/`, `metrics/` | Runs du Transformer entraîné depuis zéro |
| `tagger/`, `tagger_smoke/` | Poids et rapports d'évaluation locaux de l'étiqueteur CorBaMa |
| `figures/`, `tables/` | Sorties intermédiaires de résultats (les figures et tableaux finaux sont dans `figures/` et `tableaux/` à la racine) |
