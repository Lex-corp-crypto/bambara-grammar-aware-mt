# experiments

Un dossier par question de recherche. Chacun lit `configs/experiments.yaml` et écrit dans `results/`.

| Dossier | Question |
|---|---|
| `data_scaling/` | L'aide grammaticale compte-t-elle davantage quand les données sont rares (10 / 25 / 50 / 100 %) ? |
| `tagset_comparison/` | 11 ou 24 étiquettes : la finesse du jeu change-t-elle le résultat ? |
| `tag_noise/` | À partir de quel taux d'erreur les tags deviennent-ils nuisibles ? |
| `domain_generalization/` | Le gain tient-il sur un autre domaine (oral, jeli-asr) ? |
