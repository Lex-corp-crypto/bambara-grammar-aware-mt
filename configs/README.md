# configs

Réglages des entraînements, un fichier YAML par type de modèle.

| Fichier | Contenu |
|---|---|
| `baseline.yaml` | Modèle sans grammaire : modèle de base, taux d'apprentissage, époques, taille de lot |
| `multitask.yaml` | Idem + poids de la perte de tags (`lam`) et jeu d'étiquettes (11 ou 24) |
| `experiments.yaml` | Grille des expériences : graines, fractions de données, sources de tags |

Règle : aucune valeur de réglage n'est écrite en dur dans le code, tout passe par ces fichiers.
