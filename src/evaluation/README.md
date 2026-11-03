# src/evaluation

| Fichier | Rôle |
|---|---|
| `metrics.py` | chrF++ et test de significativité par bootstrap apparié |
| `evaluate.py` | Génère les traductions du jeu de test et calcule les scores |
| `error_analysis.py` | Erreurs sur le jeu ciblé : négation, postpositions, pluriel, `ye` |

BLEU seul ne suffit pas pour une langue à morphologie riche : on rapporte chrF++.
