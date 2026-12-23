# src/evaluation

Chaîne d'évaluation quantitative et linguistique des modèles de traduction.

## Fichiers
| Fichier | Rôle |
|---|---|
| `metrics.py` | Calcul de **chrF++** (`CHRF(word_order=2)`, métrique principale adaptée à la morphologie du bambara), **BLEU** (indicatif) et test de significativité par **bootstrap apparié** (`paired_bootstrap`). |
| `normalize.py` | Normalisation légère (`normalize_for_eval`, `make_normalized_testset`) sans dépendance à `sacrebleu` pour séparer l'effet du format (casse/ponctuation) de l'effet de domaine. |
| `evaluate.py` | Évalue n'importe quelle fonction `list[str] -> list[str]` sur `test_in` (écrit), `test_in_norm` (normalisé) et `test_ood` (oral `jeli-asr`), et exporte les hypothèses en JSONL. |
| `error_analysis.py` | Évaluation ciblée sur un jeu CSV de phénomènes grammaticaux (`negation_te`, `postposition`, `pluriel_w`, `ye`, etc.) : calcule le chrF++ et le taux de présence exacte des marqueurs attendus (`has_marker`, `score_by_phenomenon`). |
