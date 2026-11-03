# Bambara Grammar-Aware MT

Traduction automatique français - bambara assistée par l'information morphosyntaxique (POS).

## Question de recherche
L'apprentissage explicite de la grammaire du bambara améliore-t-il la traduction ?
Dans quelles conditions (peu de données, tags de qualité variable, changement de domaine) et à quel prix ?
Un résultat négatif est un résultat valide : le but est de mesurer, pas de prouver.

## Méthodes comparées
- **baseline** : aucune information grammaticale
- **interleaved** : le modèle écrit `mot|TAG` (fr vers bam)
- **tags_input** : la source bambara est accompagnée de ses tags (bam vers fr uniquement)
- **multitask** : traduction + prédiction du tag de chaque mot bambara

Deux tailles de modèle : un petit Marian entraîné depuis zéro, et NLLB-200 600M.

## Expériences
| Dossier | Question |
|---|---|
| `experiments/data_scaling` | Quantité de données (10, 25, 50, 100 %) |
| `experiments/tagset_comparison` | 11 ou 24 étiquettes |
| `experiments/tag_noise` | Qualité des tags : règles, BiLSTM, aléatoire, bruités |
| `experiments/domain_generalization` | Entraîné sur Bayelemabaga, testé sur l'oral (jeli-asr) |

Évaluation : chrF++, plusieurs graines, bootstrap apparié, jeu de test ciblé
(négation, postpositions, pluriel, `ye`).

## Données et droits
| Source | Licence | Usage |
|---|---|---|
| Bayelemabaga | CC-BY-SA-4.0 | Corpus parallèle principal |
| jeli-asr (RobotsMali) | CC BY 4.0 | Corpus oral, test de domaine |
| CorBaMa | Pas de droit de partage | Local uniquement, jamais poussé |

Les données ne sont pas dans ce dépôt (voir `.gitignore` et `data/README.md`).
NLLB-200 est sous licence CC-BY-NC-4.0 : usage non commercial.
Les splits garantissent l'absence de chevauchement entre test et entraînement
(`src/data/split_dataset.py`).

## Installation
    pip install -r requirements.txt
    python -m pytest -q tests

## Avancement
- [x] Étape 1 : socle (graines, journal, dépendances)
- [x] Étape 2 : couche données et splits sans chevauchement
- [ ] Étape 3 : métriques et évaluation
- [ ] Étape 4 : baseline
- [ ] Étape 5 : adaptateur POS
- [ ] Étape 6 : variantes grammaticales
- [ ] Étape 7 : expériences
- [ ] Étape 8 : résultats et figures
- [ ] Étape 9 : site (FastAPI + React)

## Auteur
Amadou H, stage RobotsMali, encadrant Yacouba Diarra.

Voir le README de chaque dossier pour le détail des modules.
