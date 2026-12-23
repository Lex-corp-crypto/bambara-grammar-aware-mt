# src/pos

Couche morphosyntaxique isolée. Elle assure l'étiquetage grammatical du bambara, la génération de variantes contrôlées/bruitées et le formatage en ligne (`mot|TAG|`), tout en garantissant l'indépendance totale vis-à-vis de la couche modèle.

## Fichiers
| Fichier | Rôle |
|---|---|
| `tagged.py` | Manipulation pure du format étiqueté en ligne (`inline`, `inline_compact`, `parse_tagged`, `strip_tags`, `strip_any`, `tokens_of`, `token_spans`). Retirer les étiquettes restitue le texte d'origine caractère pour caractère. |
| `tagged_data.py` | Charge une source `data/tags/<source>.jsonl`, vérifie l'alignement strict mot-à-mot (`check_tagged`), applique les formats `compact` (`mot\|N`) ou `closed` (`mot\|NOM\|`), et calcule les statistiques de couverture. |
| `noise.py` | Définit `TAGSET_11` et génère des étiquettes aléatoires (`random_tags`) ou corrompues (`corrupt_tags`) de façon déterministe par phrase (`crc32(sent_id)`). |
| `make_variants.py` | Produit `random.jsonl`, `noise10.jsonl`, `noise30.jsonl` et `noise50.jsonl` à partir d'une source de base. |
| `build_tags.py` | Appelle le tagger du projet POS externe (sans copier son code) pour produire `rules_v1`, `rules_v2` et `bilstm` dans `data/tags/`. |
| `train_corbama_tagger.py` | Entraîne en local un BiLSTM 2 couches (mot + caractères) sur **CorBaMa** (découpé par fichier sans fuite) pour produire `expert.jsonl` (11 étiquettes) et `expert_fine.jsonl` (24 étiquettes + `PUNCT`). |
| `accuracy_corbama.py` | Mesure la précision des différentes sources d'étiquettes face aux annotations expertes CorBaMa (n'affiche que des pourcentages agrégés). |
| `pos_adapter.py` | Ancien stub conservé pour compatibilité (l'interface effective passe par `tagged_data.py` et `build_tags.py`). |

## Sources d'étiquettes supportées
`rules_v1`, `rules_v2`, `bilstm`, `random`, `noise10`, `noise30`, `noise50`, `expert`, `expert_fine` (ainsi que `const` et `hashw` générés par `make_controls.py`).  
*Note :* les fichiers générés dans `data/tags/` et `results/tagger/` sont locaux uniquement (ignorés par GitHub).
