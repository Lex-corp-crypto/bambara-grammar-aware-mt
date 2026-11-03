# data

Les données ne sont **jamais poussées sur GitHub** (voir `.gitignore`).
Recréer les sous-dossiers en local : `mkdir -p data/{raw,processed,splits,evaluation}`.

| Sous-dossier | Contenu |
|---|---|
| `raw/` | Données téléchargées telles quelles (Bayelemabaga, jeli-asr, ...) |
| `processed/` | Paires nettoyées et tokenisées, tags appariés |
| `splits/` | Indices train / dev / test et sous-échantillons (10, 25, 50, 100 %) |
| `evaluation/` | Jeu de test ciblé (négation, postpositions, pluriel, `ye`) |

## Sources et droits (à tenir à jour)
| Source | Licence | Usage ici |
|---|---|---|
| Bayelemabaga | CC-BY-SA-4.0 | Corpus parallèle principal |
| jeli-asr (RobotsMali) | CC BY 4.0 | Corpus parallèle oral, test de changement de domaine |
| CorBaMa | Pas de droit de partage | Local uniquement, jamais poussé |
