# src/pos

Point d'entrée unique pour les étiquettes grammaticales, afin de garder le traducteur et le tagger séparés.

| Fichier | Rôle |
|---|---|
| `pos_adapter.py` | Fournit un tag par mot bambara selon la source : `rules`, `bilstm`, `random`, `noiseXX`, `expert` (local) |

Les sources `rules` et `bilstm` réutilisent le lexique et le BiLSTM du projet de POS tagging.
Jeu d'étiquettes : 11 par défaut, 24 en local uniquement.
