# experiments

Organisation conceptuelle des axes expérimentaux du mémoire. Les exécutions effectives sont lancées via `src/training/train_nllb.py` / `run_queue.py` et stockées dans `results/`.

| Axe | Question étudiée |
|---|---|
| `data_scaling/` | Impact de la fraction d'entraînement (`10 %`, `25 %`, `50 %`, `100 %`) sur la baseline et les variantes |
| `tagset_comparison/` | Comparaison du jeu à 11 étiquettes (`expert`) contre 24 étiquettes (`expert_fine`) |
| `tag_noise/` | Courbe dose-réponse selon la qualité des étiquettes (`expert`, `bilstm`, `rules_v1/v2`, `noise10/30/50`, `random`) et contrôles sans grammaire (`const`, `hashw`) |
| `domain_generalization/` | Généralisation de l'écrit (`test_in`, `test_in_norm`) vers l'oral (`test_ood` / `jeli-asr`) |
