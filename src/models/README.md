# src/models

Définition des architectures de traduction automatique et des codecs de tokenisation.

## Fichiers
| Fichier | Rôle |
|---|---|
| `baseline_mt.py` | Petit Transformer (`MarianMTModel`, entraîné depuis zéro) avec tokeniseur `SentencePiece` partagé (`SPTokenizer`, `train_tokenizer`, `build_model`, `translate`). |
| `nllb.py` | Adaptation de **NLLB-200 distilled 600M** pour CPU/GPU : `NllbCodec` (encodage avec ou sans étiquettes alignées par offsets), réduction chirurgicale du vocabulaire (`build_keep_ids`, `trim_vocab`, ~256k → ~20k jetons), gel sélectif (`apply_freeze`), sauvegarde/reprise des seuls tenseurs entraînables (`save_trainable`, `load_trainable`), décodage `TagAwareNoRepeat` et `translate_nllb`. |
| `multitask_mt.py` | Stub initial ; l'entraînement multitâche NLLB (tête auxiliaire de prédiction de tags par sous-mot) est intégré dans `src/training/nllb_trainer.py` et `src/training/train_nllb.py`. |

## Licence
Le modèle de base `facebook/nllb-200-distilled-600M` est soumis à la licence **CC-BY-NC-4.0** (usage académique et non commercial uniquement).
