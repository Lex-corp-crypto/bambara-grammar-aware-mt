# Bambara Grammar-Aware MT

Traduction automatique français ↔ bambara assistée par l'information morphosyntaxique (étiquettes grammaticales / POS), avec évaluation rigoureuse par blocs appariés et interface web de démonstration.

## Question de recherche et résultats clés
**Question :** l'apprentissage explicite de la grammaire du bambara améliore-t-il la traduction automatique neuronale à faibles ressources, dans quelles conditions (quantité de données, durée d'entraînement, qualité des étiquettes, changement de domaine) et à quel prix ?

**Constats principaux (chrF++, `fr → bam`, NLLB-200 distillé 600M, faisceau 4, sans répétition de trigrammes) :**
- **Modèle de référence (100 % des données, sans étiquettes) :** `26,33` sur `test_in`, `26,11` sur `test_in_norm` et `31,65` sur `test_ood` (contre `22,43 / 22,39 / 30,42` sans réglage fin, et `8,86 / 8,07 / 7,36` pour un petit Transformer entraîné de zéro).
- **Effet de la durée d'entraînement :** à 1 époque, le format d'étiquettes intercalées (`mot|TAG`) pénalise le modèle (`−0,7` à `−1,9` chrF++). À 5 époques, ce coût disparaît et un léger gain apparaît (`+0,3` à `+0,7` chrF++).
- **Contrôles sans grammaire (`const`, `hashw`) et gradient de bruit :** une étiquette constante dépourvue d'information grammaticale (`const`) reproduit le même gain que l'étiqueteur expert (`CorBaMa`). Dans ce cadre expérimental, nos données ne montrent donc pas de gain propre à l'information grammaticale explicite — ce qui justifie le déploiement du modèle baseline sans étiquettes dans l'application web.

---

## Modularité et architecture du projet

Le dépôt est organisé en **couches strictement découplées** : chaque brique a une responsabilité unique, communique via des formats explicites (JSONL, YAML, dictionnaires Python standardisés) et peut être testée ou remplacée indépendamment.

```text
configs/*.yaml                 Paramètres centralisés (aucune constante métier en dur)
       │
       ▼
src/utils/                     Socle transverse : graines déterministes & journal JSONL
       │
       ▼
src/data/                      Chargement HF, tokenisation, nettoyage, splits sans fuite
       │
       ├──────────────────────► data/splits/ (train_bay, train_jeli, dev, test_in, test_ood)
       │                              │
       ▼                              ▼
src/pos/                       Couche morphosyntaxique isolée (règles, BiLSTM, CorBaMa, bruit)
       │                              │
       └──────────────► data/tags/<source>.jsonl
                                      │
                                      ▼
src/models/ + src/training/    Modèles (Marian from-scratch, NLLB-200 réduit) & boucles reprenables
       │
       ▼
src/evaluation/                Métriques (chrF++, BLEU, bootstrap) & normalisation multi-domaines
       │
       ▼
results/ ──► figures.py / tableau_*.py ──► memoire/ (LaTeX) & webapp/ (FastAPI + React)
```

### Principes de modularité appliqués
1. **Séparation stricte données / grammaire / traduction :** le module `src/pos/` produit des annotations par phrase indexées par identifiant (`data/tags/<source>.jsonl`) et des fonctions pures d'insertion/suppression de balises (`src/pos/tagged.py`). Les modèles de traduction ne dépendent jamais directement du code du tagger externe.
2. **Abstraction du modèle par fonction (`evaluate.py`) :** la chaîne d'évaluation attend uniquement une fonction `list[str] -> list[str]`, ce qui permet de tester métriques, normalisation et analyse d'erreurs avec des modèles factices sans charger PyTorch ni Hugging Face.
3. **Configuration externalisée (`configs/*.yaml`) :** hyperparamètres, chemins de vocabulaire réduit et options de décodage sont regroupés dans des fichiers YAML surchargeables en ligne de commande.
4. **Reprise et parallélisme par verrous :** l'entraînement NLLB (`src/training/nllb_trainer.py`) reconstruit les lots de manière déterministe par époque et sauvegarde régulièrement l'état optimiseur + lot ; `src/training/run_queue.py` coordonne plusieurs ouvriers via des fichiers verrous.
5. **Indépendance des sorties :** les scripts racine (`figures.py`, `tableau_consolide.py`, `tableau_blocs2.py`) agrègent les journaux `runs.jsonl` par blocs appariés (même graine dans une même session) vers `figures/`, `tableaux/` et `memoire/`.

---

## Cartographie des modules

| Dossier / Fichier | Rôle | Documentation |
|---|---|---|
| `src/utils/` | Reproductibilité (`set_seed`), journalisation structurée (`runs.jsonl`) | [src/utils/README.md](src/utils/README.md) |
| `src/data/` | Téléchargement HF, prétraitement, déduplication et splits sans chevauchement | [src/data/README.md](src/data/README.md) |
| `src/pos/` | Format `mot\|TAG\|`, étiqueteur CorBaMa, sources `rules` / `bilstm` / bruitées | [src/pos/README.md](src/pos/README.md) |
| `src/models/` | Transformer Marian de zéro (`baseline_mt.py`) et NLLB-200 optimisé CPU (`nllb.py`) | [src/models/README.md](src/models/README.md) |
| `src/training/` | Boucles reprenables (`trainer.py`, `nllb_trainer.py`), CLI (`train_nllb.py`) et file (`run_queue.py`) | [src/training/README.md](src/training/README.md) |
| `src/evaluation/` | `chrF++`, `BLEU`, bootstrap apparié, normalisation et analyse ciblée | [src/evaluation/README.md](src/evaluation/README.md) |
| `configs/` | Réglages YAML (`baseline.yaml`, `nllb.yaml`, etc.) | [configs/README.md](configs/README.md) |
| `data/` | Corpus bruts, splits et jeux ciblés (exclus de GitHub) | [data/README.md](data/README.md) |
| `results/` | Journaux `runs.jsonl`, hypothèses, poids locaux et diagnostics | [results/README.md](results/README.md) |
| `tests/` | Suite `pytest` complète (58 tests sans téléchargement réseau) | [tests/README.md](tests/README.md) |
| `webapp/` | Application web de démonstration (FastAPI + React/Vite) | [webapp/README.md](webapp/README.md) |
| `memoire/` | Sources LaTeX du mémoire et figures vectorielles | — |
| `figures.py`, `tableau_*.py`, `make_controls.py` | Génération des contrôles sans grammaire, tableaux appariés et figures | — |

---

## Méthodes comparées
- **`baseline`** : traduction directe sans aucune information grammaticale.
- **`interleaved`** : le modèle génère des mots annotés en ligne (`mot|TAG` ou `mot|TAG|`) côté bambara (`fr → bam`), avec blocage des répétitions ignorant les balises (`TagAwareNoRepeat`).
- **`tags_input`** : la source bambara est enrichie de ses étiquettes (`bam → fr`).
- **`multitask`** : traduction accompagnée d'une tête auxiliaire prédisant l'étiquette de chaque sous-mot bambara.

---

## Données, modèles et licences

| Ressource | Licence | Usage dans le projet |
|---|---|---|
| **Bayelemabaga** | CC-BY-SA-4.0 | Corpus parallèle écrit principal |
| **jeli-asr (RobotsMali)** | CC BY 4.0 | Corpus oral utilisé pour le test hors-domaine (`test_ood`) |
| **CorBaMa** | Usage local uniquement (pas de redistribution) | Entraînement de l'étiqueteur `expert` / `expert_fine` et mesure de précision (jamais poussé) |
| **NLLB-200 distilled 600M** | CC-BY-NC-4.0 | Modèle pré-entraîné de base (usage non commercial uniquement) |

Les corpus bruts, splits, étiquettes dérivées de CorBaMa et poids `.pt` sont exclus du dépôt via [`.gitignore`](.gitignore). Les splits garantissent l'absence de chevauchement entre `test_in`, `test_ood`, `dev` et `train_*` (`src/data/split_dataset.py`).

---

## Installation, tests et lancement

### 1. Environnement Python & tests
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

### 2. Exemple d'entraînement / évaluation NLLB
```bash
python -m src.training.train_nllb --check
python -m src.training.train_nllb --direction fr2bam --method baseline --fraction 1.0 --seed 0
python -m src.training.train_nllb --direction fr2bam --method interleaved --tags expert --fraction 0.1 --epochs 5
```

### 3. Lancer l'application web (API FastAPI + interface React)
```bash
# Terminal 1 : API + modèle (depuis la racine du projet)
uvicorn webapp.backend.main:app --port 8000

# Terminal 2 : interface Vite
cd webapp/frontend && npm install && npm run dev
```

---

## Avancement
- [x] Étape 1 : socle (reproductibilité, journalisation JSONL, dépendances)
- [x] Étape 2 : couche données et splits sans chevauchement
- [x] Étape 3 : métriques (`chrF++`, bootstrap) et évaluation multi-domaines
- [x] Étape 4 : baseline Transformer de zéro
- [x] Étape 5 : adaptateur POS, étiqueteur CorBaMa et contrôles bruités / triviaux
- [x] Étape 6 : variantes grammaticales NLLB-200 (`interleaved`, `tags_input`, `multitask`)
- [x] Étape 7 : campagnes expérimentales (blocs appariés 1 et 5 époques, dose-réponse, 100 %)
- [x] Étape 8 : tableaux statistiques, figures et rédaction du mémoire (`memoire/`)
- [x] Étape 9 : démonstrateur web (`webapp/` : FastAPI + React)

## Auteur
Amadou H TRAORE
