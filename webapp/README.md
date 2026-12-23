# webapp

Démonstrateur web de traduction français → bambara et de présentation des résultats du mémoire (thème beige, interface responsive).

## Architecture
| Élément | Rôle |
|---|---|
| `backend/main.py` | Serveur FastAPI exposant `/api/info`, `/api/translate` et les figures statiques `/figures/`. Charge NLLB-200 600M réduit via `keep_ids.json` et les poids `results/nllb/weights/nllb_fr2bam_none_f1.0_s0.pt` grâce à `src/models/nllb.py`. |
| `backend/requirements.txt` | Dépendances du serveur FastAPI (`fastapi`, `uvicorn`). |
| `frontend/` | Application React + Vite (`src/App.jsx`, `src/main.jsx`, `src/index.css`, `vite.config.js` avec proxy `/api` et `/figures` vers `:8000`). |
| `verifier_modele.py` | Script utilitaire de vérification de cohérence des poids chargés (prévu initialement pour l'ancien `app.py`). |

## Lancement en local
Depuis la racine du projet :
```bash
uvicorn webapp.backend.main:app --port 8000
```
Dans un second terminal :
```bash
cd webapp/frontend
npm install
npm run dev
```
L'interface est ensuite accessible sur `http://localhost:5173`.
