"""Vérifie que les poids + la liste de jetons donnent les mêmes traductions que lors de l'évaluation.
Lancement (racine du projet) : python webapp/verifier_modele.py
Affiche seulement des pourcentages (rien n'est copié ailleurs)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from webapp.backend.app import load_model, LANG, translate_nllb, CFG

HYPS = ROOT / "results/nllb/hyps/nllb_fr2bam_none_f1.0_s0.jsonl"
N = 16
model, codec, n = load_model()
print(f"{n} tenseurs rechargés")
test = [json.loads(l) for l in open(ROOT / "data/splits/test_in.jsonl", encoding="utf-8")][:N]
if not HYPS.exists():
    print("fichier de traductions de référence absent :", HYPS); sys.exit(1)
ref = {r["id"]: r["hyp"] for l in open(HYPS, encoding="utf-8") for r in [json.loads(l)] if r["set"] == "test_in"}
src = [r["fr"] for r in test]
for nr in (0, 3):
    gen = {"no_repeat_ngram_size": nr} if nr else {}
    out = translate_nllb(model, codec, src, LANG["fr"], LANG["bam"], beam=CFG["eval"]["beam"],
                         max_len=CFG["training"]["max_len"], batch_size=16, gen=gen)
    same = sum(o.strip() == ref.get(r["id"], "").strip() for o, r in zip(out, test))
    print(f"no_repeat={nr} : {same}/{N} traductions identiques à l'évaluation d'origine")