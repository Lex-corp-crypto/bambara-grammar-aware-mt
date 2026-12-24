from contextlib import asynccontextmanager
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.nllb import (
    LANG,
    NllbCodec,
    load_keep_ids,
    load_pretrained,
    load_trainable,
    translate_nllb,
    trim_vocab,
)

CFG = yaml.safe_load((ROOT_DIR / "configs" / "nllb.yaml").read_text(encoding="utf-8"))
CHECKPOINT_PATH = ROOT_DIR / "results" / "nllb" / "weights" / "nllb_fr2bam_none_f1.0_s0.pt"
KEEP_IDS_PATH = ROOT_DIR / CFG["keep_ids"]
FIGURES_DIR = (
    ROOT_DIR / "figures"
    if (ROOT_DIR / "figures").exists()
    else Path(__file__).resolve().parents[1] / "figures"
)

BASE_MODEL_NAME = CFG["model_name"]
SRC_LANG = LANG["fr"]
TGT_LANG = LANG["bam"]
LOCK = threading.Lock()
_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")

state: dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "codec": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "loaded": False,
    "error": None,
}


def load_nllb_checkpoint() -> None:
    """Charge NLLB-200 600M, réduit le vocabulaire via keep_ids et applique les poids ajustés."""
    for p in (CHECKPOINT_PATH, KEEP_IDS_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Fichier introuvable : {p}")

    device = state["device"]
    tokenizer, model = load_pretrained(BASE_MODEL_NAME)
    codec = NllbCodec(tokenizer, max_len=CFG["training"]["max_len"])
    keep_ids = load_keep_ids(KEEP_IDS_PATH, BASE_MODEL_NAME)
    codec.set_keep(keep_ids)
    trim_vocab(model, keep_ids)
    load_trainable(model, str(CHECKPOINT_PATH))

    model.to(device)
    model.eval()

    state["model"] = model
    state["tokenizer"] = tokenizer
    state["codec"] = codec
    state["loaded"] = True


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_nllb_checkpoint()
    except Exception as exc:
        state["error"] = str(exc)
        state["loaded"] = False
    yield
    state["model"] = None


app = FastAPI(
    title="Traduction Français → Bambara (NLLB-200)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)


class SentenceTranslation(BaseModel):
    source: str
    translation: str


class TranslateResponse(BaseModel):
    source: str
    translation: str
    latency_ms: int
    decoding: str
    sentences: list[SentenceTranslation] = []


@app.get("/api/info")
def get_info():
    return {
        "project": "Traduction français → bambara assistée par la grammaire",
        "direction": "fr → bam",
        "model": "NLLB-200 distillé 600M (baseline ajustée sur 100 % des données)",
        "checkpoint": CHECKPOINT_PATH.name,
        "device": state["device"],
        "model_loaded": state["loaded"],
        "model_error": state["error"],
        "decoding": {
            "num_beams": 4,
            "no_repeat_ngram_size": 3,
        },
        "license": "CC-BY-NC-4.0 (usage non commercial uniquement — NLLB-200)",
        "scores": [
            {
                "modele": "Transformer entraîné de zéro",
                "test_in": 8.86,
                "test_in_norm": 8.07,
                "test_ood": 7.36,
            },
            {
                "modele": "NLLB-200 600M (sans réglage fin)",
                "test_in": 22.43,
                "test_in_norm": 22.39,
                "test_ood": 30.42,
            },
            {
                "modele": "NLLB-200 600M ajusté (10 %, 5 époques, moy. 15 blocs)",
                "test_in": 24.15,
                "test_in_norm": 24.10,
                "test_ood": 30.57,
            },
            {
                "modele": "NLLB-200 600M ajusté (100 %, déployé)",
                "test_in": 26.33,
                "test_in_norm": 26.11,
                "test_ood": 31.65,
                "highlight": True,
            },
        ],
        "figures": [
            {
                "id": "fig1",
                "file": "/figures/fig1_foret.svg",
                "title": "Écart à la baseline, par variante (chrF++)",
                "caption": "Écart de chrF++ à la baseline avec 10 % des données, moyenne et intervalle de confiance à 95 %. Un petit gain apparaît pour les étiquettes expertes, à règles, bruitées et pour l'étiquette constante ; il n'apparaît ni pour les étiquettes aléatoires ni pour les étiquettes arbitraires (hachage).",
            },
            {
                "id": "fig2",
                "file": "/figures/fig2_duree.svg",
                "title": "Coût du format selon la durée d'entraînement",
                "caption": "Insérer des étiquettes dans le texte coûte environ un point à une époque d'entraînement ; ce coût disparaît à cinq époques.",
            },
            {
                "id": "fig3",
                "file": "/figures/fig3_dose_reponse.svg",
                "title": "Gain selon la qualité des étiquettes",
                "caption": "Le gain ne croît pas avec l'accord des étiquettes avec la référence experte : pas de relation dose-réponse.",
            },
        ],
    }


@app.post("/api/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    if not state["loaded"]:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non chargé : {state['error'] or 'erreur inconnue'}",
        )

    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Le texte à traduire est vide.")

    sents = [s.strip() for s in _SPLIT.split(text) if s and s.strip()][:20]

    t0 = time.perf_counter()
    with LOCK:
        out = translate_nllb(
            state["model"],
            state["codec"],
            sents,
            SRC_LANG,
            TGT_LANG,
            beam=CFG["eval"]["beam"],
            max_len=CFG["training"]["max_len"],
            batch_size=8,
            gen={"no_repeat_ngram_size": CFG["eval"]["no_repeat_ngram_size"]},
        )

    translation = " ".join(out)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return TranslateResponse(
        source=text,
        translation=translation,
        latency_ms=latency_ms,
        decoding="beam=4, no_repeat_ngram=3",
        sentences=[
            SentenceTranslation(source=s, translation=t) for s, t in zip(sents, out)
        ],
    )
