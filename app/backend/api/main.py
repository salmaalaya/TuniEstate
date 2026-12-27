"""
TuniEstate — FastAPI backend.

Serves the web frontend and the market-intelligence API:
  GET  /api/status       readiness + available governorates / cities
  GET  /api/metrics      price-model evaluation metrics (R², RMSE, sample size)
  GET  /api/dataset      training sample composition (sources, top cities)
  POST /api/train        SARIMA forecast for one governorate
  GET  /api/analysis     last SARIMA result
  GET  /api/map-data     price + YoY growth per governorate (choropleth)
  POST /api/train-ml     (re)train the Random Forest price model
  POST /api/estimate     price estimate with confidence interval
  POST /api/recommend    best zones for a budget and priorities
  GET  /api/search       search listings by city / price range
  POST /api/chat         market assistant (OpenAI if a key is set, rule-based otherwise)
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import price_estimator, recommender, sarima_engine  # noqa: E402

try:  # optional: load a local .env file
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
except ImportError:
    pass

log = logging.getLogger("tuniestate")
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]

# ── Global state ─────────────────────────────────────────────────────────────
_state = {"sarima_ready": False, "ml_ready": False, "ml_training": False, "ml_error": None}
_sarima_last_results: dict | None = None


def _train_ml() -> None:
    if _state["ml_training"]:
        return
    _state["ml_training"] = True
    try:
        price_estimator.load_and_train()
        _state["ml_ready"], _state["ml_error"] = True, None
        log.info("Price model ready")
    except Exception as e:  # keep the API up even if the dataset is missing
        _state["ml_error"] = str(e)
        log.warning("Price model unavailable: %s", e)
    finally:
        _state["ml_training"] = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        sarima_engine.load_data()
        _state["sarima_ready"] = True
        log.info("SARIMA data loaded")
    except Exception as e:
        log.warning("SARIMA data unavailable: %s", e)
    # Train the price model in the background so the server starts immediately.
    threading.Thread(target=_train_ml, daemon=True).start()
    yield


app = FastAPI(
    title="TuniEstate API",
    description="AI-powered real estate intelligence for the Tunisian market",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


# ── Schemas ──────────────────────────────────────────────────────────────────
class TrainRequest(BaseModel):
    gouvernorat: str = "Tunis"
    variable: str = "PRIX_M2_MEDIAN"
    p: int = 1
    d: int = 1
    q: int = 1
    P: int = 1
    D: int = 1
    Q: int = 0
    horizon: int = 6


class EstimateRequest(BaseModel):
    city: str
    surface: float
    bedrooms: float = 2
    bathrooms: float = 1
    budget: float = 0
    etage: float = 2
    equipment_score: float = 5


class RecommendRequest(BaseModel):
    budget: float
    ville: str = "Tunis"
    type_bien: str = "appartement"
    priorities: list[str] = []


class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = None


def _require_ml() -> None:
    if not _state["ml_ready"]:
        detail = "Price model is still training, retry in a few seconds."
        if _state["ml_error"]:
            detail = f"Price model unavailable: {_state['ml_error']}"
        raise HTTPException(503, detail)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


@app.get("/dashboard")
def dashboard():
    return RedirectResponse(url="/dashboard.html")


@app.get("/api/status")
def status():
    return {
        "sarima_ready": _state["sarima_ready"],
        "ml_ready": _state["ml_ready"],
        "ml_training": _state["ml_training"],
        "gouvernorats": sarima_engine.get_gouvernorats() if _state["sarima_ready"] else [],
        "cities": price_estimator.get_cities() if _state["ml_ready"] else [],
        "ml_metrics": price_estimator.get_metrics() if _state["ml_ready"] else {},
        "chat_mode": "openai" if OPENAI_API_KEY else "demo",
    }


@app.get("/api/metrics")
def metrics():
    _require_ml()
    return price_estimator.get_metrics()


@app.get("/api/dataset")
def dataset():
    """Composition of the price model's training sample (sources, top cities)."""
    _require_ml()
    return price_estimator.get_dataset_summary()


@app.post("/api/train")
def train_sarima(req: TrainRequest):
    """Fit SARIMA on one governorate and forecast `horizon` quarters ahead."""
    global _sarima_last_results
    if not _state["sarima_ready"]:
        raise HTTPException(503, "SARIMA data not loaded")
    try:
        results = sarima_engine.fit_and_forecast(
            gouvernorat=req.gouvernorat,
            variable=req.variable,
            order=(req.p, req.d, req.q),
            seasonal_order=(req.P, req.D, req.Q, 4),
            horizon=req.horizon,
        )
    except Exception as e:
        raise HTTPException(400, f"SARIMA error: {e}")
    _sarima_last_results = results
    return {"success": True, "data": results}


@app.get("/api/analysis")
def get_analysis():
    if _sarima_last_results is None:
        raise HTTPException(404, "No analysis yet. Call POST /api/train first.")
    return {"data": _sarima_last_results}


@app.get("/api/map-data")
def map_data():
    if not _state["sarima_ready"]:
        raise HTTPException(503, "SARIMA data not loaded")
    return {"data": sarima_engine.get_all_gouvernorats_summary()}


@app.post("/api/train-ml")
def train_ml():
    if _state["ml_ready"]:
        return {"message": "Model already trained", "metrics": price_estimator.get_metrics()}
    threading.Thread(target=_train_ml, daemon=True).start()
    return {"message": "Training started in the background"}


@app.post("/api/estimate")
def estimate_price(req: EstimateRequest):
    _require_ml()
    try:
        result = price_estimator.estimate(
            city=req.city, surface=req.surface, bedrooms=req.bedrooms,
            bathrooms=req.bathrooms, budget=req.budget, etage=req.etage,
            equipment_score=req.equipment_score,
        )
    except Exception as e:
        raise HTTPException(400, f"Estimation error: {e}")
    return {"success": True, "estimation": result,
            "distribution": price_estimator.get_city_distribution(req.city)}


@app.post("/api/recommend")
def recommend_zones(req: RecommendRequest):
    gov = None
    if _state["sarima_ready"]:
        try:
            gov = next((g for g in sarima_engine.get_all_gouvernorats_summary()
                        if g["gouvernorat"] == req.ville), None)
        except Exception:
            gov = None
    return recommender.recommend(req.budget, req.ville, req.type_bien, req.priorities, gov)


@app.get("/api/search")
def search(q: str = "", city: str = "", min_price: float = 0, max_price: float = 1e12, limit: int = 20):
    _require_ml()
    results = price_estimator.search_properties(q, city, min_price, max_price, min(limit, 100))
    return {"results": results, "total": len(results)}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not OPENAI_API_KEY:
        return {"response": _demo_chat_response(req.message), "mode": "demo"}

    context = ""
    if req.context:
        if s := req.context.get("sarima"):
            context += (f"\nDernière analyse SARIMA : {s.get('gouvernorat')} — prix actuel "
                        f"{s.get('derniere_valeur')} TND/m², prévision à +{s.get('horizon', 6)} trimestres "
                        f"{s.get('prevision_finale')} TND/m² ({s.get('hausse_pct')} %).")
        if e := req.context.get("estimation"):
            context += f"\nDernière estimation : {e.get('predicted')} TND à {e.get('city')}."

    system_prompt = (
        "Tu es un expert du marché immobilier tunisien. Réponds de façon concise, factuelle et "
        "pratique, dans la langue de l'utilisateur (français, arabe, anglais ou darija). "
        "Ne cite que le droit tunisien ; si tu n'es pas sûr d'une règle, dis-le."
        + (f"\nContexte : {context}" if context else "")
    )
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                json={"model": OPENAI_MODEL, "max_tokens": 400, "temperature": 0.4,
                      "messages": [{"role": "system", "content": system_prompt},
                                   {"role": "user", "content": req.message}]},
            )
            resp.raise_for_status()
        return {"response": resp.json()["choices"][0]["message"]["content"], "mode": "openai"}
    except Exception:
        return {"response": _demo_chat_response(req.message), "mode": "demo"}


def _demo_chat_response(message: str) -> str:
    msg = message.lower()
    if any(w in msg for w in ["acheter", "investir", "bon moment"]):
        return ("📊 Les zones côtières (Nabeul, Sousse, Monastir) montrent la croissance la plus soutenue. "
                "Grand Tunis reste le marché le plus liquide. Consultez l'onglet Opportunités pour un "
                "classement selon votre budget.")
    if any(w in msg for w in ["prix", "coût", "cher"]):
        return ("💰 Les prix médians vont d'environ 400 TND/m² dans l'intérieur du pays à plus de "
                "4 000 TND/m² dans les quartiers premium de Tunis (La Marsa, Carthage). "
                "La page Carte détaille chaque gouvernorat.")
    if any(w in msg for w in ["sarima", "prévision", "forecast", "tendance"]):
        return ("📈 Le modèle SARIMA capte une saisonnalité trimestrielle. Lancez une prévision dans "
                "l'onglet Tendances pour obtenir l'intervalle de confiance à 95 % de votre gouvernorat.")
    return ("🏠 Je suis l'assistant TuniEstate. Posez-moi des questions sur les prix par gouvernorat, "
            "les tendances ou l'investissement. (Mode démo : définissez OPENAI_API_KEY pour l'IA complète.)")


# Frontend last, so /api/* routes take precedence.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
