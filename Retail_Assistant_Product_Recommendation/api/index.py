"""
Intelligent Retail Decision Assistant - FastAPI backend (Vercel serverless entrypoint).

Routes
  GET  /                 -> single-page frontend (public/index.html)
  GET  /api/health       -> backend status (RAG backend in use, model loaded, boot time)
  POST /api/chat         -> {query, gemini_key?} -> grounded response + agentic trace + product cards
  POST /api/predict      -> interaction features -> conversion probability
  GET  /api/personas     -> RFM cluster summary + persona meta + scatter data
  GET  /api/catalog      -> filterable product catalog (category, max_price, q)
  GET  /api/dashboard    -> executive KPIs
  GET  /api/evaluation   -> evaluation matrix + classification report
  GET  /api/deck         -> downloads the capstone presentation (.pptx)

Run locally:  uvicorn api.index:app --reload --port 8000
"""
import os
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import service  # noqa: E402

app = FastAPI(
    title="Intelligent Retail Decision Assistant API",
    description="Grounded RAG product recommendation, policy QA, conversion prediction and RFM personas.",
    version="2.0.0",
)

INDEX_HTML = os.path.join(BASE_DIR, "public", "index.html")
DECK_PATH = os.path.join(BASE_DIR, "Retail_Assistant_Presentation.pptx")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    gemini_key: Optional[str] = None


class PredictRequest(BaseModel):
    age: int = 32
    days_since_last_purchase: int = 14
    avg_order_value: float = 3200
    total_orders: int = 6
    base_price: float = 2499
    discount_percent: float = 15
    avg_product_rating: float = 4.3
    stock_level: int = 24
    time_on_page: float = 180
    added_to_cart: int = 1
    wishlist_flag: int = 0
    gender: str = "Female"
    city_tier: str = "Tier 1"
    membership_level: str = "Silver"
    preferred_channel: str = "Mobile App"
    category: str = "Shoes"
    delivery_type: str = "Express"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    if os.path.exists(INDEX_HTML):
        return FileResponse(INDEX_HTML, media_type="text/html")
    return HTMLResponse("<h1>Intelligent Retail Decision Assistant API</h1><p>See <a href='/docs'>/docs</a>.</p>")


@app.get("/api/health")
def health():
    return service.health()


@app.post("/api/chat")
def chat(req: ChatRequest):
    return service.chat(req.query.strip(), gemini_key=req.gemini_key)


@app.post("/api/predict")
def predict(req: PredictRequest):
    try:
        return service.predict(req.model_dump())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/api/personas")
def personas():
    return service.personas()


@app.get("/api/catalog")
def catalog(category: Optional[str] = None, max_price: Optional[float] = None,
            q: Optional[str] = None, limit: int = Query(300, ge=1, le=1000)):
    return service.catalog(category=category, max_price=max_price, q=q, limit=limit)


@app.get("/api/dashboard")
def dashboard():
    return service.dashboard()


@app.get("/api/evaluation")
def evaluation():
    return service.evaluation()


@app.get("/api/deck", include_in_schema=False)
def deck():
    if not os.path.exists(DECK_PATH):
        return JSONResponse({"detail": "Presentation not available in this deployment."}, status_code=404)
    return FileResponse(DECK_PATH, filename="Retail_Assistant_Presentation.pptx",
                        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation")
