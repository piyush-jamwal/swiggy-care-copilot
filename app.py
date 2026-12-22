"""Part F - FastAPI application for the Swiggy Care Copilot.

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
"""

import datetime as dt
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket
import pandas as pd

MODEL_VERSION = "v2"  # tuned XGBoost, see models/model_registry.md


@asynccontextmanager
async def lifespan(app):
    """Load the risk model, the encoder and the ticket classifier once at start-up."""
    load_model(MODEL_VERSION)
    classify_ticket("warm up")
    yield


app = FastAPI(title="Swiggy Care Copilot", lifespan=lifespan)
SESSIONS = {}  # session_id -> Memory, one per conversation


@app.middleware("http")
async def add_timing(request: Request, call_next):
    """Server-side time of every call, returned in the X-Process-Time-ms header."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = (
        f"{(time.perf_counter() - start) * 1000:.1f}"
    )
    return response


# ---------- request / response classes ----------
class Order(BaseModel):
    """One cleaned order: the columns of orders_clean.csv except refund_requested."""

    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: dt.date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: int = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=18, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: int = Field(gt=0)
    is_high_value_order: bool


class RiskResponse(BaseModel):
    order_id: str
    risk_probability: float
    threshold: float
    is_risky: bool
    model_version: str


class Ticket(BaseModel):
    text: str = Field(min_length=1, max_length=2000, pattern=r"\S")  # not blank


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    message: str = Field(max_length=2000)  # empty -> the agent refuses politely
    session_id: str = Field(min_length=1, max_length=64)


class AskResponse(BaseModel):
    session_id: str
    answer: str
    trace: list
    tools_called: list[str]


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk", response_model=RiskResponse)
def predict_risk(order: Order):
    """Refund-risk probability for one order (real-time mode)."""
    order_dict = order.model_dump()  # pydantic object -> plain dict
    probability = predict_one(order_dict, version=MODEL_VERSION)
    return {
        "order_id": order.order_id,
        "risk_probability": probability,
        "threshold": RISK_THRESHOLD,
        "is_risky": probability
        >= RISK_THRESHOLD,  # True when probability is at or above the threshold
        "model_version": MODEL_VERSION,
    }


@app.post("/triage", response_model=TriageResponse)
def triage(ticket: Ticket):
    """Ticket text -> category and confidence (Part C classifier)."""
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Run the care agent; the session's Memory is kept between calls."""
    memory = SESSIONS.setdefault(req.session_id, Memory())
    out = run_agent(req.message, memory)
    return {
        "session_id": req.session_id,
        "answer": out["answer"],
        "trace": out["trace"],
        "tools_called": out["tools_called"],
    }
