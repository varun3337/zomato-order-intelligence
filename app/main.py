"""Serve the fitted checkout pipelines and the same assistant as Part D."""
from contextlib import asynccontextmanager
from datetime import datetime
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.support import Assistant, CONFIG, REFUSAL, load_assistant
from mlops.monitoring import ASK, CANCEL, ENDPOINTS, ETA, Monitor
from src.features import ORDER_INPUTS
from src.serving import digest, load_release


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def local_time(cls, value):
        if value.tzinfo is not None:
            raise ValueError("Use local time as in the training file")
        return value


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)


assert set(Order.model_fields) == set(ORDER_INPUTS)
support_lock = Lock()


@asynccontextmanager
async def lifespan(api):
    state = api.state
    state.models, state.info = load_release()
    state.monitor = Monitor()
    state.versions = {ETA: state.info["eta"]["version"], CANCEL: state.info["cancel"]["version"],
                      ASK: digest(CONFIG)[:12]}
    # An image built without the local store must refuse unsupported questions.
    state.assistant = None
    if Path("chroma_store/chroma.sqlite3").exists():
        state.assistant = load_assistant()
        if os.getenv("ZOMATO_LLM_STUB") == "1":
            # Override only generation and the semantic guard. Keep the measured retrieval fit.
            state.assistant = Assistant(state.assistant.index, {**state.assistant.config, "llm": "stub"})
            state.versions[ASK] += "-stub"
    yield


app = FastAPI(title="Order intelligence", lifespan=lifespan)


@app.middleware("http")
async def measure(request: Request, call_next):
    path = request.url.path
    if path not in ENDPOINTS or request.method != "POST":
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Never inspect the body, query, headers or generated text for logging.
        prediction, confidence = getattr(request.state, "result", (None, None))
        app.state.monitor.record(path, app.state.versions[path], prediction, confidence,
                                 (perf_counter() - start) * 1000, status)


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato order intelligence service"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {key: app.state.info[key] for key in ("eta", "cancel")} | {
        "support": {"name": "policy assistant", "version": app.state.versions[ASK],
                    "inputs": ["question"],
                    "llm": app.state.assistant.config["llm"] if app.state.assistant else None,
                    "index_ready": app.state.assistant is not None}}


@app.post(ETA)
def predict_eta(order: Order, request: Request):
    row = pd.DataFrame([order.model_dump()])
    minutes = float(app.state.models["eta"].predict(row)[0])
    request.state.result = (minutes, app.state.info["eta_within_10"])
    return {"eta_minutes": minutes, "model_version": app.state.versions[ETA]}


@app.post(CANCEL)
def predict_risk(order: Order, request: Request):
    row = pd.DataFrame([order.model_dump()])
    p = float(app.state.models["cancel"].predict_proba(row)[0, 1])
    threshold = app.state.info["threshold"]
    flag = int(p >= threshold)
    request.state.result = (flag, p if flag else 1 - p)
    return {"cancel_probability": p, "flag": flag, "threshold": threshold,
            "model_version": app.state.versions[CANCEL]}


@app.post(ASK)
def ask(body: Question, request: Request):
    assistant = app.state.assistant
    if assistant is None:
        response = {"answer": REFUSAL, "sources": [], "refused": True,
                    "guardrails": {"action": "index unavailable", "threshold": "skipped"}}
    else:
        with support_lock:
            response = assistant.answer(body.question)
    score = response["guardrails"].get("top_similarity", 0.0)
    request.state.result = ("refused" if response["refused"] else "answered", float(score))
    return response
