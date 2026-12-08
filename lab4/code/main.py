import pickle
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_PATH = "model/model.pkl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)

    app.state.model_loaded = True
    print("Model loaded successfully")

    yield

    app.state.model_loaded = False


app = FastAPI(
    title="Linear Regression API",
    description="ML model serving service",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    x: float = Field(
        description="Input feature",
        ge=-7.91,
        le=6.04,
    )


class PredictResponse(BaseModel):
    input: float
    prediction: float
    latency_ms: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": app.state.model_loaded,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    start_time = time.perf_counter()

    model = app.state.model

    prediction = model.predict(
        np.array([[request.x]])
    )[0]

    latency = (time.perf_counter() - start_time) * 1000

    return PredictResponse(
        input=request.x,
        prediction=float(prediction),
        latency_ms=round(latency, 4),
    )
