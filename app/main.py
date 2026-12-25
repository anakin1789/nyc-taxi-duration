"""NYC taxi trip duration: web page and API.

Run from the project root:

    python -m uvicorn app.main:app

Then open http://127.0.0.1:8000 (API documentation: /docs).
"""
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .predictor import Predictor

STATIC = Path(__file__).parent / "static"
predictor = Predictor()
app = FastAPI(title="NYC Taxi Trip Duration", version="1.0")


class Trip(BaseModel):
    pickup_zone: int = Field(examples=[132], description="Taxi zone ID")
    dropoff_zone: int = Field(examples=[161], description="Taxi zone ID")
    pickup_time: datetime = Field(
        examples=["2026-09-15T08:30:00"], description="New York local time"
    )


class Arrival(BaseModel):
    pickup_zone: int = Field(examples=[161], description="Taxi zone ID")
    dropoff_zone: int = Field(examples=[132], description="Taxi zone ID")
    arrive_time: datetime = Field(
        examples=["2026-09-15T17:00:00"], description="New York local time"
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "model": predictor.meta["model"]}


@app.get("/api/info")
def info():
    """Zones, model description and final test scores."""
    return {
        "zones": [
            {"id": int(k), "name": v["name"], "borough": v["borough"]}
            for k, v in predictor.meta["zones"].items()
        ],
        "model": predictor.meta["model"],
        "test": predictor.meta["test"],
    }


@app.post("/api/predict")
def predict(trip: Trip):
    try:
        return predictor.predict(
            trip.pickup_zone, trip.dropoff_zone,
            trip.pickup_time.replace(tzinfo=None),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@app.post("/api/leave-by")
def leave_by(trip: Arrival):
    """When to leave to arrive on time in 9 out of 10 similar trips."""
    try:
        return predictor.leave_by(
            trip.pickup_zone, trip.dropoff_zone,
            trip.arrive_time.replace(tzinfo=None),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
