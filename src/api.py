from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.schemas import Lead, ScoreResult
from src.database import init_db, get_latest_score
from src.service import (
    process_lead,
    initialize_classifier,
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    init_db()

    initialize_classifier()

    yield


app = FastAPI(
    title="Brevo Lead Scoring Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResult)
def score(lead: Lead):
    return process_lead(lead)


@app.get("/scores/{lead_id}")
def retrieve_score(lead_id: str):
    result = get_latest_score(lead_id)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Lead score not found",
        )

    return result
