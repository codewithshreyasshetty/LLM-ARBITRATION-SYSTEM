"""FastAPI service: POST /v1/arbitrate, POST /v1/arbitrate/batch,
GET /v1/arbitrations/{id}, GET /v1/arbitrations, GET /v1/analytics."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.analytics import compute_analytics
from app.graph import run_arbitration
from app.models import ArbitrationRequest, BatchArbitrationRequest, Verdict
from app.storage import get_verdict, init_db, list_verdicts, save_verdict

app = FastAPI(
    title="LLM Output Arbitration System",
    description="Multi-agent pipeline that routes LLM outputs to competing critic "
    "models and synthesizes their critiques into a confidence-scored verdict.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.post("/v1/arbitrate", response_model=Verdict)
def arbitrate(req: ArbitrationRequest) -> Verdict:
    verdict = run_arbitration(req.output_text, req.original_prompt)
    save_verdict(verdict, req.output_text, req.original_prompt)
    return verdict


@app.post("/v1/arbitrate/batch", response_model=list[Verdict])
def arbitrate_batch(req: BatchArbitrationRequest) -> list[Verdict]:
    verdicts = []
    for item in req.items:
        v = run_arbitration(item.output_text, item.original_prompt)
        save_verdict(v, item.output_text, item.original_prompt)
        verdicts.append(v)
    return verdicts


@app.get("/v1/arbitrations/{arbitration_id}")
def get_arbitration(arbitration_id: str) -> dict:
    result = get_verdict(arbitration_id)
    if result is None:
        raise HTTPException(status_code=404, detail="arbitration not found")
    return result


@app.get("/v1/arbitrations")
def list_arbitrations(limit: int = 100) -> list[dict]:
    return list_verdicts(limit)


@app.get("/v1/analytics")
def analytics() -> dict:
    return compute_analytics()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
