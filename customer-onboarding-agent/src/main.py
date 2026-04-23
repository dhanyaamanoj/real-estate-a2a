"""
Customer Onboarding Agent — A2A Server
Collects, validates, and persists customer data. Exposes an Agent Card.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from shared.models.schemas import (
    A2ARequest, A2AResponse, AgentCard, AgentCapability,
    CustomerData, CustomerRecord,
)
from shared.utils.helpers import get_logger, JsonStore

logger = get_logger("customer-onboarding-agent")

# ── Persistence ──────────────────────────────
store = JsonStore("data/customers.json")

# ── Agent Card ───────────────────────────────
AGENT_CARD = AgentCard(
    agent_id="customer-onboarding-agent",
    name="Customer Onboarding Agent",
    description="Validates and persists customer profiles. Returns a unique Customer ID.",
    base_url="http://localhost:8001",
    tags=["customer", "onboarding", "validation"],
    capabilities=[
        AgentCapability(
            name="onboard_customer",
            description="Register a new customer with budget, location and property preferences.",
            input_schema=CustomerData.schema(),
            output_schema={"customer_id": "string", "record": "object"},
        )
    ],
)

# ── FastAPI App ───────────────────────────────
app = FastAPI(title="Customer Onboarding Agent", version="1.0.0")


@app.get("/.well-known/agent-card")
async def agent_card():
    """A2A discovery endpoint."""
    return AGENT_CARD.dict()


@app.post("/a2a/tasks/send")
async def handle_task(request: A2ARequest):
    logger.info(f"[{request.request_id}] Received task '{request.task}' from '{request.sender_agent_id}'")

    if request.task != "onboard_customer":
        return A2AResponse(
            request_id=request.request_id,
            responder_agent_id=AGENT_CARD.agent_id,
            status="error",
            error=f"Unknown task: {request.task}",
        ).dict()

    try:
        # Validate input
        customer_data = CustomerData(**request.payload)
    except Exception as e:
        logger.warning(f"[{request.request_id}] Validation failed: {e}")
        return A2AResponse(
            request_id=request.request_id,
            responder_agent_id=AGENT_CARD.agent_id,
            status="error",
            error=f"Validation error: {str(e)}",
        ).dict()

    # Create persistent record
    record = CustomerRecord(**customer_data.dict())
    store.set(record.customer_id, record.dict())
    logger.info(f"[{request.request_id}] Customer onboarded: {record.customer_id}")

    return A2AResponse(
        request_id=request.request_id,
        responder_agent_id=AGENT_CARD.agent_id,
        status="success",
        result={
            "customer_id": record.customer_id,
            "record": record.dict(),
        },
    ).dict()


@app.get("/customers/{customer_id}")
async def get_customer(customer_id: str):
    record = store.get(customer_id)
    if not record:
        raise HTTPException(status_code=404, detail="Customer not found")
    return record


@app.get("/health")
async def health():
    return {"status": "ok", "agent": AGENT_CARD.agent_id}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
