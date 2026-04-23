"""
Deal (Property) Onboarding Agent — A2A Server
Collects, validates, and persists property data.
Automatically triggers the Marketing Intelligence Agent after successful onboarding.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

import asyncio
from fastapi import FastAPI, HTTPException
import uvicorn

from shared.models.schemas import (
    A2ARequest, A2AResponse, AgentCard, AgentCapability,
    PropertyData, PropertyRecord,
)
from shared.utils.helpers import get_logger, JsonStore, call_agent

logger = get_logger("deal-onboarding-agent")

# ── Config ────────────────────────────────────
MARKETING_AGENT_URL = os.getenv("MARKETING_AGENT_URL", "http://localhost:8003")

# ── Persistence ──────────────────────────────
store = JsonStore("data/properties.json")

# ── Agent Card ───────────────────────────────
AGENT_CARD = AgentCard(
    agent_id="deal-onboarding-agent",
    name="Deal Onboarding Agent",
    description="Validates and persists property listings. Triggers marketing analysis automatically.",
    base_url="http://localhost:8002",
    tags=["deal", "property", "onboarding"],
    capabilities=[
        AgentCapability(
            name="onboard_property",
            description="Register a new property listing and trigger downstream analysis.",
            input_schema=PropertyData.schema(),
            output_schema={"property_id": "string", "record": "object"},
        )
    ],
)

app = FastAPI(title="Deal Onboarding Agent", version="1.0.0")


@app.get("/.well-known/agent-card")
async def agent_card():
    return AGENT_CARD.dict()


@app.post("/a2a/tasks/send")
async def handle_task(request: A2ARequest):
    logger.info(f"[{request.request_id}] Received task '{request.task}' from '{request.sender_agent_id}'")

    if request.task != "onboard_property":
        return A2AResponse(
            request_id=request.request_id,
            responder_agent_id=AGENT_CARD.agent_id,
            status="error",
            error=f"Unknown task: {request.task}",
        ).dict()

    try:
        property_data = PropertyData(**request.payload)
    except Exception as e:
        logger.warning(f"[{request.request_id}] Validation failed: {e}")
        return A2AResponse(
            request_id=request.request_id,
            responder_agent_id=AGENT_CARD.agent_id,
            status="error",
            error=f"Validation error: {str(e)}",
        ).dict()

    record = PropertyRecord(**property_data.dict())
    store.set(record.property_id, record.dict())
    logger.info(f"[{request.request_id}] Property onboarded: {record.property_id}")

    # ── Trigger Marketing Intelligence Agent (async, non-blocking) ──
    asyncio.create_task(_trigger_marketing(record.property_id, record.dict(), request.request_id))

    return A2AResponse(
        request_id=request.request_id,
        responder_agent_id=AGENT_CARD.agent_id,
        status="success",
        result={
            "property_id": record.property_id,
            "record": record.dict(),
            "marketing_analysis": "triggered",
        },
    ).dict()


async def _trigger_marketing(property_id: str, property_dict: dict, parent_req_id: str):
    """Fire-and-forget: call the Marketing Agent after property onboarding."""
    try:
        logger.info(f"[{parent_req_id}] Triggering marketing analysis for {property_id}")
        result = await call_agent(
            base_url=MARKETING_AGENT_URL,
            task="analyze_property",
            payload={"property_id": property_id, "property": property_dict},
            sender_id=AGENT_CARD.agent_id,
        )
        logger.info(f"[{parent_req_id}] Marketing analysis triggered, status={result.get('status')}")
    except Exception as e:
        logger.error(f"[{parent_req_id}] Failed to trigger marketing agent: {e}")


@app.get("/properties/{property_id}")
async def get_property(property_id: str):
    record = store.get(property_id)
    if not record:
        raise HTTPException(status_code=404, detail="Property not found")
    return record


@app.get("/health")
async def health():
    return {"status": "ok", "agent": AGENT_CARD.agent_id}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)
