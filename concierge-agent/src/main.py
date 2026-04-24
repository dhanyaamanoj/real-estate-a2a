"""
Concierge (Orchestrator) Agent
──────────────────────────────
• Discovers agents via Agent Cards
• Routes user requests using LangGraph StateGraph
• Retrieves context from Marketing Agent (RAG)
• Synthesizes final response via LLM
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "../../.env"))

import json
import uuid
import asyncio
from typing import TypedDict, List, Optional, Dict, Any
from fastapi import FastAPI
import uvicorn

import httpx
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from shared.models.schemas import A2ARequest, A2AResponse, AgentCard
from shared.utils.helpers import get_logger, call_agent, fetch_agent_card, JsonStore

# ── Checkpointing ─────────────────────────────
# MemorySaver keeps state in memory (swap with SqliteSaver for disk persistence)
_checkpointer = MemorySaver()
_workflow_log = JsonStore("data/workflow_checkpoints.json")

logger = get_logger("concierge-agent")

# ── Remote Agent URLs ─────────────────────────
AGENT_REGISTRY = {
    "customer-onboarding-agent": os.getenv("CUSTOMER_AGENT_URL", "http://localhost:8001"),
    "deal-onboarding-agent":     os.getenv("DEAL_AGENT_URL",     "http://localhost:8002"),
    "marketing-intelligence-agent": os.getenv("MARKETING_AGENT_URL", "http://localhost:8003"),
}

CONCIERGE_ID = "concierge-agent"

# ── LLM Setup (Groq) ────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

def llm_synthesize(prompt: str) -> str:
    """Use Groq llama-3.1-8b-instant to synthesize a response; falls back to a template."""
    if GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "You are a helpful real estate concierge AI. Be concise and professional."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=600,
                temperature=0.5,
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.warning(f"Groq error: {e}")

    # ── Template fallback (no API key needed) ──
    return f"[Concierge Summary]\n{prompt[:800]}"


# ─────────────────────────────────────────────
# LangGraph State
# ─────────────────────────────────────────────

class OrchestratorState(TypedDict):
    user_request: str
    intent: str                     # "onboard_customer" | "onboard_property" | "query"
    payload: Dict[str, Any]
    agent_cards: Dict[str, Any]
    agent_response: Dict[str, Any]
    rag_context: List[str]
    final_response: str
    error: Optional[str]


# ─────────────────────────────────────────────
# Graph Nodes
# ─────────────────────────────────────────────

async def discover_agents(state: OrchestratorState) -> OrchestratorState:
    """Node 1: Fetch Agent Cards from all registered agents."""
    cards = {}
    for agent_id, url in AGENT_REGISTRY.items():
        try:
            card = await fetch_agent_card(url)
            cards[agent_id] = card
            logger.info(f"Discovered agent: {agent_id}")
        except Exception as e:
            logger.warning(f"Could not reach {agent_id} at {url}: {e}")
    state["agent_cards"] = cards
    return state


async def classify_intent(state: OrchestratorState) -> OrchestratorState:
    """Node 2: Determine which agent should handle the request."""
    request = state["user_request"].lower()

    if "onboard customer" in request or "register customer" in request or "new customer" in request:
        state["intent"] = "onboard_customer"
    elif "onboard property" in request or "list property" in request or "add property" in request:
        state["intent"] = "onboard_property"
    elif "query" in request or "search" in request or "find" in request or "insights" in request:
        state["intent"] = "query"
    else:
        state["intent"] = "query"

    logger.info(f"Intent classified as: {state['intent']}")
    return state


async def route_to_agent(state: OrchestratorState) -> OrchestratorState:
    """Node 3: Call the appropriate specialized agent."""
    intent = state["intent"]
    payload = state["payload"]

    try:
        if intent == "onboard_customer":
            url = AGENT_REGISTRY["customer-onboarding-agent"]
            resp = await call_agent(url, "onboard_customer", payload, CONCIERGE_ID)
            state["agent_response"] = resp

        elif intent == "onboard_property":
            url = AGENT_REGISTRY["deal-onboarding-agent"]
            resp = await call_agent(url, "onboard_property", payload, CONCIERGE_ID)
            state["agent_response"] = resp

        elif intent == "query":
            query = payload.get("query", state["user_request"])
            url = AGENT_REGISTRY["marketing-intelligence-agent"]
            resp = await call_agent(url, "query_insights", {"query": query, "top_k": 3}, CONCIERGE_ID)
            state["agent_response"] = resp

    except Exception as e:
        logger.error(f"Agent call failed: {e}")
        state["error"] = str(e)
        state["agent_response"] = {}

    return state


async def retrieve_rag_context(state: OrchestratorState) -> OrchestratorState:
    """Node 4: Pull supplementary RAG context from the Marketing Agent."""
    if state.get("error"):
        state["rag_context"] = []
        return state

    if state["intent"] == "query":
        # Already fetched in route_to_agent
        chunks = state["agent_response"].get("result", {}).get("chunks", [])
        state["rag_context"] = chunks
        return state

    # For onboarding intents, also fetch related market context
    try:
        query = f"{state['payload'].get('city', '')} real estate market insights"
        url = AGENT_REGISTRY["marketing-intelligence-agent"]
        resp = await call_agent(url, "query_insights", {"query": query, "top_k": 2}, CONCIERGE_ID)
        state["rag_context"] = resp.get("result", {}).get("chunks", [])
    except Exception:
        state["rag_context"] = []

    return state


async def synthesize_response(state: OrchestratorState) -> OrchestratorState:
    """Node 5: Generate the final user-facing response via LLM."""
    if state.get("error"):
        state["final_response"] = f"I encountered an error: {state['error']}"
        return state

    agent_result = state["agent_response"].get("result", {})
    rag_chunks = state.get("rag_context", [])

    context_block = "\n".join(rag_chunks) if rag_chunks else "No additional context available."

    prompt = f"""
User Request: {state['user_request']}

Agent Action Taken: {state['intent']}
Agent Result: {json.dumps(agent_result, indent=2)}

Relevant Market Context (RAG):
{context_block}

Please synthesize a clear, professional, and helpful response for the user based on the above.
"""
    state["final_response"] = llm_synthesize(prompt)
    return state


# ─────────────────────────────────────────────
# Build LangGraph
# ─────────────────────────────────────────────

def build_graph():
    graph = StateGraph(OrchestratorState)

    graph.add_node("discover_agents",    discover_agents)
    graph.add_node("classify_intent",    classify_intent)
    graph.add_node("route_to_agent",     route_to_agent)
    graph.add_node("retrieve_rag",       retrieve_rag_context)
    graph.add_node("synthesize_response",synthesize_response)

    graph.set_entry_point("discover_agents")
    graph.add_edge("discover_agents",    "classify_intent")
    graph.add_edge("classify_intent",    "route_to_agent")
    graph.add_edge("route_to_agent",     "retrieve_rag")
    graph.add_edge("retrieve_rag",       "synthesize_response")
    graph.add_edge("synthesize_response", END)

    return graph.compile(checkpointer=_checkpointer)


_compiled_graph = build_graph()


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────

AGENT_CARD = AgentCard(
    agent_id=CONCIERGE_ID,
    name="Concierge (Orchestrator) Agent",
    description="Routes user requests to specialized agents, retrieves RAG context, and synthesizes responses.",
    base_url="http://localhost:8000",
    tags=["orchestrator", "concierge", "routing"],
    capabilities=[],
)

app = FastAPI(title="Concierge Agent", version="1.0.0")


@app.on_event("startup")
async def startup_check():
    """Check all agents are reachable on startup."""
    logger.info("Starting up — checking agent connectivity...")
    async with httpx.AsyncClient(timeout=5.0) as client:
        for agent_id, url in AGENT_REGISTRY.items():
            try:
                r = await client.get(f"{url}/health")
                logger.info(f"  ✓ {agent_id} is UP at {url}")
            except Exception:
                logger.warning(f"  ✗ {agent_id} is UNREACHABLE at {url} — start it before sending requests")


@app.get("/.well-known/agent-card")
async def agent_card():
    return AGENT_CARD.dict()


@app.post("/chat")
async def chat(body: dict):
    """
    Main entry point for user requests.
    Body: { "message": "...", "payload": {...}, "thread_id": "optional" }
    """
    user_message = body.get("message", "")
    payload      = body.get("payload", {})
    thread_id    = body.get("thread_id", str(uuid.uuid4()))  # each session gets a thread
    logger.info(f"[thread:{thread_id}] User request: {user_message}")

    initial_state: OrchestratorState = {
        "user_request": user_message,
        "intent": "",
        "payload": payload,
        "agent_cards": {},
        "agent_response": {},
        "rag_context": [],
        "final_response": "",
        "error": None,
    }

    # ── LangGraph checkpointing config ──
    config = {"configurable": {"thread_id": thread_id}}
    final_state = await _compiled_graph.ainvoke(initial_state, config=config)

    # ── Log checkpoint to disk ──
    _workflow_log.set(thread_id, {
        "thread_id": thread_id,
        "intent": final_state["intent"],
        "user_request": user_message,
        "agents_used": list(final_state["agent_cards"].keys()),
        "status": "error" if final_state.get("error") else "success",
    })

    return {
        "response":          final_state["final_response"],
        "intent":            final_state["intent"],
        "agent_result":      final_state["agent_response"].get("result", {}),
        "rag_context":       final_state["rag_context"],
        "agents_discovered": list(final_state["agent_cards"].keys()),
        "thread_id":         thread_id,
    }


@app.post("/a2a/tasks/send")
async def handle_a2a(request: A2ARequest):
    """A2A-compatible endpoint so Concierge can also act as a server."""
    result = await chat({"message": request.payload.get("message", ""), "payload": request.payload})
    return A2AResponse(
        request_id=request.request_id,
        responder_agent_id=CONCIERGE_ID,
        status="success",
        result=result,
    ).dict()


@app.get("/agents")
async def list_agents():
    """Return discovered agent cards."""
    cards = {}
    for agent_id, url in AGENT_REGISTRY.items():
        try:
            card = await fetch_agent_card(url)
            cards[agent_id] = card
        except Exception as e:
            cards[agent_id] = {"error": str(e)}
    return cards


@app.get("/checkpoints")
async def get_checkpoints():
    """Return workflow checkpoint history — shows all past requests and their outcomes."""
    return _workflow_log.get_all()


@app.get("/health")
async def health():
    return {"status": "ok", "agent": CONCIERGE_ID}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)