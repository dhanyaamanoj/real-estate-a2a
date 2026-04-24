"""
Marketing Intelligence Agent — A2A Server
Generates market insights for properties and stores them in ChromaDB (RAG pipeline).
Prevents duplicate analysis via a processed-IDs store.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

import json
from fastapi import FastAPI
import uvicorn
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "../../.env"))

from shared.models.schemas import (
    A2ARequest, A2AResponse, AgentCard, AgentCapability,
    MarketInsight,
)
from shared.utils.helpers import get_logger, JsonStore

logger = get_logger("marketing-intelligence-agent")

# ── Vector DB (ChromaDB) ──────────────────────
try:
    import chromadb
    from chromadb.utils import embedding_functions
    _chroma_client = chromadb.PersistentClient(path="data/chroma_db")
    _embed_fn = embedding_functions.DefaultEmbeddingFunction()  # uses sentence-transformers
    _collection = _chroma_client.get_or_create_collection(
        name="property_insights",
        embedding_function=_embed_fn,
    )
    VECTOR_STORE_AVAILABLE = True
    logger.info("ChromaDB initialized ✓")
except Exception as e:
    logger.warning(f"ChromaDB unavailable ({e}); falling back to JSON store for insights.")
    VECTOR_STORE_AVAILABLE = False

# ── Fallback: JSON-based vector store ─────────
_json_insights = JsonStore("data/insights.json")
_processed_ids = JsonStore("data/processed.json")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

def generate_insights(property_dict: dict) -> MarketInsight:
    prop_id = property_dict.get("property_id", "UNKNOWN")

    if GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            prompt = f"""
You are a real estate market intelligence analyst. Analyze this property and respond ONLY in JSON with keys:
trends, risk_signals, opportunity_indicators, price_analysis, neighborhood_score (0-10 float), investment_rating (A/B/C/D)

Property:
{json.dumps(property_dict, indent=2)}
"""
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            return MarketInsight(property_id=prop_id, **data)
        except Exception as e:
            logger.warning(f"Groq call failed: {e}. Using mock insights.")

    # fallback mock (unchanged)
    price = property_dict.get("price", 0)
    area = property_dict.get("area_sqft", 1)
    price_per_sqft = price / area if area else 0
    city = property_dict.get("city", "Unknown")

    return MarketInsight(
        property_id=prop_id,
        trends=f"{city} real estate shows moderate YoY growth of 6-8%.",
        risk_signals="Low vacancy rate. Minor infrastructure risk nearby.",
        opportunity_indicators=f"Price per sqft ₹{price_per_sqft:,.0f} is competitive.",
        price_analysis="Fair market value" if 3000 < price_per_sqft < 8000 else
                       ("Underpriced" if price_per_sqft <= 3000 else "Above market rate"),
        neighborhood_score=round(min(9.0, max(4.0, 7.0 + len(property_dict.get("amenities", [])) * 0.2)), 1),
        investment_rating="A" if price_per_sqft < 5000 else "B" if price_per_sqft < 8000 else "C",
    )


def store_in_vector_db(insight: MarketInsight, property_dict: dict):
    """Chunk the insight and store in ChromaDB (or JSON fallback)."""
    chunks = [
        f"Property {insight.property_id} - Market Trends: {insight.trends}",
        f"Property {insight.property_id} - Risks: {insight.risk_signals}",
        f"Property {insight.property_id} - Opportunities: {insight.opportunity_indicators}",
        f"Property {insight.property_id} - Price: {insight.price_analysis}",
        f"Property {insight.property_id} - Rating: {insight.investment_rating}, "
        f"Neighborhood Score: {insight.neighborhood_score}",
        f"Property Location: {property_dict.get('city')}, {property_dict.get('state')} | "
        f"Type: {property_dict.get('property_type')} | "
        f"Price: ₹{property_dict.get('price', 0):,} | "
        f"Area: {property_dict.get('area_sqft')} sqft",
    ]

    if VECTOR_STORE_AVAILABLE:
        ids = [f"{insight.property_id}_chunk_{i}" for i in range(len(chunks))]
        _collection.upsert(documents=chunks, ids=ids)
        logger.info(f"Stored {len(chunks)} chunks in ChromaDB for {insight.property_id}")
    else:
        _json_insights.set(insight.property_id, {
            "insight": insight.dict(),
            "chunks": chunks,
            "property": property_dict,
        })
        logger.info(f"Stored insight in JSON store for {insight.property_id}")


def query_vector_db(query: str, top_k: int = 3) -> list:
    """Retrieve relevant insight chunks for a query."""
    if VECTOR_STORE_AVAILABLE:
        results = _collection.query(query_texts=[query], n_results=top_k)
        return results["documents"][0] if results["documents"] else []
    else:
        # Naive keyword match over JSON store
        all_insights = _json_insights.values()
        matches = []
        query_lower = query.lower()
        for record in all_insights:
            for chunk in record.get("chunks", []):
                if any(word in chunk.lower() for word in query_lower.split()):
                    matches.append(chunk)
        return matches[:top_k]


# ── Agent Card ────────────────────────────────
AGENT_CARD = AgentCard(
    agent_id="marketing-intelligence-agent",
    name="Marketing Intelligence Agent",
    description="Generates AI-powered market insights for properties and stores them in a RAG vector database.",
    base_url="http://localhost:8003",
    tags=["marketing", "intelligence", "rag", "insights"],
    capabilities=[
        AgentCapability(
            name="analyze_property",
            description="Generate and store market insights for a property.",
        ),
        AgentCapability(
            name="query_insights",
            description="Retrieve relevant market insights using semantic search.",
        ),
    ],
)

app = FastAPI(title="Marketing Intelligence Agent", version="1.0.0")


@app.get("/.well-known/agent-card")
async def agent_card():
    return AGENT_CARD.dict()


@app.post("/a2a/tasks/send")
async def handle_task(request: A2ARequest):
    logger.info(f"[{request.request_id}] Task '{request.task}' from '{request.sender_agent_id}'")

    if request.task == "analyze_property":
        prop_id = request.payload.get("property_id")
        property_dict = request.payload.get("property", {})

        if not prop_id:
            return A2AResponse(
                request_id=request.request_id,
                responder_agent_id=AGENT_CARD.agent_id,
                status="error",
                error="property_id is required",
            ).dict()

        # Prevent duplicate processing
        if _processed_ids.exists(prop_id):
            logger.info(f"[{request.request_id}] Skipping duplicate analysis for {prop_id}")
            return A2AResponse(
                request_id=request.request_id,
                responder_agent_id=AGENT_CARD.agent_id,
                status="success",
                result={"message": f"Already analyzed: {prop_id}", "skipped": True},
            ).dict()

        insight = generate_insights(property_dict)
        store_in_vector_db(insight, property_dict)
        _processed_ids.set(prop_id, {"processed_at": insight.generated_at})
        logger.info(f"[{request.request_id}] Analysis complete for {prop_id}")

        return A2AResponse(
            request_id=request.request_id,
            responder_agent_id=AGENT_CARD.agent_id,
            status="success",
            result={"insight": insight.dict()},
        ).dict()

    elif request.task == "query_insights":
        query = request.payload.get("query", "")
        top_k = request.payload.get("top_k", 3)
        if not query:
            return A2AResponse(
                request_id=request.request_id,
                responder_agent_id=AGENT_CARD.agent_id,
                status="error",
                error="query is required",
            ).dict()

        chunks = query_vector_db(query, top_k)
        logger.info(f"[{request.request_id}] Query '{query}' returned {len(chunks)} chunks")
        return A2AResponse(
            request_id=request.request_id,
            responder_agent_id=AGENT_CARD.agent_id,
            status="success",
            result={"chunks": chunks, "count": len(chunks)},
        ).dict()

    return A2AResponse(
        request_id=request.request_id,
        responder_agent_id=AGENT_CARD.agent_id,
        status="error",
        error=f"Unknown task: {request.task}",
    ).dict()


@app.get("/health")
async def health():
    return {"status": "ok", "agent": AGENT_CARD.agent_id, "vector_store": VECTOR_STORE_AVAILABLE}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True)
