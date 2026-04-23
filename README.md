# Federated Multi-Agent Real Estate System (A2A Protocol)

A production-ready, multi-repo multi-agent system for a real estate platform, built using the **Agent-to-Agent (A2A) Protocol**, **LangGraph**, **LangChain**, and **ChromaDB**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        USER / CLIENT                        │
│              POST http://localhost:8000/chat                │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              CONCIERGE AGENT  (port 8000)                   │
│                  LangGraph StateGraph                        │
│                                                             │
│  [1] discover_agents  → fetch Agent Cards from all agents   │
│  [2] classify_intent  → customer? property? query?          │
│  [3] route_to_agent   → call the right agent via A2A        │
│  [4] retrieve_rag     → fetch context from ChromaDB         │
│  [5] synthesize       → Groq LLaMA writes final response    │
└──────┬───────────────────────┬──────────────────────────────┘
       │ A2A Protocol          │ A2A Protocol
       │ (HTTP REST)           │ (HTTP REST)
       ▼                       ▼
┌─────────────┐      ┌──────────────────┐
│  Customer   │      │  Deal Onboarding │
│  Onboarding │      │  Agent (:8002)   │
│  (:8001)    │      │                  │
│             │      │  Auto-triggers ──┼──►┌───────────────────┐
│  Validates  │      │  after property  │   │   Marketing       │
│  Saves to   │      │  is saved        │   │   Intelligence    │
│  JSON store │      │                  │   │   Agent (:8003)   │
│             │      │  Saves to        │   │                   │
│  Returns    │      │  JSON store      │   │  Groq LLaMA       │
│  CUST-XXXX  │      │                  │   │  generates        │
└─────────────┘      │  Returns         │   │  insights         │
                     │  PROP-XXXX       │   │                   │
                     └──────────────────┘   │  Chunks + stores  │
                                            │  in ChromaDB      │
                                            │                   │
                                            │  Semantic search  │
                                            │  for RAG queries  │
                                            └───────────────────┘

Data Flow:
  Customer registers → CUST-ID saved to customers.json
  Property listed    → PROP-ID saved to properties.json
                     → Marketing Agent auto-triggered
                     → Insights saved to ChromaDB
  User queries       → ChromaDB semantic search
                     → LLM synthesizes answer with context
```

### Key flows
| Trigger | Flow |
|---------|------|
| "onboard customer" | Concierge → Customer Onboarding Agent → persist + return Customer ID |
| "onboard property" | Concierge → Deal Onboarding Agent → persist → **auto-trigger** Marketing Agent → store in ChromaDB |
| "query / search"   | Concierge → Marketing Agent (RAG query) → LLM synthesis → response |

---

## Repo Structure

```
real-estate-a2a/
├── shared/
│   ├── models/schemas.py        # Pydantic schemas (A2A + domain models)
│   └── utils/helpers.py         # Logger, JsonStore, A2A HTTP client
│
├── concierge-agent/
│   ├── src/main.py              # LangGraph orchestrator + FastAPI
│   └── Dockerfile
│
├── customer-onboarding-agent/
│   ├── src/main.py              # Validation + persistence
│   └── Dockerfile
│
├── deal-onboarding-agent/
│   ├── src/main.py              # Property validation + auto-trigger marketing
│   └── Dockerfile
│
├── marketing-intelligence-agent/
│   ├── src/main.py              # Insight generation + ChromaDB RAG
│   └── Dockerfile
│
├── docker-compose.yml
├── requirements.txt
├── test_e2e.py
└── README.md
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph `StateGraph` |
| Protocol | A2A (Agent-to-Agent) over REST |
| Framework | LangChain + FastAPI |
| Vector DB | ChromaDB (persistent) with JSON fallback |
| LLM | OpenAI GPT-4o / Anthropic Claude (configurable) |
| Embedding | ChromaDB default (sentence-transformers) |
| Persistence | JSON file store (swap for Redis/PostgreSQL easily) |
| Logging | Python `logging` with structured format |
| API Communication | httpx async REST |

---

## Setup Instructions

### Option A: Docker Compose (Recommended)

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd real-estate-a2a

# 2. Set environment variables (optional but recommended for LLM)
export OPENAI_API_KEY="sk-..."          # or leave blank for mock mode
export ANTHROPIC_API_KEY="sk-ant-..."   # optional alternative

# 3. Start all agents
docker-compose up --build

# 4. Run tests
python test_e2e.py
```

### Option B: Local (without Docker)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set PYTHONPATH to the project root
export PYTHONPATH=$(pwd)

# 3. Start each agent in a separate terminal:
cd customer-onboarding-agent/src && python main.py    # port 8001
cd deal-onboarding-agent/src     && python main.py    # port 8002
cd marketing-intelligence-agent/src && python main.py # port 8003
cd concierge-agent/src           && python main.py    # port 8000

# 4. Run tests
python test_e2e.py
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *(empty)* | Enables GPT-4o for insights & synthesis |
| `ANTHROPIC_API_KEY` | *(empty)* | Alternative LLM (Claude) |
| `CUSTOMER_AGENT_URL` | `http://localhost:8001` | Customer agent address |
| `DEAL_AGENT_URL` | `http://localhost:8002` | Deal agent address |
| `MARKETING_AGENT_URL` | `http://localhost:8003` | Marketing agent address |

> Without any API key the system runs in **mock/rule-based mode** — all workflows still function.

---

## API Reference

### Concierge Agent (`:8000`)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | Main user-facing endpoint |
| `GET`  | `/agents` | Discover all agent cards |
| `GET`  | `/.well-known/agent-card` | This agent's card |
| `GET`  | `/health` | Health check |

**POST `/chat` request body:**
```json
{
  "message": "onboard customer",
  "payload": { ...domain_data }
}
```

### Customer Onboarding Agent (`:8001`)

`POST /a2a/tasks/send` — task: `"onboard_customer"`

### Deal Onboarding Agent (`:8002`)

`POST /a2a/tasks/send` — task: `"onboard_property"`

### Marketing Intelligence Agent (`:8003`)

`POST /a2a/tasks/send` — tasks: `"analyze_property"` | `"query_insights"`

---

## Sample Test Cases

### 1. Register a Customer
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "onboard customer",
    "payload": {
      "name": "Priya Sharma",
      "email": "priya@example.com",
      "phone": "+91-9876543210",
      "budget_min": 5000000,
      "budget_max": 12000000,
      "preferred_location": "Bangalore",
      "property_type": "apartment",
      "requirements": "3BHK near metro"
    }
  }'
```

### 2. List a Property
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "onboard property",
    "payload": {
      "title": "Luxury 3BHK in Koramangala",
      "address": "42, 5th Block, Koramangala",
      "city": "Bangalore",
      "state": "Karnataka",
      "price": 9500000,
      "area_sqft": 1450,
      "bedrooms": 3,
      "bathrooms": 2,
      "property_type": "apartment",
      "amenities": ["parking", "gym", "swimming pool"]
    }
  }'
```

### 3. Query Market Insights (RAG)
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "query insights",
    "payload": { "query": "Bangalore apartment investment opportunities" }
  }'
```

### 4. Discover Agent Cards
```bash
curl http://localhost:8000/agents
```

---

## System Capabilities Demonstrated

| Capability | Implementation |
|-----------|----------------|
| Agent discovery | `GET /.well-known/agent-card` on each agent |
| A2A communication | Standard `A2ARequest`/`A2AResponse` envelopes over HTTP |
| LangGraph workflow | 5-node `StateGraph` in Concierge agent |
| Automatic triggering | Deal agent → Marketing agent (async fire-and-forget) |
| RAG retrieval | ChromaDB semantic search in Marketing agent |
| Persistence | JSON file store (plug-and-play with Redis/PostgreSQL) |
| Validation | Pydantic models with field-level validators |
| Logging | Structured logs across all agents |
| Duplicate prevention | Processed-IDs store in Marketing agent |
| LLM synthesis | OpenAI / Anthropic / mock fallback |

---

## Notes

- The system works **without any API key** using rule-based mock insights.
- ChromaDB falls back to a JSON store if not available.
- All agents are independently deployable (separate Dockerfiles).
- Swap `JsonStore` with any database by implementing the same `.get`/`.set`/`.values` interface.