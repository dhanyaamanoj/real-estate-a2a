"""
Shared Pydantic schemas for the Real Estate A2A Multi-Agent System.
All agents import from here to ensure consistent data contracts.
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
import uuid
from datetime import datetime


# ─────────────────────────────────────────────
# A2A Protocol Models
# ─────────────────────────────────────────────

class AgentCapability(BaseModel):
    name: str
    description: str
    input_schema: Dict[str, Any] = {}
    output_schema: Dict[str, Any] = {}


class AgentCard(BaseModel):
    """Describes an agent's identity and capabilities (A2A discovery contract)."""
    agent_id: str
    name: str
    description: str
    version: str = "1.0.0"
    base_url: str
    capabilities: List[AgentCapability]
    tags: List[str] = []


class A2ARequest(BaseModel):
    """Standard A2A request envelope."""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender_agent_id: str
    task: str
    payload: Dict[str, Any]
    metadata: Dict[str, Any] = {}
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class A2AResponse(BaseModel):
    """Standard A2A response envelope."""
    request_id: str
    responder_agent_id: str
    status: str  # "success" | "error" | "partial"
    result: Dict[str, Any] = {}
    error: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


# ─────────────────────────────────────────────
# Domain Models
# ─────────────────────────────────────────────

class CustomerData(BaseModel):
    name: str = Field(..., min_length=2)
    email: str = Field(..., pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
    phone: str
    budget_min: float = Field(..., gt=0)
    budget_max: float = Field(..., gt=0)
    preferred_location: str
    property_type: str  # apartment / villa / plot / commercial
    requirements: Optional[str] = None

    @validator("budget_max")
    def max_must_exceed_min(cls, v, values):
        if "budget_min" in values and v <= values["budget_min"]:
            raise ValueError("budget_max must be greater than budget_min")
        return v


class CustomerRecord(CustomerData):
    customer_id: str = Field(default_factory=lambda: f"CUST-{str(uuid.uuid4())[:8].upper()}")
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class PropertyData(BaseModel):
    title: str
    address: str
    city: str
    state: str
    price: float = Field(..., gt=0)
    area_sqft: float = Field(..., gt=0)
    bedrooms: Optional[int] = None
    bathrooms: Optional[int] = None
    property_type: str
    amenities: List[str] = []
    year_built: Optional[int] = None
    description: Optional[str] = None


class PropertyRecord(PropertyData):
    property_id: str = Field(default_factory=lambda: f"PROP-{str(uuid.uuid4())[:8].upper()}")
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class MarketInsight(BaseModel):
    property_id: str
    trends: str
    risk_signals: str
    opportunity_indicators: str
    price_analysis: str
    neighborhood_score: float
    investment_rating: str  # A / B / C / D
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class QueryRequest(BaseModel):
    query: str
    customer_id: Optional[str] = None
    top_k: int = 3
