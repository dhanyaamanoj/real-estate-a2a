"""
End-to-End Test Script for the Real Estate A2A Multi-Agent System
Run this after all agents are started to verify the full workflow.

Usage:
    python test_e2e.py
"""

import asyncio
import httpx
import json

BASE_URLS = {
    "concierge":  "http://localhost:8000",
    "customer":   "http://localhost:8001",
    "deal":       "http://localhost:8002",
    "marketing":  "http://localhost:8003",
}

TIMEOUT = httpx.Timeout(30.0)


async def check_health():
    print("\n── Health Checks ──────────────────────────────")
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for name, url in BASE_URLS.items():
            try:
                r = await client.get(f"{url}/health")
                print(f"  ✓ {name}: {r.json()}")
            except Exception as e:
                print(f"  ✗ {name}: UNREACHABLE — {e}")


async def test_agent_cards():
    print("\n── Agent Card Discovery ───────────────────────")
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for name, url in BASE_URLS.items():
            try:
                r = await client.get(f"{url}/.well-known/agent-card")
                card = r.json()
                print(f"  ✓ {name}: {card.get('name')} — {len(card.get('capabilities', []))} capabilities")
            except Exception as e:
                print(f"  ✗ {name}: {e}")


async def test_customer_onboarding():
    print("\n── Test 1: Customer Onboarding ────────────────")
    payload = {
        "name": "Priya Sharma",
        "email": "priya.sharma@example.com",
        "phone": "+91-9876543210",
        "budget_min": 5000000,
        "budget_max": 12000000,
        "preferred_location": "Bangalore",
        "property_type": "apartment",
        "requirements": "3BHK with parking, near metro",
    }

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(
            f"{BASE_URLS['concierge']}/chat",
            json={"message": "onboard customer", "payload": payload},
        )
    result = r.json()
    print(f"  Intent   : {result.get('intent')}")
    print(f"  Customer : {result.get('agent_result', {}).get('customer_id', 'N/A')}")
    print(f"  Response : {result.get('response', '')[:200]}")
    return result.get("agent_result", {}).get("customer_id")


async def test_property_onboarding():
    print("\n── Test 2: Property Onboarding ────────────────")
    payload = {
        "title": "Luxury 3BHK in Koramangala",
        "address": "42, 5th Block, Koramangala",
        "city": "Bangalore",
        "state": "Karnataka",
        "price": 9500000,
        "area_sqft": 1450,
        "bedrooms": 3,
        "bathrooms": 2,
        "property_type": "apartment",
        "amenities": ["parking", "gym", "swimming pool", "power backup", "security"],
        "year_built": 2021,
        "description": "Premium apartment in prime Bangalore location",
    }

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(
            f"{BASE_URLS['concierge']}/chat",
            json={"message": "onboard property", "payload": payload},
        )
    result = r.json()
    print(f"  Intent    : {result.get('intent')}")
    print(f"  Property  : {result.get('agent_result', {}).get('property_id', 'N/A')}")
    print(f"  Marketing : {result.get('agent_result', {}).get('marketing_analysis', 'N/A')}")
    print(f"  Response  : {result.get('response', '')[:200]}")
    return result.get("agent_result", {}).get("property_id")


async def test_rag_query():
    print("\n── Test 3: RAG Query via Concierge ────────────")
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        # Wait a moment for marketing analysis to complete
        await asyncio.sleep(2)
        r = await client.post(
            f"{BASE_URLS['concierge']}/chat",
            json={
                "message": "query insights",
                "payload": {"query": "Bangalore apartment investment opportunities"},
            },
        )
    result = r.json()
    print(f"  Intent  : {result.get('intent')}")
    print(f"  Chunks  : {len(result.get('rag_context', []))}")
    print(f"  Response: {result.get('response', '')[:300]}")


async def test_validation_errors():
    print("\n── Test 4: Validation Error Handling ──────────")
    bad_payload = {
        "name": "X",          # too short
        "email": "not-an-email",
        "phone": "123",
        "budget_min": 1000000,
        "budget_max": 500000,  # less than min — should fail
        "preferred_location": "Mumbai",
        "property_type": "apartment",
    }

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.post(
            f"{BASE_URLS['customer']}/a2a/tasks/send",
            json={
                "sender_agent_id": "test",
                "task": "onboard_customer",
                "payload": bad_payload,
            },
        )
    result = r.json()
    print(f"  Status : {result.get('status')}")
    print(f"  Error  : {result.get('error', 'none')[:200]}")


async def test_concierge_agent_discovery():
    print("\n── Test 5: Concierge Agent Discovery ──────────")
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        r = await client.get(f"{BASE_URLS['concierge']}/agents")
    agents = r.json()
    for aid, card in agents.items():
        status = "✓" if "name" in card else "✗"
        print(f"  {status} {aid}: {card.get('name', card.get('error', 'unknown'))}")


async def main():
    print("=" * 55)
    print("  Real Estate A2A System — End-to-End Test Suite")
    print("=" * 55)

    await check_health()
    await test_agent_cards()
    await test_customer_onboarding()
    await test_property_onboarding()
    await test_rag_query()
    await test_validation_errors()
    await test_concierge_agent_discovery()

    print("\n── All tests complete ─────────────────────────\n")


if __name__ == "__main__":
    asyncio.run(main())
