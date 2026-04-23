"""
Shared utilities: structured logging, JSON file-based persistence, and HTTP helpers.
"""

import logging
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx


# ─────────────────────────────────────────────
# Logger
# ─────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ─────────────────────────────────────────────
# Simple JSON File-Based Persistence (SQLite-free)
# ─────────────────────────────────────────────

class JsonStore:
    """
    A minimal JSON-file key-value store for persistent storage
    across agent restarts. Safe for single-process usage.
    """

    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self.filepath.exists():
            self._write({})

    def _read(self) -> Dict:
        with open(self.filepath, "r") as f:
            return json.load(f)

    def _write(self, data: Dict):
        with open(self.filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def set(self, key: str, value: Any):
        data = self._read()
        data[key] = value
        self._write(data)

    def get(self, key: str) -> Optional[Any]:
        return self._read().get(key)

    def get_all(self) -> Dict:
        return self._read()

    def exists(self, key: str) -> bool:
        return key in self._read()

    def delete(self, key: str):
        data = self._read()
        data.pop(key, None)
        self._write(data)

    def values(self) -> List[Any]:
        return list(self._read().values())


# ─────────────────────────────────────────────
# A2A HTTP Client
# ─────────────────────────────────────────────

async def call_agent(base_url: str, task: str, payload: Dict, sender_id: str) -> Dict:
    """
    Send an A2A request to a remote agent and return the parsed A2AResponse dict.
    """
    from shared.models.schemas import A2ARequest
    req = A2ARequest(
        sender_agent_id=sender_id,
        task=task,
        payload=payload,
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{base_url}/a2a/tasks/send",
            json=req.dict(),
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()


async def fetch_agent_card(base_url: str) -> Dict:
    """Fetch the Agent Card from a remote agent."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(f"{base_url}/.well-known/agent-card")
        resp.raise_for_status()
        return resp.json()
