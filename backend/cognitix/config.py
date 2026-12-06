"""Server configuration. Secrets come only from the environment (.env), never from the client."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.environ.get("COGNITIX_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "cognitix.sqlite3"

# Roles of the Claude agents. Each role is bound to a key slot (1..3); the binding is editable in the UI.
ROLES = ("planner", "labeler", "engineer", "copilot")
DEFAULT_ROLE_SLOTS = {"planner": 1, "labeler": 2, "engineer": 3, "copilot": 1}

MODEL = os.environ.get("COGNITIX_MODEL", "claude-opus-5-5")
# USD per 1M tokens, Claude Opus 5.5 first-party list price (input, output, cache read).
PRICING = {"claude-opus-5-5": (4.0, 20.0, 0.20)}
PROMPT_VERSION = "2026-12-02.3"

MAX_UPLOAD_BYTES = 300 * 1024 * 1024
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_CLIPS = 20  # videos per project; the server joins them into one timeline
MIN_CLIP_KEYFRAMES = 4  # every clip gets at least this many keyframes to label
MAX_VIDEO_TOTAL_S = 60 * 60  # all clips of a project together; joined clips are re-encoded near-losslessly
MAX_CLIP_SIDE = 1920  # joined clips are brought to the first clip's size, at most this long side
MIN_FREE_DISK_BYTES = 2 * 1024**3
MAX_PHOTOS_UPLOAD_BYTES = 3 * 1024 * 1024 * 1024  # photos or a labeled dataset (.zip)


@dataclass(frozen=True)
class KeySlot:
    slot: int
    env_name: str
    configured: bool
    declared_budget_usd: float


def key_slots() -> list[KeySlot]:
    slots = []
    for i, name in enumerate(("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_2", "ANTHROPIC_API_KEY_3"), start=1):
        budget = float(os.environ.get(f"COGNITIX_KEY{i}_BUDGET_USD", "100"))
        slots.append(KeySlot(i, name, bool(os.environ.get(name, "").strip()), budget))
    return slots


def api_key_for_slot(slot: int) -> str | None:
    names = {1: "ANTHROPIC_API_KEY", 2: "ANTHROPIC_API_KEY_2", 3: "ANTHROPIC_API_KEY_3"}
    value = os.environ.get(names.get(slot, ""), "").strip()
    return value or None


def shared_billing_default() -> bool:
    return os.environ.get("COGNITIX_SHARED_BILLING", "0") == "1"


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> float:
    pin, pout, pcache = PRICING.get(model, PRICING["claude-opus-5-5"])
    return (input_tokens * pin + output_tokens * pout + cache_read_tokens * pcache) / 1_000_000
