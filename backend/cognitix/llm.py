"""Claude access: role -> key-slot routing, spend tracking, budget limits and a result cache.

Keys never leave the server. Spend is computed from the token usage the API returns.
"""

from __future__ import annotations

import base64
import time
import hashlib
import threading
from dataclasses import dataclass
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

from . import config, db

T = TypeVar("T", bound=BaseModel)

_clients: dict[int, anthropic.Anthropic] = {}
_clients_lock = threading.Lock()


class LlmError(RuntimeError):
    def __init__(self, message: str, code: str = "llm_error") -> None:
        super().__init__(message)
        self.code = code


class BudgetExceeded(LlmError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="budget_exceeded")


@dataclass
class CallResult:
    data: dict
    cached: bool
    cost_usd: float
    key_slot: int
    model: str


# ---------- routing ----------

def role_slots() -> dict[str, int]:
    stored = db.get_setting("role_slots", {})
    return {role: int(stored.get(role, config.DEFAULT_ROLE_SLOTS[role])) for role in config.ROLES}


def set_role_slots(mapping: dict[str, int]) -> dict[str, int]:
    current = role_slots()
    for role, slot in mapping.items():
        if role not in config.ROLES or slot not in (1, 2, 3):
            raise ValueError(f"Unknown role {role!r} or slot {slot!r} (slots are 1-3).")
        current[role] = slot
    db.set_setting("role_slots", current)
    return current


def billing_settings() -> dict:
    return db.get_setting(
        "billing", {"shared_billing": config.shared_billing_default(), "shared_pool_usd": 100.0}
    )


def set_billing_settings(shared_billing: bool, shared_pool_usd: float) -> dict:
    value = {"shared_billing": bool(shared_billing), "shared_pool_usd": max(0.0, float(shared_pool_usd))}
    db.set_setting("billing", value)
    return value


def _client(slot: int) -> anthropic.Anthropic:
    key = config.api_key_for_slot(slot)
    if not key:
        raise LlmError(f"No API key in slot {slot} on the server (.env).", code="no_key")
    with _clients_lock:
        if slot not in _clients:
            _clients[slot] = anthropic.Anthropic(api_key=key, max_retries=2, timeout=180)
        return _clients[slot]


# ---------- spend ----------

def spent_by_slot() -> dict[int, float]:
    rows = db.all_rows("SELECT key_slot, SUM(cost_usd) AS s FROM usage GROUP BY key_slot")
    return {int(r["key_slot"]): float(r["s"] or 0) for r in rows}


def spent_by_project(project_id: str) -> float:
    row = db.one("SELECT SUM(cost_usd) AS s FROM usage WHERE project_id=?", project_id)
    return float(row["s"] or 0) if row else 0.0


def budget_status() -> dict:
    spent = spent_by_slot()
    billing = billing_settings()
    slots = []
    for ks in config.key_slots():
        slots.append(
            {
                "slot": ks.slot,
                "env_name": ks.env_name,
                "configured": ks.configured,
                "declared_budget_usd": ks.declared_budget_usd,
                "spent_usd": round(spent.get(ks.slot, 0.0), 4),
            }
        )
    total = sum(spent.values())
    return {
        "slots": slots,
        "roles": role_slots(),
        "billing": billing,
        "total_spent_usd": round(total, 4),
        "model": config.MODEL,
        "pricing_per_mtok": dict(zip(("input", "output", "cache_read"), config.PRICING[config.MODEL])),
    }


def remaining_for_slot(slot: int) -> float:
    billing = billing_settings()
    spent = spent_by_slot()
    if billing["shared_billing"]:
        return billing["shared_pool_usd"] - sum(spent.values())
    declared = next(k.declared_budget_usd for k in config.key_slots() if k.slot == slot)
    return declared - spent.get(slot, 0.0)


_reserved: dict[str, float] = {}
_reserve_lock = threading.Lock()


def check_budget(role: str, project_id: str | None, estimate_usd: float) -> None:
    slot = role_slots()[role]
    if remaining_for_slot(slot) < estimate_usd:
        raise BudgetExceeded(
            f"Key budget (slot {slot}) exhausted: ${remaining_for_slot(slot):.2f} left, ~${estimate_usd:.2f} needed."
        )
    if project_id:
        row = db.one("SELECT budget_limit_usd FROM projects WHERE id=?", project_id)
        limit = row["budget_limit_usd"] if row else None
        if limit is not None and spent_by_project(project_id) + _reserved.get(project_id, 0.0) + estimate_usd > float(limit):
            raise BudgetExceeded(
                f"Project spend limit ${float(limit):.2f} reached (spent ${spent_by_project(project_id):.2f})."
            )


def _record_usage(project_id: str | None, role: str, slot: int, model: str, usage: Any,
                  latency_ms: float | None = None) -> float:
    inp = int(getattr(usage, "input_tokens", 0) or 0)
    out = int(getattr(usage, "output_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    cost = config.cost_usd(model, inp + cache_write, out, cache_read)
    db.execute(
        "INSERT INTO usage(project_id, role, key_slot, model, input_tokens, output_tokens, cost_usd, at, latency_ms) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        project_id, role, slot, model, inp + cache_write + cache_read, out, cost, db.now(), latency_ms,
    )
    return cost


# ---------- cache ----------

def cache_key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def cache_get(key: str) -> dict | None:
    row = db.one("SELECT value_json FROM llm_cache WHERE key=?", key)
    return db.loads(row["value_json"]) if row else None


def cache_put(key: str, value: dict) -> None:
    db.execute(
        "INSERT OR REPLACE INTO llm_cache(key, value_json, created_at) VALUES(?,?,?)", key, db.dumps(value), db.now()
    )


# ---------- calls ----------

def image_block(jpeg: bytes) -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(jpeg).decode()},
    }


def call_structured(
    *,
    role: str,
    project_id: str | None,
    system: str,
    content: list[dict],
    schema: type[T],
    effort: str = "low",
    max_tokens: int = 8000,
    estimate_usd: float = 0.05,
    key: str | None = None,
) -> CallResult:
    """One structured-output call. If `key` is given and cached, no API call (and no spend) happens."""
    slot = role_slots()[role]
    if key:
        hit = cache_get(key)
        if hit is not None:
            return CallResult(data=hit, cached=True, cost_usd=0.0, key_slot=slot, model=config.MODEL)
    with _reserve_lock:  # check + reserve atomically so parallel workers cannot all pass the same remaining budget
        check_budget(role, project_id, estimate_usd)
        if project_id:
            _reserved[project_id] = _reserved.get(project_id, 0.0) + estimate_usd
    try:
        return _call(role, project_id, system, content, schema, effort, max_tokens, key, slot)
    finally:
        if project_id:
            with _reserve_lock:
                _reserved[project_id] = max(0.0, _reserved.get(project_id, 0.0) - estimate_usd)


def _call(role: str, project_id: str | None, system: str, content: list[dict], schema: type[T], effort: str,
          max_tokens: int, key: str | None, slot: int) -> CallResult:
    client = _client(slot)
    started = time.perf_counter()
    try:
        response = client.beta.messages.parse(
            model=config.MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise LlmError(f"The API rejected the key in slot {slot}.", code="auth") from e
    except anthropic.RateLimitError as e:
        raise LlmError("Claude rate limit reached, try again shortly.", code="rate_limit") from e
    except anthropic.BadRequestError as e:
        message = str(getattr(e, "message", e))
        if "credit" in message.lower() or "balance" in message.lower():
            raise BudgetExceeded("The key has run out of Anthropic credits.") from e
        raise LlmError(f"Claude rejected the request: {message[:300]}", code="bad_request") from e
    except anthropic.APIConnectionError as e:
        raise LlmError("Cannot reach the Claude API.", code="network") from e
    except anthropic.APIStatusError as e:
        raise LlmError(f"Claude API error ({e.status_code}).", code="api") from e

    model_used = getattr(response, "model", config.MODEL) or config.MODEL
    cost = _record_usage(project_id, role, slot, model_used, response.usage, (time.perf_counter() - started) * 1000)
    if response.stop_reason == "refusal":
        raise LlmError("Claude declined this request.", code="refusal")
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        raise LlmError("Claude's answer was cut off or did not match the schema.", code="bad_output")
    data = response.parsed_output.model_dump()
    if key:
        cache_put(key, data)
    return CallResult(data=data, cached=False, cost_usd=cost, key_slot=slot, model=model_used)
