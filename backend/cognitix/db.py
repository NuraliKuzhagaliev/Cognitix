"""SQLite persistence. Every user correction is stored with its before/after state."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import config

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  prompt TEXT NOT NULL DEFAULT '',
  stage TEXT NOT NULL DEFAULT 'describe',
  spec_json TEXT,
  spec_version INTEGER NOT NULL DEFAULT 0,
  zone_json TEXT,
  zone_version INTEGER NOT NULL DEFAULT 0,
  rule_json TEXT,
  rule_version INTEGER NOT NULL DEFAULT 0,
  video_json TEXT,
  budget_limit_usd REAL,
  is_demo INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  frame_no INTEGER NOT NULL,
  t REAL NOT NULL,
  path TEXT NOT NULL,
  sha TEXT NOT NULL,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  disputed INTEGER NOT NULL DEFAULT 0,
  dispute_reason TEXT,
  note TEXT,
  UNIQUE(project_id, frame_no)
);
CREATE TABLE IF NOT EXISTS objects (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  frame_id TEXT NOT NULL,
  cls TEXT NOT NULL,
  box_json TEXT NOT NULL,
  original_box_json TEXT,
  source TEXT NOT NULL,
  state TEXT NOT NULL,
  confidence REAL,
  note TEXT,
  provenance_json TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS revisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL,
  target TEXT NOT NULL,
  target_id TEXT NOT NULL,
  action TEXT NOT NULL,
  before_json TEXT,
  after_json TEXT,
  undone INTEGER NOT NULL DEFAULT 0,
  at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  version INTEGER NOT NULL,
  stats_json TEXT NOT NULL,
  path TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  progress_json TEXT NOT NULL DEFAULT '{}',
  params_json TEXT NOT NULL DEFAULT '{}',
  result_json TEXT,
  error TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT,
  role TEXT NOT NULL,
  key_slot INTEGER NOT NULL,
  model TEXT NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  cost_usd REAL NOT NULL,
  at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_cache (
  key TEXT PRIMARY KEY,
  value_json TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  meta_json TEXT NOT NULL,
  tracks_json TEXT,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  track_id TEXT,
  frame_no INTEGER NOT NULL,
  t REAL NOT NULL,
  origin TEXT NOT NULL,
  verdict TEXT,
  zone_version INTEGER NOT NULL,
  rule_version INTEGER NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
  key TEXT PRIMARY KEY,
  value_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS devices (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  name TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  created_at REAL NOT NULL,
  revoked_at REAL,
  last_seen REAL,
  version TEXT,
  state TEXT,
  status_json TEXT,
  frames_received INTEGER NOT NULL DEFAULT 0,
  history_json TEXT
);
CREATE TABLE IF NOT EXISTS device_runs (
  device_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  project_id TEXT NOT NULL,
  version TEXT NOT NULL,
  band TEXT NOT NULL,
  samples INTEGER NOT NULL DEFAULT 0,
  detected INTEGER NOT NULL DEFAULT 0,
  unsure INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  PRIMARY KEY (device_id, run_id)
);
CREATE TABLE IF NOT EXISTS drift_days (
  project_id TEXT NOT NULL,
  device_id TEXT NOT NULL,
  day TEXT NOT NULL,
  version TEXT NOT NULL,
  band TEXT NOT NULL,
  samples INTEGER NOT NULL DEFAULT 0,
  detected INTEGER NOT NULL DEFAULT 0,
  unsure INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (project_id, device_id, day, version, band)
);
CREATE INDEX IF NOT EXISTS idx_drift_days_project ON drift_days(project_id, day);
CREATE INDEX IF NOT EXISTS idx_frames_project ON frames(project_id);
CREATE INDEX IF NOT EXISTS idx_devices_project ON devices(project_id);
CREATE INDEX IF NOT EXISTS idx_objects_frame ON objects(frame_id);
CREATE INDEX IF NOT EXISTS idx_objects_project ON objects(project_id);
CREATE INDEX IF NOT EXISTS idx_revisions_project ON revisions(project_id);
CREATE INDEX IF NOT EXISTS idx_events_project ON events(project_id);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def loads(value: str | None) -> Any:
    return json.loads(value) if value else None


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


_conn: sqlite3.Connection | None = None


def init(path: Path | None = None) -> None:
    global _conn
    with _lock:
        _conn = _connect(path or config.DB_PATH)
        _conn.executescript(SCHEMA)
        _migrate(_conn)
        _conn.commit()


def _migrate(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(projects)")}
    if "cuts_json" not in cols:
        conn.execute("ALTER TABLE projects ADD COLUMN cuts_json TEXT")
    ucols = {r[1] for r in conn.execute("PRAGMA table_info(usage)")}
    if "latency_ms" not in ucols:
        conn.execute("ALTER TABLE usage ADD COLUMN latency_ms REAL")
    fcols = {r[1] for r in conn.execute("PRAGMA table_info(frames)")}
    if "prelabeled" not in fcols:  # 1 = the local detector already looked at this frame
        conn.execute("ALTER TABLE frames ADD COLUMN prelabeled INTEGER NOT NULL DEFAULT 0")
    ocols = {r[1] for r in conn.execute("PRAGMA table_info(objects)")}
    if "mask_json" not in ocols:  # polygons normalised 0..1 (masks.py); NULL = box only
        conn.execute("ALTER TABLE objects ADD COLUMN mask_json TEXT")
    if "rules_json" not in cols:  # list of rules (events.py RuleSet); NULL = the one zone-entry rule of rule_json
        conn.execute("ALTER TABLE projects ADD COLUMN rules_json TEXT")
    if "origin_json" not in fcols:  # where a frame came from when not the project's own media (a device camera)
        conn.execute("ALTER TABLE frames ADD COLUMN origin_json TEXT")
    if "device_target" not in cols:  # package version the project's devices must run; NULL = the newest package
        conn.execute("ALTER TABLE projects ADD COLUMN device_target TEXT")
    ecols = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
    for col in ("rule_id", "type", "detail_json"):  # which rule fired, its kind and its numbers
        if col not in ecols:
            conn.execute(f"ALTER TABLE events ADD COLUMN {col} TEXT")


def is_initialized() -> bool:
    return _conn is not None


@contextmanager
def tx() -> Iterator[sqlite3.Connection]:
    if _conn is None:
        init()
    assert _conn is not None
    with _lock:
        try:
            yield _conn
            _conn.commit()
        except Exception:
            _conn.rollback()
            raise


def one(sql: str, *args: Any) -> sqlite3.Row | None:
    with tx() as c:
        return c.execute(sql, args).fetchone()


def all_rows(sql: str, *args: Any) -> list[sqlite3.Row]:
    with tx() as c:
        return c.execute(sql, args).fetchall()


def execute(sql: str, *args: Any) -> None:
    with tx() as c:
        c.execute(sql, args)


def get_setting(key: str, default: Any) -> Any:
    row = one("SELECT value_json FROM settings WHERE key=?", key)
    return loads(row["value_json"]) if row else default


def set_setting(key: str, value: Any) -> None:
    execute(
        "INSERT INTO settings(key, value_json) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        key,
        dumps(value),
    )
