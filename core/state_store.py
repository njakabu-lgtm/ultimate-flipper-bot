"""Atomic JSON state persistence for GitHub Actions and the dashboard."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_state() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": utc_now_iso(),
        "mode": "unknown",
        "account": {},
        "daily": {
            "date": "",
            "start_equity": 0.0,
            "peak_equity": 0.0,
            "drawdown_pct": 0.0,
            "halted": False,
            "halt_reason": "",
            "halt_time": None,
            "bursts": 0,
        },
        "baskets": [],
        "symbols": {},
        "actions": [],
        "history": [],
        "last_run": {
            "status": "never",
            "error": None,
            "started_at": None,
            "finished_at": None,
            "duration_ms": None,
        },
        "check": {},
        "config": {},
    }


def _deep_merge(base: dict, incoming: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in incoming.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class StateStore:
    def __init__(self, path: str):
        self.path = path

    def load(self) -> dict:
        if not os.path.exists(self.path):
            return default_state()
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return default_state()
        if not isinstance(raw, dict):
            return default_state()
        return _deep_merge(default_state(), raw)

    def save(self, state: dict) -> None:
        state = copy.deepcopy(state)
        state["schema_version"] = SCHEMA_VERSION
        state["updated_at"] = utc_now_iso()
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        descriptor, temp_path = tempfile.mkstemp(
            prefix=".state-", suffix=".json", dir=directory
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(state, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        except Exception:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise

    def update(self, **fields: Any) -> dict:
        state = self.load()
        state.update(fields)
        self.save(state)
        return state

    def append_history(self, state: dict, max_points: int = 500) -> dict:
        account = state.get("account") or {}
        daily = state.get("daily") or {}
        history = state.setdefault("history", [])
        if not isinstance(history, list):
            history = []
            state["history"] = history
        history.append(
            {
                "time": utc_now_iso(),
                "equity": account.get("equity", 0.0),
                "balance": account.get("balance", 0.0),
                "drawdown_pct": daily.get("drawdown_pct", 0.0),
            }
        )
        if len(history) > max_points:
            del history[: len(history) - max_points]
        return state
