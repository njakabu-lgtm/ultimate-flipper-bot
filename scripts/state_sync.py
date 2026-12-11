"""Publish state.json while the continuous bot is running.

The dashboard reads the repository copy of ``state.json``.  A long-running
GitHub Actions job would otherwise leave that copy stale for hours.  This
process updates the file through the GitHub Contents API, which always writes
against the current remote SHA and therefore cannot get stuck in a rebase
conflict with another workflow's state commit.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://api.github.com"
API_VERSION = "2022-11-28"


def _log(message: str) -> None:
    print(f"state-sync: {message}", flush=True)


def _token() -> str:
    return os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
    }


def _read_state(path: str) -> bytes | None:
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def _compact(content: bytes, limit: int = 12) -> dict[str, object]:
    """Small snapshot for push telemetry (fits an ntfy message)."""
    try:
        state = json.loads(content)
    except Exception:
        return {"error": "state.json is not valid json"}

    account = state.get("account") or {}
    baskets = []
    for basket in state.get("baskets") or []:
        baskets.append(
            {
                "symbol": basket.get("symbol"),
                "direction": basket.get("direction"),
                "levels": basket.get("levels"),
                "volume": basket.get("volume"),
                "avg": basket.get("avg_entry"),
                "tp": basket.get("tp"),
                "pl": basket.get("profit"),
                "positions": [
                    {
                        "ticket": pos.get("ticket"),
                        "v": pos.get("volume"),
                        "open": pos.get("price_open"),
                        "now": pos.get("price_current"),
                        "sl": pos.get("sl"),
                        "tp": pos.get("tp"),
                        "pl": pos.get("profit"),
                    }
                    for pos in basket.get("positions") or []
                ],
            }
        )

    actions = [
        {
            "t": item.get("time"),
            "a": item.get("action"),
            "s": item.get("symbol"),
            "r": item.get("reason"),
        }
        for item in (state.get("actions") or [])[-limit:]
    ]

    return {
        "ts": state.get("updated_at"),
        "balance": account.get("balance"),
        "equity": account.get("equity"),
        "floating": account.get("profit"),
        "margin_free": account.get("margin_free"),
        "halted": (state.get("daily") or {}).get("halted"),
        "target": (state.get("config") or {}).get("profit_target"),
        "baskets": baskets,
        "actions": actions,
    }


def _publish_ntfy(session: requests.Session) -> bool:
    """Push a compact snapshot to ntfy without touching git history."""
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        _log("NTFY_TOPIC is not set")
        return False

    content = _read_state(os.environ.get("STATE_FILE", "state.json"))
    if content is None:
        _log("state.json is not available yet")
        return False

    payload = json.dumps(_compact(content), separators=(",", ":"))
    try:
        response = session.post(
            f"https://ntfy.sh/{topic}",
            data=payload.encode("utf-8"),
            headers={
                "Title": "flipper",
                "Priority": "default",
                "Tags": "chart_with_upwards_trend",
            },
            timeout=20,
        )
    except Exception as exc:  # network hiccup must never kill the run
        _log(f"ntfy error: {exc}")
        return False

    if response.ok:
        _log("ntfy pushed")
        return True
    _log(f"ntfy failed: {response.status_code} {response.text[:120]}")
    return False


def publish_once(
    session: requests.Session,
    mode: str | None = None,
) -> bool:
    mode = (mode or os.environ.get("STATE_SYNC_MODE", "git")).strip().lower()
    ok = True
    if mode in ("ntfy", "both"):
        ok = _publish_ntfy(session) and ok
    if mode in ("git", "both"):
        ok = _publish_git(session) and ok
    return ok


def _publish_git(session: requests.Session) -> bool:
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    branch = os.environ.get("GITHUB_REF_NAME", "main").strip() or "main"
    token = _token()
    if not repo or not token:
        _log("GITHUB_REPOSITORY or token is missing")
        return False

    content = _read_state(os.environ.get("STATE_FILE", "state.json"))
    if content is None:
        _log("state.json is not available yet")
        return False

    headers = _headers(token)
    url = f"{API_URL}/repos/{repo}/contents/state.json"

    for attempt in range(1, 4):
        response = session.get(
            url,
            headers=headers,
            params={"ref": branch},
            timeout=30,
        )
        if response.status_code == 404:
            sha = None
        elif response.ok:
            remote = response.json()
            sha = remote.get("sha")
            remote_content = remote.get("content")
            if remote_content:
                try:
                    if base64.b64decode(remote_content) == content:
                        _log("state unchanged")
                        return True
                except Exception:
                    pass
        else:
            _log(
                f"read attempt {attempt} failed: "
                f"{response.status_code} {response.text[:160]}"
            )
            time.sleep(5)
            continue

        body: dict[str, object] = {
            "message": "chore: live state sync [skip ci]",
            "content": base64.b64encode(content).decode("ascii"),
            "branch": branch,
        }
        if sha:
            body["sha"] = sha

        response = session.put(
            url,
            headers=headers,
            json=body,
            timeout=30,
        )
        if response.ok:
            _log("state pushed")
            return True

        _log(
            f"push attempt {attempt} failed: "
            f"{response.status_code} {response.text[:160]}"
        )
        time.sleep(5)

    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--once",
        action="store_true",
        help="publish one snapshot and exit",
    )
    parser.add_argument(
        "--git",
        action="store_true",
        help="force a git commit for this snapshot (used at job end)",
    )
    args = parser.parse_args(argv)

    session = requests.Session()
    if args.once:
        mode = "git" if args.git else os.environ.get("STATE_SYNC_MODE", "git")
        return 0 if publish_once(session, mode) else 1

    mode = os.environ.get("STATE_SYNC_MODE", "git").strip().lower()
    interval = max(15, int(os.environ.get("STATE_SYNC_INTERVAL", "300")))
    _log(f"started repo={os.environ.get('GITHUB_REPOSITORY')} interval={interval}s mode={mode}")
    while True:
        time.sleep(interval)
        publish_once(session, mode)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:  # pragma: no cover - runner diagnostics
        print(f"state-sync fatal: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
