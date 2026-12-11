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


def publish_once(session: requests.Session) -> bool:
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
    args = parser.parse_args(argv)

    session = requests.Session()
    if args.once:
        return 0 if publish_once(session) else 1

    interval = max(15, int(os.environ.get("STATE_SYNC_INTERVAL", "300")))
    _log(f"started repo={os.environ.get('GITHUB_REPOSITORY')} interval={interval}s")
    while True:
        time.sleep(interval)
        publish_once(session)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:  # pragma: no cover - runner diagnostics
        print(f"state-sync fatal: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
