"""Thin GitHub REST client used by the Streamlit dashboard.

Only the endpoints needed to dispatch the bot, read ``state.json`` and inspect
workflow runs are implemented.  No GitHub library is required.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Mapping

import requests

API_VERSION = "2022-11-28"


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"GitHub API {status}: {message}")
        self.status = status
        self.message = message


@dataclass(frozen=True)
class GitHubConfig:
    token: str
    owner: str
    repo: str
    workflow: str = "mt5_bot.yml"
    ref: str = "main"
    api_url: str = "https://api.github.com"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "GitHubConfig":
        missing = [
            key
            for key in ("token", "owner", "repo")
            if not str(raw.get(key, "")).strip()
        ]
        if missing:
            raise ValueError(
                "GitHub configuration is missing: " + ", ".join(missing)
            )
        return cls(
            token=str(raw["token"]).strip(),
            owner=str(raw["owner"]).strip(),
            repo=str(raw["repo"]).strip(),
            workflow=str(raw.get("workflow") or "mt5_bot.yml").strip(),
            ref=str(raw.get("ref") or "main").strip(),
            api_url=str(raw.get("api_url") or "https://api.github.com").rstrip("/"),
        )

    @property
    def repo_slug(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def workflow_url(self) -> str:
        return f"https://github.com/{self.repo_slug}/actions/workflows/{self.workflow}"


class GitHubClient:
    def __init__(
        self,
        config: GitHubConfig,
        session: requests.Session | None = None,
        timeout: int = 20,
    ):
        self.config = config
        self.session = session or requests.Session()
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "ultimate-flipper-dashboard",
        }

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        url = f"{self.config.api_url}{path}"
        extra_headers = kwargs.pop("headers", None) or {}
        headers = {**self.headers, **extra_headers}
        response = self.session.request(
            method,
            url,
            headers=headers,
            timeout=self.timeout,
            **kwargs,
        )
        if response.status_code >= 400:
            message = response.text
            try:
                payload = response.json()
                message = payload.get("message") or message
            except (ValueError, AttributeError):
                pass
            raise GitHubError(response.status_code, str(message))
        return response

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def dispatch(self, inputs: Mapping[str, Any] | None = None) -> None:
        payload_inputs: dict[str, str] = {}
        for key, value in (inputs or {}).items():
            if value is None:
                continue
            if isinstance(value, bool):
                text = "true" if value else "false"
            else:
                text = str(value).strip()
            if text == "":
                continue
            payload_inputs[key] = text

        self._request(
            "POST",
            f"/repos/{self.config.repo_slug}/actions/workflows/"
            f"{self.config.workflow}/dispatches",
            json={"ref": self.config.ref, "inputs": payload_inputs},
        )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def get_state(self) -> dict | None:
        try:
            response = self._request(
                "GET",
                f"/repos/{self.config.repo_slug}/contents/state.json",
                params={"ref": self.config.ref},
                headers={**self.headers, "Cache-Control": "no-cache"},
            )
        except GitHubError as exc:
            if exc.status == 404:
                return None
            raise

        payload = response.json()
        content = payload.get("content")
        if content:
            try:
                decoded = base64.b64decode(content).decode("utf-8")
                state = json.loads(decoded)
                if isinstance(state, dict):
                    return state
            except (ValueError, UnicodeDecodeError):
                pass

        download_url = payload.get("download_url")
        if download_url:
            raw = self.session.get(
                download_url,
                headers={**self.headers, "Cache-Control": "no-cache"},
                timeout=self.timeout,
            )
            if raw.status_code < 400:
                try:
                    state = raw.json()
                    if isinstance(state, dict):
                        return state
                except ValueError:
                    return None
        return None

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------
    def latest_run(self) -> dict | None:
        runs = self.list_runs(limit=1)
        return runs[0] if runs else None

    def list_runs(self, limit: int = 10) -> list[dict]:
        response = self._request(
            "GET",
            f"/repos/{self.config.repo_slug}/actions/workflows/"
            f"{self.config.workflow}/runs",
            params={"per_page": max(1, min(100, limit))},
        )
        payload = response.json()
        runs = payload.get("workflow_runs") or []
        return [run for run in runs if isinstance(run, dict)]

    def get_run(self, run_id: int) -> dict:
        response = self._request(
            "GET", f"/repos/{self.config.repo_slug}/actions/runs/{int(run_id)}"
        )
        return response.json()

    def active_runs(self) -> list[dict]:
        """Active runs from the exact endpoint the phone app uses."""

        response = self._request(
            "GET",
            f"/repos/{self.config.repo_slug}/actions/runs",
            params={"status": "in_progress", "per_page": 20},
            headers={**self.headers, "Cache-Control": "no-cache"},
        )
        payload = response.json()
        runs = payload.get("workflow_runs") or []
        return [run for run in runs if isinstance(run, dict)]

    def active_bot_run(self) -> dict | None:
        """Return the active ``mt5_bot.yml`` run, if one exists."""

        for run in self.active_runs():
            path = str(run.get("path") or "")
            name = str(run.get("name") or "")
            if self.config.workflow in path or self.config.workflow in name:
                return run
        return None

    def cancel_run(self, run_id: int) -> None:
        """Cancel one run.  GitHub answers 202 on success."""

        self._request(
            "POST",
            f"/repos/{self.config.repo_slug}/actions/runs/{int(run_id)}/cancel",
        )

    def stop(self) -> dict | None:
        """Cancel the active bot run and return the run that was stopped."""

        run = self.active_bot_run()
        if run is None:
            return None
        run_id = run.get("id")
        if run_id is None:
            return None
        self.cancel_run(int(run_id))
        return run

    def get_run_jobs(self, run_id: int) -> list[dict]:
        response = self._request(
            "GET",
            f"/repos/{self.config.repo_slug}/actions/runs/{int(run_id)}/jobs",
        )
        payload = response.json()
        return payload.get("jobs") or []

    def run_url(self, run: Mapping[str, Any]) -> str:
        html_url = run.get("html_url")
        if html_url:
            return str(html_url)
        run_id = run.get("id")
        if run_id:
            return f"https://github.com/{self.config.repo_slug}/actions/runs/{run_id}"
        return self.config.workflow_url
