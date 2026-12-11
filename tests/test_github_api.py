from __future__ import annotations

import base64
import json
import unittest

from core.github_api import GitHubClient, GitHubConfig, GitHubError


class FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, headers=None, timeout=None, **kwargs):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": headers,
                "timeout": timeout,
                "kwargs": kwargs,
            }
        )
        if not self.responses:
            raise AssertionError("unexpected request")
        return self.responses.pop(0)

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"method": "GET", "url": url, "headers": headers})
        if not self.responses:
            raise AssertionError("unexpected request")
        return self.responses.pop(0)


def make_config() -> GitHubConfig:
    return GitHubConfig(
        token="ghp_test",
        owner="kanha",
        repo="ultimate-flipper-bot",
        workflow="mt5_bot.yml",
        ref="main",
    )


class GitHubApiTests(unittest.TestCase):
    def test_dispatch_payload(self):
        session = FakeSession([FakeResponse(204, None)])
        client = GitHubClient(make_config(), session=session)
        client.dispatch(
            {
                "dry_run": True,
                "symbols": "BTCUSD",
                "mt5_password": "",
                "mt5_login": "12345",
            }
        )
        call = session.calls[0]
        self.assertEqual(call["method"], "POST")
        self.assertIn("/repos/kanha/ultimate-flipper-bot/actions/workflows/", call["url"])
        self.assertIn("/dispatches", call["url"])
        self.assertEqual(
            call["kwargs"]["json"],
            {
                "ref": "main",
                "inputs": {
                    "dry_run": "true",
                    "symbols": "BTCUSD",
                    "mt5_login": "12345",
                },
            },
        )
        self.assertIn("Bearer ghp_test", call["headers"]["Authorization"])

    def test_get_state_decodes_base64(self):
        state = {"mode": "live", "account": {"equity": 100.0}}
        encoded = base64.b64encode(json.dumps(state).encode()).decode()
        session = FakeSession(
            [FakeResponse(200, {"content": encoded, "encoding": "base64"})]
        )
        client = GitHubClient(make_config(), session=session)
        loaded = client.get_state()
        self.assertEqual(loaded["mode"], "live")
        self.assertEqual(loaded["account"]["equity"], 100.0)

    def test_get_state_missing_returns_none(self):
        session = FakeSession(
            [FakeResponse(404, {"message": "Not Found"}, "Not Found")]
        )
        client = GitHubClient(make_config(), session=session)
        self.assertIsNone(client.get_state())

    def test_latest_run(self):
        session = FakeSession(
            [
                FakeResponse(
                    200,
                    {
                        "workflow_runs": [
                            {
                                "id": 77,
                                "html_url": "https://github.com/kanha/repo/actions/runs/77",
                                "status": "completed",
                            }
                        ]
                    },
                )
            ]
        )
        client = GitHubClient(make_config(), session=session)
        run = client.latest_run()
        self.assertEqual(run["id"], 77)
        self.assertIn("/actions/workflows/mt5_bot.yml/runs", session.calls[0]["url"])

    def test_active_runs_and_exact_cancel_endpoint(self):
        session = FakeSession(
            [
                FakeResponse(
                    200,
                    {
                        "workflow_runs": [
                            {
                                "id": 991,
                                "name": "MT5 Flipper Bot",
                                "path": ".github/workflows/mt5_bot.yml",
                                "status": "in_progress",
                            }
                        ]
                    },
                ),
                FakeResponse(202, None),
            ]
        )
        client = GitHubClient(make_config(), session=session)
        run = client.stop()
        self.assertEqual(run["id"], 991)
        self.assertEqual(session.calls[0]["method"], "GET")
        self.assertIn("/repos/kanha/ultimate-flipper-bot/actions/runs", session.calls[0]["url"])
        self.assertEqual(
            session.calls[0]["kwargs"]["params"]["status"], "in_progress"
        )
        self.assertEqual(session.calls[1]["method"], "POST")
        self.assertTrue(
            session.calls[1]["url"].endswith(
                "/repos/kanha/ultimate-flipper-bot/actions/runs/991/cancel"
            )
        )

    def test_stop_returns_none_without_active_run(self):
        session = FakeSession(
            [FakeResponse(200, {"workflow_runs": []})]
        )
        client = GitHubClient(make_config(), session=session)
        self.assertIsNone(client.stop())

    def test_api_error_raises(self):
        session = FakeSession(
            [FakeResponse(401, {"message": "Bad credentials"}, "Bad credentials")]
        )
        client = GitHubClient(make_config(), session=session)
        with self.assertRaises(GitHubError) as context:
            client.dispatch({"dry_run": "true"})
        self.assertEqual(context.exception.status, 401)
        self.assertIn("Bad credentials", context.exception.message)

    def test_config_requires_fields(self):
        with self.assertRaises(ValueError):
            GitHubConfig.from_mapping({"owner": "kanha", "repo": "x"})

    def test_config_defaults(self):
        config = GitHubConfig.from_mapping(
            {"token": "t", "owner": "o", "repo": "r"}
        )
        self.assertEqual(config.workflow, "mt5_bot.yml")
        self.assertEqual(config.ref, "main")
        self.assertEqual(config.repo_slug, "o/r")


if __name__ == "__main__":
    unittest.main()
