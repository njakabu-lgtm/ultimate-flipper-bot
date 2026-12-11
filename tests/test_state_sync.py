from __future__ import annotations

import base64
import os
import tempfile
import unittest
from unittest import mock

from scripts import state_sync


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = ""
        self.ok = 200 <= status_code < 300

    def json(self) -> dict:
        return self._payload


class FakeSession:
    def __init__(self, remote: bytes):
        self.remote = remote
        self.puts: list[dict] = []

    def get(self, *_args, **_kwargs) -> FakeResponse:
        return FakeResponse(
            200,
            {
                "sha": "remote-sha",
                "content": base64.b64encode(self.remote).decode("ascii"),
            },
        )

    def put(self, *_args, **kwargs) -> FakeResponse:
        self.puts.append(kwargs["json"])
        return FakeResponse(200, {})


class StateSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp.name, "state.json")
        self.env = mock.patch.dict(
            os.environ,
            {
                "GITHUB_REPOSITORY": "owner/repo",
                "GH_TOKEN": "token",
                "STATE_FILE": self.path,
                "GITHUB_REF_NAME": "main",
            },
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_skips_identical_remote_state(self):
        with open(self.path, "wb") as handle:
            handle.write(b'{"mode":"live"}')
        session = FakeSession(b'{"mode":"live"}')
        self.assertTrue(state_sync.publish_once(session))
        self.assertEqual(session.puts, [])

    def test_publishes_changed_state_with_remote_sha(self):
        with open(self.path, "wb") as handle:
            handle.write(b'{"mode":"live","equity":771.0}')
        session = FakeSession(b'{"mode":"live","equity":770.0}')
        self.assertTrue(state_sync.publish_once(session))
        self.assertEqual(len(session.puts), 1)
        self.assertEqual(session.puts[0]["sha"], "remote-sha")
        decoded = base64.b64decode(session.puts[0]["content"])
        self.assertIn(b"771.0", decoded)


if __name__ == "__main__":
    unittest.main()
