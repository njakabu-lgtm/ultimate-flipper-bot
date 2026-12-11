from __future__ import annotations

import json
import logging
import os
import unittest
import urllib.error
from unittest import mock

import main


class _Response:
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class DispatchSuccessorTests(unittest.TestCase):
    def setUp(self):
        self.log = logging.getLogger("handoff-test")
        env = mock.patch.dict(
            os.environ,
            {
                "GITHUB_ACTIONS": "true",
                "GITHUB_REPOSITORY": "frendj282-coder/ultimate-flipper-bot",
                "GH_TOKEN": "test-token",
                "GITHUB_REF_NAME": "main",
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def test_posts_to_the_workflow_dispatch_endpoint(self):
        seen = {}

        def opener(request, timeout=None):
            seen["url"] = request.full_url
            seen["body"] = json.loads(request.data.decode("utf-8"))
            seen["auth"] = request.get_header("Authorization")
            return _Response()

        ok = main.dispatch_successor(
            self.log, dry_run=True, max_seconds=20400, opener=opener
        )
        self.assertTrue(ok)
        self.assertIn(
            "/repos/frendj282-coder/ultimate-flipper-bot/actions/workflows/"
            "mt5_bot.yml/dispatches",
            seen["url"],
        )
        self.assertEqual(seen["auth"], "Bearer test-token")
        self.assertEqual(seen["body"]["ref"], "main")
        self.assertEqual(seen["body"]["inputs"]["action"], "trade")
        self.assertEqual(seen["body"]["inputs"]["dry_run"], "true")
        self.assertEqual(seen["body"]["inputs"]["max_seconds"], "20400")

    def test_live_run_dispatches_a_live_successor(self):
        seen = {}

        def opener(request, timeout=None):
            seen["body"] = json.loads(request.data.decode("utf-8"))
            return _Response()

        main.dispatch_successor(self.log, dry_run=False, opener=opener)
        self.assertEqual(seen["body"]["inputs"]["dry_run"], "false")

    def test_successor_keeps_profile_and_symbols(self):
        seen = {}

        def opener(request, timeout=None):
            seen["body"] = json.loads(request.data.decode("utf-8"))
            return _Response()

        main.dispatch_successor(
            self.log,
            dry_run=False,
            profile="swing",
            symbols="GOLD,GBPJPY,US100",
            opener=opener,
        )
        self.assertEqual(seen["body"]["inputs"]["profile"], "swing")
        self.assertEqual(
            seen["body"]["inputs"]["symbols"], "GOLD,GBPJPY,US100"
        )

    def test_refuses_outside_github_actions(self):
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}):
            called = {"n": 0}

            def opener(*args, **kwargs):
                called["n"] += 1
                return _Response()

            self.assertFalse(main.dispatch_successor(self.log, opener=opener))
            self.assertEqual(called["n"], 0)

    def test_refuses_without_token(self):
        with mock.patch.dict(os.environ, {"GH_TOKEN": "", "GITHUB_TOKEN": ""}):
            self.assertFalse(
                main.dispatch_successor(
                    self.log, opener=lambda *a, **k: self.fail("no call")
                )
            )

    def test_falls_back_to_the_workflow_token(self):
        seen = []

        def opener(request, timeout=None):
            auth = request.get_header("Authorization")
            seen.append(auth)
            if len(seen) == 1:
                raise urllib.error.HTTPError(
                    request.full_url, 403, "forbidden", {}, None
                )
            return _Response()

        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "workflow-token"}):
            self.assertTrue(main.dispatch_successor(self.log, opener=opener))
        self.assertEqual(seen[0], "Bearer test-token")
        self.assertEqual(seen[1], "Bearer workflow-token")

    def test_http_error_is_swallowed(self):
        def opener(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 403, "forbidden", {}, None
            )

        self.assertFalse(main.dispatch_successor(self.log, opener=opener))

    def test_transport_error_is_swallowed(self):
        def opener(request, timeout=None):
            raise TimeoutError("slow")

        self.assertFalse(main.dispatch_successor(self.log, opener=opener))


class HandoffDueTests(unittest.TestCase):
    def test_fires_inside_the_window(self):
        self.assertTrue(main.handoff_due(600.0, 600.0, 0, False, 100.0, 0.0))
        self.assertTrue(main.handoff_due(120.0, 600.0, 0, False, 100.0, 0.0))

    def test_waits_until_the_window_opens(self):
        self.assertFalse(main.handoff_due(601.0, 600.0, 0, False, 100.0, 0.0))

    def test_never_fires_twice(self):
        self.assertFalse(main.handoff_due(100.0, 600.0, 1, True, 100.0, 0.0))

    def test_backs_off_between_attempts(self):
        self.assertFalse(main.handoff_due(100.0, 600.0, 1, False, 100.0, 160.0))
        self.assertTrue(main.handoff_due(100.0, 600.0, 1, False, 160.0, 160.0))

    def test_gives_up_after_three_attempts(self):
        self.assertFalse(main.handoff_due(100.0, 600.0, 3, False, 100.0, 0.0))

    def test_disabled_window_never_fires(self):
        self.assertFalse(main.handoff_due(100.0, 0.0, 0, False, 100.0, 0.0))

    def test_expired_block_does_not_hand_off(self):
        self.assertFalse(main.handoff_due(0.0, 600.0, 0, False, 100.0, 0.0))


if __name__ == "__main__":
    unittest.main()
