from __future__ import annotations

import os
import unittest

import yaml


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, ".github", "workflows", "mt5_bot.yml")
        with open(path, "r", encoding="utf-8") as handle:
            cls.workflow = yaml.safe_load(handle)
        cls.steps = cls.workflow["jobs"]["flip"]["steps"]

    def _step(self, name: str) -> dict:
        for step in self.steps:
            if step.get("name") == name:
                return step
        raise AssertionError(f"step not found: {name}")

    def test_triggers(self):
        triggers = self.workflow.get("on") or self.workflow.get(True)
        self.assertIn("schedule", triggers)
        self.assertIn("workflow_dispatch", triggers)
        inputs = triggers["workflow_dispatch"]["inputs"]
        for key in (
            "mt5_login",
            "mt5_password",
            "mt5_server",
            "symbols",
            "dry_run",
            "action",
            "rsi_oversold",
            "rsi_overbought",
            "max_seconds",
        ):
            self.assertIn(key, inputs)
        self.assertEqual(
            triggers["workflow_dispatch"]["inputs"]["action"]["options"],
            ["trade", "check", "inspect", "flatten"],
        )
        self.assertIn("0 */5 * * *", triggers["schedule"][0]["cron"])

    def test_windows_runner_and_permissions(self):
        job = self.workflow["jobs"]["flip"]
        self.assertEqual(job["runs-on"], "windows-latest")
        self.assertEqual(self.workflow["permissions"]["contents"], "write")
        self.assertEqual(self.workflow["permissions"]["actions"], "write")
        self.assertEqual(job["timeout-minutes"], 360)
        self.assertIn("concurrency", self.workflow)

    def test_allows_rsi_threshold_override(self):
        env = self.workflow["jobs"]["flip"]["env"]
        self.assertIn("RSI_OVERSOLD", env)
        self.assertIn("RSI_OVERBOUGHT", env)
        self.assertIn("ENTRY_MODE", env)
        self.assertIn("inputs.rsi_oversold", env["RSI_OVERSOLD"])
        self.assertIn("inputs.rsi_overbought", env["RSI_OVERBOUGHT"])
        self.assertIn("signal", env["ENTRY_MODE"])

    def test_installs_mt5_silently(self):
        step = self._step("Install MetaTrader 5")
        script = step["run"]
        self.assertIn("fxpro5setup.exe", script)
        self.assertIn("progroup-cdn.com", script)
        self.assertIn("/auto", script)
        self.assertIn("terminal64.exe", script)

    def test_enables_python_trade_api(self):
        step = self._step("Configure and start MT5")
        script = step["run"]
        self.assertIn("AllowLiveTrading=1", script)
        self.assertIn("Api=0", script)
        self.assertIn("/config:", script)

    def test_masks_credentials(self):
        step = self._step("Resolve and mask credentials")
        script = step["run"]
        self.assertIn("::add-mask::", script)
        self.assertIn("GITHUB_ENV", script)
        self.assertIn("SECRET_PASSWORD", script)

    def test_runs_trade_or_check(self):
        step = self._step("Run flipper")
        script = step["run"]
        self.assertIn("python main.py --max-seconds", script)
        self.assertIn("scripts/state_sync.py", script)
        self.assertIn("python main.py --check", script)
        self.assertIn("$env:ACTION", script)

    def test_stream_environment(self):
        env = self.workflow["jobs"]["flip"]["env"]
        self.assertIn("LOOP_INTERVAL", env)
        self.assertIn("MAX_SECONDS", env)
        self.assertIn("STATE_SYNC_INTERVAL", env)
        self.assertIn("MAX_BASKETS_PER_SYMBOL", env)
        self.assertIn("SIGNAL_RISK_PERCENT", env)
        self.assertIn("BASKET_RISK_ATR", env)
        self.assertIn("BASKET_TP_LADDER_ATR", env)
        self.assertIn("MAX_GLOBAL_VOLUME", env)
        self.assertIn("RSI_PERIOD", env)
        self.assertIn("ATR_PERIOD", env)
        self.assertIn("CONFIRM_REVERSAL", env)
        self.assertIn("TREND_TIMEFRAME", env)
        self.assertIn("TREND_EMA_PERIOD", env)
        self.assertIn("MAX_BURSTS_PER_DAY", env)
        self.assertIn("DEVIATION", env)

    def test_ofi_scalper_environment(self):
        env = self.workflow["jobs"]["flip"]["env"]
        self.assertIn("flip", env["ENGINE"])
        self.assertEqual(env["OFI_THRESHOLD"], "${{ vars.OFI_THRESHOLD || '0.4' }}")
        self.assertIn("AI_BUY_THRESHOLD", env)
        self.assertIn("AI_SELL_THRESHOLD", env)
        self.assertIn("AI_ENTROPY_LIMIT", env)
        self.assertIn("MAX_OPEN_POSITIONS", env)
        self.assertIn("TRAILING_DISTANCE_POINTS", env)
        self.assertIn("PYRAMID_STEP_POINTS", env)
        self.assertIn("REVERSE_PENDING", env)
        self.assertIn("GOLD_TRAILING_POINTS", env)
        self.assertIn("FLIP_RISK_PERCENT", env)
        self.assertEqual(env["LOOP_INTERVAL"], "${{ vars.LOOP_INTERVAL || '2' }}")

    def test_keep_alive_dispatches_when_idle(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, ".github", "workflows", "keep_alive.yml")
        with open(path, "r", encoding="utf-8") as handle:
            workflow = yaml.safe_load(handle)
        triggers = workflow.get("on") or workflow.get(True)
        self.assertEqual(triggers["schedule"][0]["cron"], "0 */5 * * *")
        self.assertIn("workflow_dispatch", triggers)
        self.assertEqual(workflow["permissions"]["actions"], "write")
        script = workflow["jobs"]["activate"]["steps"][0]["run"]
        self.assertIn("status=in_progress", script)
        self.assertIn("status=queued", script)
        self.assertIn('.state // "unknown"', script)
        self.assertIn('"${state}" != "active"', script)
        self.assertIn(
            "/actions/workflows/mt5_bot.yml/dispatches", script
        )
        self.assertIn("secrets.BOT_PAT", str(workflow))

    def test_restarts_stream_after_check(self):
        step = self._step("Restart continuous stream after check")
        self.assertIn("workflow_dispatch", step["if"])
        self.assertIn("dispatches", step["run"])
        self.assertEqual(step["env"]["GH_TOKEN"], "${{ secrets.GITHUB_TOKEN }}")

    def test_persists_state(self):
        step = self._step("Persist state")
        self.assertEqual(step["if"], "always()")
        self.assertIn("scripts/state_sync.py --once", step["run"])
        self.assertEqual(step["env"]["GH_TOKEN"], "${{ secrets.GITHUB_TOKEN }}")

    def test_uploads_artifacts(self):
        step = self._step("Upload state and logs")
        self.assertEqual(step["if"], "always()")
        self.assertIn("state.json", step["with"]["path"])

    def test_cleans_up_credentials(self):
        step = self._step("Remove credential file and stop terminal")
        self.assertEqual(step["if"], "always()")
        self.assertIn("start.ini", step["run"])


if __name__ == "__main__":
    unittest.main()
