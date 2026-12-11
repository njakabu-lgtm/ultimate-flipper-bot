"""Ultimate Flipper control agent.

Runs beside the MT5 terminal on the trading host.  It owns the bot process,
keeps the MT5 credentials in a 0600 file, and serves the mobile control panel
plus the small JSON API used by the Android client.

Zero third-party dependencies: the whole service is Python standard library,
so it starts on a bare Ubuntu VPS, on Termux, or inside a proot sandbox.

Launchers
---------
native Python host : ``python main.py --live``
Wine host          : set ``BOT_WINE`` and ``BOT_PYTHON``; the agent then runs
                     ``wine C:\\...\\python.exe main.py --live``.
"""

from __future__ import annotations

import json
import logging
import os

import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = REPO_ROOT / "agent"
STATIC_DIR = AGENT_DIR / "static"
RUNTIME_FILE = AGENT_DIR / "runtime.json"
PID_FILE = AGENT_DIR / "bot.pid"
BOT_OUT = AGENT_DIR / "bot.out"
AGENT_LOG = AGENT_DIR / "agent.log"
STATE_FILE = REPO_ROOT / "state.json"
BOT_LOG = REPO_ROOT / "logs" / "flipper.log"

AGENT_VERSION = "1.0.0"
MAX_BODY = 1_000_000

# Settings the mobile client may change.  Everything else is rejected so the
# API can never be used to inject PATH / LD_PRELOAD / WINEPREFIX or similar.
ALLOWED_SETTINGS = {
    "SYMBOLS",
    "TIMEFRAME",
    "TIMEFRAMES",
    "TREND_TIMEFRAME",
    "TREND_EMA_PERIOD",
    "RSI_PERIOD",
    "RSI_OVERSOLD",
    "RSI_OVERBOUGHT",
    "RSI_PROFILE",
    "RSI_SYMBOL_LEVELS",
    "ENTRY_MODE",
    "ENGINE",
    "OFI_THRESHOLD",
    "OFI_DEPTH",
    "OFI_ENTRY_BUFFER_POINTS",
    "OFI_PENDING_TTL",
    "AI_ENABLED",
    "AI_INTERVAL_MS",
    "AI_WINDOW",
    "AI_BUY_THRESHOLD",
    "AI_SELL_THRESHOLD",
    "AI_ENTROPY_LIMIT",
    "MAX_OPEN_POSITIONS",
    "TRAILING_DISTANCE_POINTS",
    "PYRAMID_STEP_POINTS",
    "SL_UPDATE_TOLERANCE_POINTS",
    "REVERSE_PENDING",
    "ATR_PERIOD",
    "SIGNAL_ON_CLOSED_CANDLES",
    "CONFIRM_REVERSAL",
    "SIGNAL_RISK_PERCENT",
    "MAX_DAILY_DRAWDOWN",
    "MARTINGALE_MULT",
    "MAX_LEVELS",
    "GRID_STEP_ATR",
    "GRID_STEP_MIN_POINTS",
    "MAX_BASKETS_PER_SYMBOL",
    "MAX_GLOBAL_VOLUME",
    "MAX_TOTAL_VOLUME",
    "BASE_LOT",
    "BASKET_TP_ATR",
    "BASKET_TP_LADDER_ATR",
    "BASKET_TP_SPREAD_MULT",
    "BASKET_TP_MIN_POINTS",
    "BASKET_RISK_ATR",
    "MAX_SPREAD_POINTS",
    "BREAKER_CLOSE_SCOPE",
    "TRADE_HOURS_UTC",
    "MAX_BURSTS_PER_DAY",
    "FREE_MARGIN_BUFFER",
    "TP_UPDATE_TOLERANCE_POINTS",
    "LOOP_INTERVAL",
    "MAGIC",
    "DEVIATION",
    "CHART_CANDLES",
    "HISTORY_CANDLES",
    "LOG_LEVEL",
}

MT5_ENV = {
    "login": "MT5_LOGIN",
    "password": "MT5_PASSWORD",
    "server": "MT5_SERVER",
    "path": "MT5_PATH",
}

DEFAULT_RUNTIME: dict[str, Any] = {
    "token": "",
    "mt5": {"login": "", "password": "", "server": "", "path": "", "portable": False},
    "settings": {},
    "autostart": False,
    "started_at": 0,
}


class HTTPError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


# ---------------------------------------------------------------------------
# runtime file
# ---------------------------------------------------------------------------
def _default_runtime() -> dict[str, Any]:
    return json.loads(json.dumps(DEFAULT_RUNTIME))


def load_runtime() -> dict[str, Any]:
    cfg = _default_runtime()
    if RUNTIME_FILE.exists():
        try:
            raw = json.loads(RUNTIME_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if isinstance(raw, dict):
            cfg.update({k: v for k, v in raw.items() if k in cfg})
            if isinstance(raw.get("mt5"), dict):
                cfg["mt5"].update(
                    {k: v for k, v in raw["mt5"].items() if k in cfg["mt5"]}
                )
            if isinstance(raw.get("settings"), dict):
                cfg["settings"] = {
                    str(k).upper(): str(v)
                    for k, v in raw["settings"].items()
                    if str(k).upper() in ALLOWED_SETTINGS
                }
    return cfg


def save_runtime(cfg: dict[str, Any]) -> None:
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RUNTIME_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, RUNTIME_FILE)


def _env_file() -> dict[str, str]:
    data: dict[str, str] = {}
    path = REPO_ROOT / ".env"
    if not path.exists():
        return data
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return data
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            data[key] = value
    return data


def seed_from_env(cfg: dict[str, Any]) -> bool:
    """Pull the existing host .env into the runtime on first boot."""

    env = _env_file()
    if not env:
        return False
    changed = False
    for field, env_key in MT5_ENV.items():
        if not cfg["mt5"].get(field) and env.get(env_key):
            cfg["mt5"][field] = env[env_key]
            changed = True
    if not cfg["mt5"].get("portable") and env.get("MT5_PORTABLE", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        cfg["mt5"]["portable"] = True
        changed = True
    for key, value in env.items():
        if key in ALLOWED_SETTINGS and key not in cfg["settings"] and value != "":
            cfg["settings"][key] = value
            changed = True
    return changed


CFG = load_runtime()
if seed_from_env(CFG):
    save_runtime(CFG)

_TOKEN = os.environ.get("AGENT_TOKEN", "").strip() or str(CFG.get("token") or "")
if not _TOKEN:
    _TOKEN = secrets.token_urlsafe(24)
if str(CFG.get("token") or "") != _TOKEN:
    CFG["token"] = _TOKEN
    save_runtime(CFG)

BOT_WINE = os.environ.get("BOT_WINE", "").strip()
BOT_PYTHON = os.environ.get("BOT_PYTHON", "").strip()


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------
def _logger() -> logging.Logger:
    log = logging.getLogger("flipper.agent")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(AGENT_LOG, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


LOG = _logger()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return True
    return b"main.py" in cmdline


def bot_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if _pid_alive(pid):
        return pid
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    return None


def bot_running() -> bool:
    return bot_pid() is not None


def _mask_login(login: str) -> str:
    login = str(login or "")
    if len(login) <= 3:
        return login
    return login[:2] + "*" * (len(login) - 4) + login[-2:]


def public_config() -> dict[str, Any]:
    mt5 = CFG.get("mt5") or {}
    return {
        "mt5": {
            "login": _mask_login(mt5.get("login", "")),
            "login_set": bool(mt5.get("login")),
            "server": mt5.get("server", ""),
            "path": mt5.get("path", ""),
            "portable": bool(mt5.get("portable")),
            "password_set": bool(mt5.get("password")),
        },
        "settings": dict(CFG.get("settings") or {}),
        "autostart": bool(CFG.get("autostart")),
        "configured": bool(mt5.get("login") and mt5.get("server") and mt5.get("password")),
    }


def read_state() -> dict[str, Any]:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def trim_state(state: dict[str, Any], history: int = 60, actions: int = 25) -> dict[str, Any]:
    out = dict(state)
    if isinstance(out.get("history"), list):
        out["history"] = out["history"][-history:]
    if isinstance(out.get("actions"), list):
        out["actions"] = out["actions"][-actions:]
    return out


def _bot_env() -> dict[str, str]:
    env = os.environ.copy()
    mt5 = CFG.get("mt5") or {}
    for field, env_key in MT5_ENV.items():
        value = mt5.get(field, "")
        if value:
            env[env_key] = str(value)
    env["MT5_PORTABLE"] = "1" if mt5.get("portable") else "0"
    for key, value in (CFG.get("settings") or {}).items():
        if key in ALLOWED_SETTINGS:
            env[key] = str(value)
    env["DRY_RUN"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("ENGINE", "ofi")
    env.setdefault("LOOP_INTERVAL", "2")
    env.setdefault("LOG_FILE", "logs/flipper.log")
    env.setdefault("STATE_FILE", "state.json")
    return env


def _bot_command(extra: str | None = None) -> list[str]:
    tail = ["main.py"]
    if extra:
        tail.append(extra)
    tail.append("--live")
    if BOT_WINE and BOT_PYTHON:
        return [BOT_WINE, BOT_PYTHON, *tail]
    return [sys.executable, *tail]


def _bot_status() -> dict[str, Any]:
    pid = bot_pid()
    started = int(CFG.get("started_at") or 0)
    return {
        "running": pid is not None,
        "pid": pid,
        "started_at": (
            datetime.fromtimestamp(started, tz=timezone.utc).isoformat(timespec="seconds")
            if started
            else None
        ),
        "uptime_seconds": max(0, int(time.time()) - started) if pid and started else 0,
        "launcher": "wine" if BOT_WINE and BOT_PYTHON else "python",
    }


def _status_payload() -> dict[str, Any]:
    return {
        "ok": True,
        "version": AGENT_VERSION,
        "now": utc_now(),
        "bot": _bot_status(),
        "config": public_config(),
        "state": trim_state(read_state()),
    }


def _tail(path: Path, lines: int) -> str:
    if not path.exists():
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            back = min(size, 96 * 1024)
            handle.seek(size - back)
            data = handle.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-max(1, lines):])


def start_bot() -> dict[str, Any]:
    if bot_running():
        return {"ok": True, "already_running": True, "status": _bot_status()}
    if not public_config()["configured"]:
        raise HTTPError(
            400,
            "MT5 credentials are not configured. Fill login, server and password first.",
        )
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    out = BOT_OUT.open("ab", buffering=0)
    try:
        proc = subprocess.Popen(
            _bot_command(),
            cwd=str(REPO_ROOT),
            env=_bot_env(),
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        out.close()
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    CFG["started_at"] = int(time.time())
    save_runtime(CFG)
    LOG.info("bot started pid=%s", proc.pid)
    return {"ok": True, "pid": proc.pid, "status": _bot_status()}


def stop_bot(timeout: int = 20) -> dict[str, Any]:
    pid = bot_pid()
    if pid is None:
        return {"ok": True, "already_stopped": True, "status": _bot_status()}
    LOG.info("stopping bot pid=%s", pid)
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _pid_alive(pid):
            break
        time.sleep(0.4)
    if _pid_alive(pid):
        LOG.warning("bot pid=%s ignored SIGTERM, killing", pid)
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.5)
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    CFG["started_at"] = 0
    save_runtime(CFG)
    LOG.info("bot stopped")
    return {"ok": True, "status": _bot_status()}


def flatten() -> dict[str, Any]:
    was_running = bot_running()
    if was_running:
        stop_bot()
    proc = subprocess.run(
        _bot_command("--flatten"),
        cwd=str(REPO_ROOT),
        env=_bot_env(),
        capture_output=True,
        text=True,
        timeout=240,
    )
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    LOG.info("flatten returncode=%s output=%s", proc.returncode, output[-600:])
    restarted = False
    if was_running:
        try:
            start_bot()
            restarted = True
        except HTTPError:
            restarted = False
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "output": "\n".join(output.splitlines()[-80:]),
        "restarted": restarted,
        "status": _bot_status(),
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "UltimateFlipperAgent/" + AGENT_VERSION

    # -- plumbing ----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, status: int, obj: Any) -> None:
        body = json.dumps(obj, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _html(self) -> None:
        index = STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPError(500, "mobile panel missing")
        self._send(200, index.read_bytes(), "text/html; charset=utf-8")

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise HTTPError(400, "invalid content length")
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise HTTPError(413, "payload too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise HTTPError(400, "invalid JSON")
        if not isinstance(data, dict):
            raise HTTPError(400, "JSON object required")
        return data

    def _auth(self) -> None:
        header = self.headers.get("Authorization", "")
        if not header.lower().startswith("bearer "):
            raise HTTPError(401, "missing bearer token")
        supplied = header[7:].strip()
        if not secrets.compare_digest(supplied, _TOKEN):
            raise HTTPError(401, "invalid token")

    # -- routes ------------------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(204, b"", "text/plain")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        try:
            if path in ("/", "/m"):
                self._html()
                return
            if path == "/health":
                self._json(
                    200,
                    {"ok": True, "service": "ultimate-flipper-agent", "version": AGENT_VERSION},
                )
                return
            if path == "/api/status":
                self._auth()
                self._json(200, _status_payload())
                return
            if path == "/api/state":
                self._auth()
                self._json(200, {"ok": True, "state": read_state()})
                return
            if path == "/api/config":
                self._auth()
                self._json(200, {"ok": True, **public_config(), "version": AGENT_VERSION})
                return
            if path == "/api/logs":
                self._auth()
                try:
                    lines = max(10, min(int(query.get("lines", ["200"])[0]), 1000))
                except ValueError:
                    lines = 200
                source = query.get("source", ["bot"])[0]
                paths = {"bot": BOT_LOG, "out": BOT_OUT, "agent": AGENT_LOG}
                target = paths.get(source, BOT_LOG)
                self._json(
                    200,
                    {
                        "ok": True,
                        "source": source,
                        "path": str(target),
                        "text": _tail(target, lines),
                    },
                )
                return
            raise HTTPError(404, "not found")
        except HTTPError as exc:
            self._json(exc.status, {"detail": exc.detail})
        except Exception as exc:  # pragma: no cover - safety net
            LOG.exception("GET %s failed", path)
            self._json(500, {"detail": "internal error", "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            data = self._read_json()
            if path == "/api/pair":
                token = str(data.get("token", "")).strip()
                if not secrets.compare_digest(token, _TOKEN):
                    raise HTTPError(401, "invalid token")
                self._json(200, {"ok": True, "version": AGENT_VERSION})
                return

            self._auth()

            if path == "/api/config":
                result = self._update_config(data)
                self._json(200, result)
                return
            if path == "/api/start":
                result = start_bot()
                result["status"] = _bot_status()
                self._json(200, result)
                return
            if path == "/api/stop":
                self._json(200, stop_bot())
                return
            if path == "/api/flatten":
                self._json(200, flatten())
                return
            raise HTTPError(404, "not found")
        except HTTPError as exc:
            self._json(exc.status, {"detail": exc.detail})
        except subprocess.TimeoutExpired:
            self._json(504, {"detail": "flatten timed out"})
        except Exception as exc:  # pragma: no cover - safety net
            LOG.exception("POST %s failed", path)
            self._json(500, {"detail": "internal error", "error": str(exc)})

    def _update_config(self, data: dict[str, Any]) -> dict[str, Any]:
        mt5 = CFG.setdefault("mt5", {})
        incoming = data.get("mt5")
        if incoming is not None:
            if not isinstance(incoming, dict):
                raise HTTPError(400, "mt5 must be an object")
            for field in ("login", "server", "path"):
                value = incoming.get(field)
                if isinstance(value, str) and value.strip():
                    mt5[field] = value.strip()
            if isinstance(incoming.get("password"), str) and incoming["password"]:
                mt5["password"] = incoming["password"]
            if "portable" in incoming:
                mt5["portable"] = bool(incoming["portable"])

        incoming_settings = data.get("settings")
        if incoming_settings is not None:
            if not isinstance(incoming_settings, dict):
                raise HTTPError(400, "settings must be an object")
            rejected: list[str] = []
            cleaned: dict[str, str] = {}
            for key, value in incoming_settings.items():
                name = str(key).upper().strip()
                if name not in ALLOWED_SETTINGS:
                    rejected.append(name)
                    continue
                text = str(value).strip()
                if "\x00" in text or "\n" in text or "\r" in text:
                    raise HTTPError(400, f"invalid value for {name}")
                cleaned[name] = text
            if rejected:
                raise HTTPError(
                    400, "unknown setting(s): " + ", ".join(sorted(rejected))
                )
            CFG.setdefault("settings", {}).update(cleaned)

        if "autostart" in data:
            CFG["autostart"] = bool(data["autostart"])

        save_runtime(CFG)
        was_running = bot_running()
        if was_running:
            stop_bot()
            try:
                start_bot()
            except HTTPError as exc:
                LOG.error("restart after config failed: %s", exc.detail)
        LOG.info("config updated")
        return {"ok": True, "restarted": was_running, **_status_payload()}


# ---------------------------------------------------------------------------
# boot
# ---------------------------------------------------------------------------
def _banner(host: str, port: int) -> None:
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    LOG.info("Ultimate Flipper agent %s ready", AGENT_VERSION)
    LOG.info("panel: http://%s:%s/m", shown, port)
    LOG.info("pairing token: %s", _TOKEN)
    try:
        path = AGENT_DIR / "pairing.txt"
        path.write_text(
            f"token={_TOKEN}\npanel=http://{shown}:{port}/m\n",
            encoding="utf-8",
        )
        os.chmod(path, 0o600)
    except OSError:
        pass


def main() -> None:
    host = os.environ.get("AGENT_HOST", "0.0.0.0")
    port = int(os.environ.get("AGENT_PORT", "8080"))
    _banner(host, port)
    if CFG.get("autostart") and public_config()["configured"] and not bot_running():
        try:
            start_bot()
        except Exception as exc:  # pragma: no cover - boot only
            LOG.error("autostart failed: %s", exc)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
