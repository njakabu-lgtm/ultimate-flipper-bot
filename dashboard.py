"""Streamlit control room for the Ultimate Flipper.

The dashboard is a read-only view of ``state.json`` plus a dispatch panel that
triggers the GitHub Actions workflow.  MT5 credentials entered in the UI are
sent as workflow inputs (which GitHub exposes in run metadata), so repository
secrets are the recommended path for anything other than a demo account.
"""

from __future__ import annotations

import base64
import html
import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pathlib import Path
from string import Template
from textwrap import dedent
from typing import Any
from urllib.parse import quote

import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from core.github_api import GitHubClient, GitHubConfig, GitHubError
from core.indicators import rsi_series

APP_DIR = Path(__file__).resolve().parent


def asset_mime(path_value: str) -> str:
    suffix = Path(path_value).suffix.lower().lstrip(".")
    return {
        "svg": "image/svg+xml",
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }.get(suffix, "application/octet-stream")


def asset_uri(path_value: str, mime: str | None = None) -> str:
    if not path_value:
        return ""
    path = Path(path_value)
    if not path.is_absolute():
        path = APP_DIR / path
    try:
        payload = path.read_bytes()
    except OSError:
        return ""
    mime = mime or asset_mime(path_value)
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime};base64,{encoded}"


BACKGROUND_URI = asset_uri("assets/ai-trading-bot.jpg", "image/jpeg")
BACKGROUND_CSS = (
    "linear-gradient(180deg, rgba(4, 8, 12, 0.88), rgba(4, 8, 12, 0.97)), "
    f'url("{BACKGROUND_URI}") center / cover no-repeat fixed'
    if BACKGROUND_URI
    else (
        "radial-gradient(1100px 600px at 8% -10%, rgba(74, 222, 128, 0.08), transparent 60%), "
        "radial-gradient(900px 500px at 100% 0%, rgba(96, 165, 250, 0.08), transparent 55%), "
        "#080b10"
    )
)

st.set_page_config(
    page_title="Ultimate Flipper | AI Trading Control Room",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#4ade80"
RED = "#f87171"
AMBER = "#fbbf24"
BLUE = "#60a5fa"
MUTED = "#94a3b8"
BORDER = "#1f2937"

CSS = Template(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: $BACKGROUND_CSS;
    background-color: #070b10;
    color: #e2e8f0;
}
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}
h1, h2, h3 {
    letter-spacing: -0.02em;
}
a {
    color: $ACCENT;
}
.hero {
    border: 1px solid rgba(74, 222, 128, 0.16);
    background: linear-gradient(135deg, rgba(10, 17, 25, 0.86), rgba(7, 12, 18, 0.94));
    backdrop-filter: blur(18px);
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.38);
    border-radius: 20px;
    padding: 28px 30px;
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
}
.hero:after {
    content: "";
    position: absolute;
    inset: 0;
    background:
        radial-gradient(700px 220px at 95% 0%, rgba(74, 222, 128, 0.14), transparent 70%),
        radial-gradient(500px 200px at 0% 100%, rgba(96, 165, 250, 0.10), transparent 70%);
    pointer-events: none;
}
.hero-top {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 24px;
    flex-wrap: wrap;
}
.brand-lockup {
    display: flex;
    align-items: center;
    gap: 18px;
    min-width: 0;
}
.brand-logo {
    width: 78px;
    height: 78px;
    border-radius: 20px;
    box-shadow: 0 0 34px rgba(74, 222, 128, 0.18);
    flex: 0 0 auto;
}
.brand-fallback {
    display: grid;
    place-items: center;
    background: linear-gradient(135deg, rgba(74, 222, 128, 0.24), rgba(96, 165, 250, 0.18));
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.hero h1 {
    margin: 0;
    font-size: 2.35rem;
    line-height: 1.08;
    color: #f8fafc;
}
.hero p {
    margin: 9px 0 0 0;
    color: $MUTED;
    font-size: 0.98rem;
    max-width: 760px;
}
.eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: $ACCENT;
    margin-bottom: 8px;
}
.contact-strip {
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    gap: 8px;
    align-items: flex-end;
}
.contact-btn {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 9px 13px;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(15, 23, 42, 0.62);
    color: #e2e8f0;
    text-decoration: none;
    font-size: 0.82rem;
    font-weight: 500;
    transition: border-color 140ms ease, background 140ms ease;
}
.contact-btn:hover {
    border-color: rgba(74, 222, 128, 0.42);
    background: rgba(15, 23, 42, 0.88);
    color: #f8fafc;
}
.contact-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex: 0 0 auto;
}
.contact-dot.tg { background: #38bdf8; box-shadow: 0 0 10px rgba(56, 189, 248, 0.65); }
.contact-dot.wa { background: $ACCENT; box-shadow: 0 0 10px rgba(74, 222, 128, 0.65); }
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
}
.pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.04em;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid $BORDER;
    background: rgba(15, 23, 42, 0.78);
    color: #cbd5e1;
}
.pill.green { color: $ACCENT; border-color: rgba(74, 222, 128, 0.35); }
.pill.red { color: $RED; border-color: rgba(248, 113, 113, 0.35); }
.pill.amber { color: $AMBER; border-color: rgba(251, 191, 36, 0.35); }
.pill.blue { color: $BLUE; border-color: rgba(96, 165, 250, 0.35); }
[data-testid="stMetric"] {
    background: linear-gradient(180deg, rgba(14, 21, 30, 0.82), rgba(8, 13, 19, 0.88));
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 14px;
    padding: 14px 16px;
    backdrop-filter: blur(12px);
}
[data-testid="stMetricLabel"] {
    color: $MUTED;
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
}
.section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: $MUTED;
    margin: 22px 0 8px 0;
}
.card {
    border: 1px solid rgba(148, 163, 184, 0.13);
    background: linear-gradient(180deg, rgba(14, 21, 30, 0.80), rgba(8, 13, 19, 0.86));
    border-radius: 14px;
    padding: 16px 18px;
    backdrop-filter: blur(12px);
}
.basket-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 8px;
}
.basket-title {
    font-weight: 600;
    color: #f8fafc;
    font-size: 1.02rem;
}
.basket-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: $MUTED;
}
.note {
    color: $MUTED;
    font-size: 0.86rem;
}
.small-mono {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: $MUTED;
}
[data-testid="stSidebar"] {
    background: rgba(6, 10, 15, 0.92);
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(148, 163, 184, 0.08);
}
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    margin-bottom: 12px;
}
.sidebar-logo {
    width: 46px;
    height: 46px;
    border-radius: 13px;
    flex: 0 0 auto;
}
.sidebar-title {
    color: #f8fafc;
    font-size: 1.08rem;
    font-weight: 600;
    line-height: 1.15;
}
.sidebar-contacts {
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.sidebar-contacts .contact-btn {
    justify-content: flex-start;
}
.verify-card {
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-left: 3px solid $MUTED;
    background: linear-gradient(180deg, rgba(14, 21, 30, 0.82), rgba(8, 13, 19, 0.88));
    border-radius: 14px;
    padding: 18px 20px;
    backdrop-filter: blur(12px);
}
.verify-card.ok { border-left-color: $ACCENT; }
.verify-card.error { border-left-color: $RED; }
.verify-card.pending { border-left-color: $AMBER; }
.verify-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
}
.verify-title {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    color: #f8fafc;
    font-weight: 600;
    font-size: 1.02rem;
}
.verify-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: $MUTED;
    display: inline-block;
}
.verify-card.ok .verify-dot { background: $ACCENT; box-shadow: 0 0 12px rgba(74, 222, 128, 0.75); }
.verify-card.error .verify-dot { background: $RED; box-shadow: 0 0 12px rgba(248, 113, 113, 0.75); }
.verify-card.pending .verify-dot { background: $AMBER; box-shadow: 0 0 12px rgba(251, 191, 36, 0.65); }
.verify-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-top: 16px;
}
.verify-item {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 10px 12px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.46);
    border: 1px solid rgba(148, 163, 184, 0.08);
}
.verify-item .label {
    color: $MUTED;
    font-size: 0.68rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.10em;
    text-transform: uppercase;
}
.verify-item .value {
    color: #f1f5f9;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    word-break: break-word;
}
.verify-warning {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid rgba(251, 191, 36, 0.22);
    background: rgba(251, 191, 36, 0.07);
    color: #fde68a;
    font-size: 0.84rem;
}
.verify-error {
    margin-top: 12px;
    padding: 11px 13px;
    border-radius: 10px;
    border: 1px solid rgba(248, 113, 113, 0.24);
    background: rgba(248, 113, 113, 0.08);
    color: #fecaca;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.80rem;
    white-space: pre-wrap;
    word-break: break-word;
}
.footer {
    margin-top: 34px;
    padding-top: 18px;
    border-top: 1px solid rgba(148, 163, 184, 0.10);
    color: $MUTED;
    font-size: 0.78rem;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
}
div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 10px;
    border: 1px solid rgba(74, 222, 128, 0.32);
    background: linear-gradient(135deg, rgba(74, 222, 128, 0.18), rgba(34, 197, 94, 0.08));
    color: #ecfdf5;
    font-weight: 600;
}
div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    border-color: rgba(74, 222, 128, 0.65);
    background: linear-gradient(135deg, rgba(74, 222, 128, 0.28), rgba(34, 197, 94, 0.14));
    color: #ffffff;
}
@media (max-width: 720px) {
    .hero { padding: 22px 20px; }
    .hero h1 { font-size: 1.85rem; }
    .brand-logo { width: 62px; height: 62px; }
    .contact-strip { align-items: stretch; width: 100%; }
    .contact-btn { justify-content: center; }
}
</style>
"""
).safe_substitute(
    BACKGROUND_CSS=BACKGROUND_CSS,
    ACCENT=ACCENT,
    RED=RED,
    AMBER=AMBER,
    BLUE=BLUE,
    MUTED=MUTED,
    BORDER=BORDER,
)
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def to_plain(value: Any) -> Any:
    if hasattr(value, "items"):
        return {key: to_plain(item) for key, item in value.items()}
    return value


def secret_section(name: str) -> dict:
    try:
        section = st.secrets[name]
    except Exception:
        return {}
    plain = to_plain(section)
    return plain if isinstance(plain, dict) else {}


def parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


try:
    NAIROBI = ZoneInfo("Africa/Nairobi")
except ZoneInfoNotFoundError:  # pragma: no cover - tzdata fallback
    NAIROBI = timezone(timedelta(hours=3), name="EAT")


def to_nairobi(value: Any) -> datetime | None:
    moment = parse_time(value)
    return moment.astimezone(NAIROBI) if moment else None


def format_time(value: Any) -> str:
    moment = to_nairobi(value)
    if moment is None:
        return str(value) if value else "never"
    return moment.strftime("%Y-%m-%d %H:%M:%S EAT")


def age_minutes(value: Any) -> float | None:
    moment = parse_time(value)
    if moment is None:
        return None
    return (datetime.now(timezone.utc) - moment).total_seconds() / 60.0


def money(value: Any, currency: str = "USD") -> str:
    try:
        return f"{float(value):,.2f} {currency}"
    except (TypeError, ValueError):
        return "-"


def number(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def status_pills(state: dict) -> str:
    mode = str(state.get("mode") or "unknown")
    last_run = state.get("last_run") or {}
    daily = state.get("daily") or {}
    updated_age = age_minutes(state.get("updated_at"))

    if daily.get("halted"):
        mode_class, mode_text = "red", "HALTED"
    elif mode == "live":
        mode_class, mode_text = "green", "LIVE"
    elif mode == "dry_run":
        mode_class, mode_text = "blue", "DRY RUN"
    elif mode == "simulate":
        mode_class, mode_text = "amber", "SIMULATE"
    elif mode == "check":
        mode_class, mode_text = "amber", "CHECK"
    else:
        mode_class, mode_text = "", mode.upper()

    run_status = str(last_run.get("status") or "never").upper()
    run_kind = str(last_run.get("kind") or "trade").lower()
    run_label = "CHECK" if run_kind == "check" else "RUN"
    run_class = "green" if run_status == "OK" else "red" if run_status == "ERROR" else "amber"

    stale_class = "red" if updated_age is not None and updated_age > 30 else "green"
    stale_text = (
        f"STALE {updated_age:.0f}m"
        if updated_age is not None and updated_age > 30
        else "FRESH"
    )

    pills = [
        f'<span class="pill {mode_class}">{esc(mode_text)}</span>',
        f'<span class="pill {run_class}">{run_label} {esc(run_status)}</span>',
        f'<span class="pill {stale_class}">{esc(stale_text)}</span>',
    ]
    if daily.get("halted"):
        pills.append(
            f'<span class="pill red">DRAWDOWN {number(daily.get("drawdown_pct"))}%</span>'
        )
    return '<div class="pill-row">' + "".join(pills) + "</div>"


@st.cache_data(ttl=10, show_spinner=False)
def fetch_state(
    token: str, owner: str, repo: str, workflow: str, ref: str
) -> tuple[dict | None, str | None]:
    try:
        client = GitHubClient(
            GitHubConfig(
                token=token,
                owner=owner,
                repo=repo,
                workflow=workflow,
                ref=ref,
            )
        )
        return client.get_state(), None
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        return None, str(exc)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_runs(
    token: str, owner: str, repo: str, workflow: str, ref: str, limit: int = 10
) -> tuple[list[dict], str | None]:
    try:
        client = GitHubClient(
            GitHubConfig(
                token=token,
                owner=owner,
                repo=repo,
                workflow=workflow,
                ref=ref,
            )
        )
        return client.list_runs(limit=limit), None
    except Exception as exc:  # noqa: BLE001
        return [], str(exc)


def auth_gate() -> Any:
    dev_bypass = os.getenv("FLIPPER_DEV_NO_AUTH", "").lower() in {
        "1",
        "true",
        "yes",
    }
    auth = secret_section("auth")

    if dev_bypass:
        st.sidebar.error("Auth bypass active. Development only.")
        return None

    if not auth:
        st.markdown(
            """
            <div class="card">
              <div class="eyebrow">Setup required</div>
              <h2 style="margin-top:0;color:#f8fafc;">Lock the control room</h2>
              <p class="note">
                No <code>[auth]</code> section found in Streamlit secrets. Generate a
                master password and write the secrets file before deploying.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code(
            "python scripts/generate_auth.py --write\n"
            "streamlit run dashboard.py",
            language="bash",
        )
        st.caption(
            "The generated file goes to .streamlit/secrets.toml. Add the [github] "
            "section with a fine-grained PAT that can read contents and dispatch workflows."
        )
        st.stop()

    cookie = auth.get("cookie") or {}
    credentials = auth.get("credentials")
    if not credentials and auth.get("usernames"):
        credentials = {"usernames": auth.get("usernames")}

    if not credentials or not cookie.get("name") or not cookie.get("key"):
        st.error(
            "Auth secrets are incomplete. Need credentials.usernames plus "
            "cookie.name, cookie.key and cookie.expiry_days."
        )
        st.stop()

    try:
        import streamlit_authenticator as stauth
    except ImportError:
        st.error("streamlit-authenticator is not installed. Run pip install -r requirements.txt")
        st.stop()

    try:
        authenticator = stauth.Authenticate(
            credentials,
            str(cookie["name"]),
            str(cookie["key"]),
            int(cookie.get("expiry_days", 1)),
        )
    except TypeError:
        authenticator = stauth.Authenticate(
            auth,
            str(cookie["name"]),
            str(cookie["key"]),
            int(cookie.get("expiry_days", 1)),
        )

    try:
        authenticator.login(location="main")
    except TypeError:
        authenticator.login()

    status = st.session_state.get("authentication_status")
    if status is False:
        st.error("Incorrect username or password.")
        st.stop()
    if status is None:
        st.info("Enter the master password to open the control room.")
        st.stop()

    name = st.session_state.get("name") or st.session_state.get("username") or "operator"
    st.sidebar.caption(f"Signed in as {name}")
    try:
        authenticator.logout(location="sidebar")
    except TypeError:
        authenticator.logout("Logout", "sidebar")
    return authenticator


# ----------------------------------------------------------------------
# Auth and GitHub configuration
# ----------------------------------------------------------------------
auth_gate()

github = secret_section("github")
try:
    github_config = GitHubConfig.from_mapping(github)
except ValueError as exc:
    st.error(str(exc))
    st.markdown(
        """
        <div class="card">
          <div class="eyebrow">GitHub secrets</div>
          <p class="note">
            Add a <code>[github]</code> section to Streamlit secrets:
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(
        '[github]\n'
        'token = "github_pat_..."\n'
        'owner = "your-name"\n'
        'repo = "ultimate-flipper-bot"\n'
        'workflow = "mt5_bot.yml"\n'
        'ref = "main"\n',
        language="toml",
    )
    st.stop()

github_client = GitHubClient(github_config)

# ----------------------------------------------------------------------
# Branding and public contact links
# ----------------------------------------------------------------------
branding = secret_section("branding")
company_name = str(branding.get("company_name") or "Ultimate Flipper").strip()
company_name = company_name or "Ultimate Flipper"
tagline = str(
    branding.get("tagline") or "AI-assisted MT5 execution"
).strip()
whatsapp_number = str(
    branding.get("whatsapp_number") or "+254727971091"
).strip()
raw_telegram = str(branding.get("telegram_url") or "").strip()
telegram_url = (
    raw_telegram
    if raw_telegram.startswith(("https://", "http://"))
    else ""
)
logo_path = str(branding.get("logo_path") or "assets/logo.svg")
logo_uri = asset_uri(logo_path)
logo_html = (
    f'<img class="brand-logo" src="{logo_uri}" alt="{esc(company_name)} logo" />'
    if logo_uri
    else '<div class="brand-logo brand-fallback">UF</div>'
)
sidebar_logo_html = (
    f'<img class="sidebar-logo" src="{logo_uri}" alt="" />'
    if logo_uri
    else '<div class="sidebar-logo brand-fallback">UF</div>'
)

whatsapp_digits = "".join(character for character in whatsapp_number if character.isdigit())
whatsapp_url = ""
if whatsapp_digits:
    whatsapp_message = quote(
        f"Hello {company_name}, I want to know more about the AI trading bot."
    )
    whatsapp_url = f"https://wa.me/{whatsapp_digits}?text={whatsapp_message}"

contact_buttons: list[str] = []
if telegram_url:
    contact_buttons.append(
        f'<a class="contact-btn" href="{esc(telegram_url)}" target="_blank" '
        f'rel="noopener"><span class="contact-dot tg"></span>Telegram group</a>'
    )
if whatsapp_url:
    contact_buttons.append(
        f'<a class="contact-btn" href="{esc(whatsapp_url)}" target="_blank" '
        f'rel="noopener"><span class="contact-dot wa"></span>'
        f"WhatsApp {esc(whatsapp_number)}</a>"
    )
contacts_html = (
    '<div class="contact-strip">' + "".join(contact_buttons) + "</div>"
    if contact_buttons
    else ""
)

state, state_error = fetch_state(
    github_config.token,
    github_config.owner,
    github_config.repo,
    github_config.workflow,
    github_config.ref,
)
runs, runs_error = fetch_runs(
    github_config.token,
    github_config.owner,
    github_config.repo,
    github_config.workflow,
    github_config.ref,
)

if state is None:
    state = {}

account = state.get("account") or {}
daily = state.get("daily") or {}
baskets = state.get("baskets") or []
symbols_state = state.get("symbols") or {}
config = state.get("config") or {}
last_run = state.get("last_run") or {}
history = state.get("history") or []
currency = account.get("currency") or "USD"


# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
st.sidebar.markdown(
    f'<div class="sidebar-brand">{sidebar_logo_html}'
    f'<div><div class="eyebrow">{esc(company_name)}</div>'
    f'<div class="sidebar-title">Control room</div></div></div>',
    unsafe_allow_html=True,
)

if st.sidebar.button("Refresh state", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown(
    f'<div class="small-mono">State updated: {esc(format_time(state.get("updated_at")))}</div>',
    unsafe_allow_html=True,
)
if runs:
    latest = runs[0]
    latest_url = github_client.run_url(latest)
    st.sidebar.markdown(
        f'<div class="small-mono">Latest run: '
        f'{esc(latest.get("status"))} / {esc(latest.get("conclusion") or "-")}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(f"[Open latest run]({latest_url})")
elif runs_error:
    st.sidebar.caption(f"Run history unavailable: {runs_error}")

st.sidebar.divider()
st.sidebar.markdown('<div class="eyebrow">Dispatch</div>', unsafe_allow_html=True)

credential_source = st.sidebar.radio(
    "Credential source",
    ["Repository secrets (recommended)", "Enter credentials"],
    index=0,
)
enter_credentials = credential_source == "Enter credentials"

if enter_credentials:
    st.sidebar.warning(
        "Workflow inputs are visible in GitHub run metadata. Use a demo account "
        "or switch to repository secrets for a funded account."
    )

with st.sidebar.form("dispatch_form", clear_on_submit=False):
    if enter_credentials:
        login = st.text_input("MT5 login", key="dispatch_login")
        password = st.text_input("MT5 password", type="password", key="dispatch_password")
        server = st.text_input("MT5 server", key="dispatch_server")
    else:
        login = password = server = ""

    symbols_input = st.text_input(
        "Symbols",
        value=",".join(config.get("symbols") or ["BITCOIN"]),
    )
    dry_run = st.toggle("Dry run", value=False)
    action_columns = st.columns(2)
    submitted = action_columns[0].form_submit_button(
        "Run bot", use_container_width=True
    )
    verify = action_columns[1].form_submit_button(
        "Verify login", use_container_width=True
    )

st.sidebar.caption(
    "Verify login is read-only: it checks the MT5 login, terminal permissions, "
    "symbols and market data without placing an order."
)

if submitted or verify:
    action = "check" if verify else "trade"
    inputs: dict[str, str] = {
        "symbols": symbols_input.strip() or "BITCOIN",
        "dry_run": "true" if (dry_run or verify) else "false",
        "action": action,
    }
    credentials_missing = (
        enter_credentials
        and (not login.strip() or not password or not server.strip())
    )
    if credentials_missing:
        st.sidebar.error("Login, password and server are required.")
    else:
        if enter_credentials:
            inputs["mt5_login"] = login.strip()
            inputs["mt5_password"] = password
            inputs["mt5_server"] = server.strip()

        try:
            github_client.dispatch(inputs)
            st.session_state["dispatch_notice"] = (
                "Login verification dispatched. Wait for the Windows run, "
                "then press Refresh state."
                if action == "check"
                else "Trading workflow dispatched."
            )
            st.session_state["last_dispatch"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            st.session_state["last_dispatch_kind"] = action
            st.cache_data.clear()
            time.sleep(1.0)
            st.rerun()
        except GitHubError as exc:
            st.sidebar.error(f"Dispatch failed: {exc}")
        except requests.RequestException as exc:
            st.sidebar.error(f"Network error: {exc}")

dispatch_notice = st.session_state.pop("dispatch_notice", "")
if dispatch_notice:
    st.sidebar.success(dispatch_notice)

st.sidebar.divider()
st.sidebar.markdown(
    f"[Workflow page]({github_config.workflow_url})  \n"
    f"[Repository](https://github.com/{github_config.repo_slug})"
)
if st.session_state.get("last_dispatch"):
    last_kind = st.session_state.get("last_dispatch_kind") or "run"
    st.sidebar.caption(
        f"Last dispatch ({last_kind}): {st.session_state['last_dispatch']}"
    )

if contacts_html:
    st.sidebar.divider()
    st.sidebar.markdown('<div class="eyebrow">Contact</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="sidebar-contacts">' + "".join(contact_buttons) + "</div>",
        unsafe_allow_html=True,
    )

st.sidebar.divider()
st.sidebar.markdown('<div class="eyebrow">Config</div>', unsafe_allow_html=True)
st.sidebar.caption(
    f"Symbols: {', '.join(config.get('symbols') or ['BITCOIN'])}  \n"
    f"Timeframes: {', '.join(config.get('timeframes') or [config.get('timeframe', 'M15')])}  \n"
    f"Chart: {config.get('timeframe', 'M15')}  \n"
    f"Entry mode: {config.get('entry_mode', 'signal')}  \n"
    f"RSI preset: {'per-timeframe' if config.get('rsi_profile') else 'global'}  \n"
    f"Reversal confirm: {config.get('confirm_reversal', False)}  \n"
    f"Trend filter: {config.get('trend_timeframe') or 'off'}  \n"
    f"Base lot: {config.get('base_lot', '-')}  \n"
    f"Max levels: {config.get('max_levels', '-')}  \n"
    f"Sizing: engine-sized by risk  \n"
    f"Max bursts/day: {config.get('max_bursts_per_day', 0) or 'off'}  \n"
    f"Signal risk: {config.get('signal_risk_percent', '-')}%  \n"
    f"Spread cap: {config.get('max_spread_points') or 'off'} pts  \n"
    f"Deviation: {config.get('deviation', '-')} pts  \n"
    f"Drawdown limit: {config.get('max_daily_drawdown', '-')}%"
)


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown(
    dedent(
        f"""
    <div class="hero">
      <div class="hero-top">
        <div class="brand-lockup">
          {logo_html}
          <div>
            <div class="eyebrow">AI trading operations / MT5 automation</div>
            <h1>{esc(company_name)}</h1>
            <p>
              {esc(tagline)}. Multi-timeframe RSI entries, ATR-spaced grid adds, adaptive
              independent baskets, each with its own take profit, and a daily
              drawdown circuit breaker.
            </p>
          </div>
        </div>
        {contacts_html}
      </div>
      {status_pills(state)}
    </div>
    """
    ),
    unsafe_allow_html=True,
)

if state_error:
    st.error(f"Could not read state.json: {state_error}")
if last_run.get("status") == "error":
    run_kind = str(last_run.get("kind") or "trade")
    st.error(f"Last {run_kind} run failed: {last_run.get('error')}")
if daily.get("halted"):
    st.warning(
        f"Circuit breaker active: {daily.get('halt_reason') or 'trading halted'} "
        f"on {daily.get('date') or 'today'}."
    )
if not state:
    st.info("No state yet. Dispatch the workflow to create state.json.")
    st.stop()

if last_run.get("status") == "partial":
    errors = last_run.get("errors") or []
    if errors:
        st.warning("Partial run: " + "; ".join(str(item) for item in errors))


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
equity = account.get("equity")
balance = account.get("balance")
profit = account.get("profit")
drawdown = daily.get("drawdown_pct")
limit = config.get("max_daily_drawdown", 30)
levels = sum(int(basket.get("levels") or 0) for basket in baskets)
volume = sum(float(basket.get("volume") or 0) for basket in baskets)

columns = st.columns(6)
columns[0].metric("Equity", money(equity, currency))
columns[1].metric("Balance", money(balance, currency))
columns[2].metric(
    "Floating P/L",
    money(profit, currency),
    delta=f"{number(profit)} {currency}",
    delta_color="normal" if (profit or 0) >= 0 else "inverse",
)
columns[3].metric(
    "Daily drawdown",
    f"{number(drawdown)}%",
    delta=f"limit {number(limit, 0)}%",
    delta_color="off",
)
columns[4].metric("Active baskets", str(len(baskets)))
columns[5].metric("Open volume", f"{number(volume, 2)} lots / {levels} levels")

stale_age = age_minutes(state.get("updated_at"))
if stale_age is not None and stale_age > 30:
    st.caption(
        f"State has not changed in {stale_age:.0f} minutes. Check the schedule, "
        "the workflow run, or the MT5 login."
    )


# ----------------------------------------------------------------------
# MT5 connection verification
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">MT5 connection</div>', unsafe_allow_html=True)
check = state.get("check") or {}
if not isinstance(check, dict):
    check = {}
check_status = str(check.get("status") or "").lower()
check_account = check.get("account") or {}
check_terminal = check.get("terminal") or {}
check_symbols = check.get("symbols") or {}
if not isinstance(check_account, dict):
    check_account = {}
if not isinstance(check_terminal, dict):
    check_terminal = {}
if not isinstance(check_symbols, dict):
    check_symbols = {}
check_error = str(check.get("error") or "").strip()
check_errors = check.get("errors") or []
if not isinstance(check_errors, list):
    check_errors = []
checked_at = check.get("checked_at")
checked_age = age_minutes(checked_at)
checked_age_text = (
    f"{checked_age:.0f}m ago" if checked_age is not None else "never"
)
check_currency = check_account.get("currency") or currency

if check_status in ("ok", "warning"):
    trade_allowed = bool(check_terminal.get("trade_allowed"))
    tradeapi_disabled = bool(check_terminal.get("tradeapi_disabled"))
    connected = bool(check_terminal.get("connected"))
    warnings: list[str] = []
    for item in check_errors:
        if isinstance(item, dict):
            warnings.append(
                f"{item.get('symbol') or 'symbol'}: {item.get('error') or 'failed'}"
            )
        else:
            warnings.append(str(item))
    if not connected:
        warnings.append(
            "The terminal reported a disconnected session. Re-run the check and "
            "confirm the MT5 terminal is online."
        )
    if not trade_allowed:
        warnings.append(
            "Login works, but AutoTrading is off in the terminal. Orders will be "
            "blocked until AutoTrading is enabled."
        )
    if tradeapi_disabled:
        warnings.append(
            "The broker has disabled the trading API for this account. The bot "
            "can read data but cannot place orders."
        )
    symbol_chips = []
    for symbol_name, payload in check_symbols.items():
        if not isinstance(payload, dict):
            continue
        if payload.get("error"):
            symbol_chips.append(
                f'<span class="pill">{esc(symbol_name)} · unavailable</span>'
            )
            continue
        signal_payload = payload.get("signal") or {}
        tick = payload.get("tick") or {}
        if not isinstance(signal_payload, dict):
            signal_payload = {}
        if not isinstance(tick, dict):
            tick = {}
        signal = signal_payload.get("direction") or "NEUTRAL"
        spread_points = tick.get("spread_points")
        spread_text = (
            f"{number(spread_points, 0)} pts"
            if spread_points is not None
            else "spread n/a"
        )
        symbol_chips.append(
            f'<span class="pill">{esc(symbol_name)} · {esc(signal)} · '
            f"{spread_text}</span>"
        )
    symbol_html = (
        '<div class="pill-row">' + "".join(symbol_chips) + "</div>"
        if symbol_chips
        else ""
    )
    warnings_html = "".join(
        f'<div class="verify-warning">{esc(warning)}</div>'
        for warning in warnings
    )
    verify_title = "Login verified" if not warnings else "Login verified · review warnings"
    st.markdown(
        dedent(
            f"""
        <div class="verify-card ok">
          <div class="verify-head">
            <div class="verify-title"><span class="verify-dot"></span>{esc(verify_title)}</div>
            <div class="small-mono">checked {esc(checked_age_text)}</div>
          </div>
          <div class="verify-grid">
            <div class="verify-item"><span class="label">Account</span>
              <span class="value">{esc(check_account.get("login") or "-")}</span></div>
            <div class="verify-item"><span class="label">Server</span>
              <span class="value">{esc(check_account.get("server") or "-")}</span></div>
            <div class="verify-item"><span class="label">Balance</span>
              <span class="value">{money(check_account.get("balance"), check_currency)}</span></div>
            <div class="verify-item"><span class="label">Equity</span>
              <span class="value">{money(check_account.get("equity"), check_currency)}</span></div>
            <div class="verify-item"><span class="label">Leverage</span>
              <span class="value">1:{esc(check_account.get("leverage") or "-")}</span></div>
            <div class="verify-item"><span class="label">Margin mode</span>
              <span class="value">{esc(check_account.get("margin_mode_name") or "-")}</span></div>
            <div class="verify-item"><span class="label">Terminal build</span>
              <span class="value">{esc(check_terminal.get("build") or "-")}</span></div>
          </div>
          {symbol_html}
          {warnings_html}
        </div>
        """
        ),
        unsafe_allow_html=True,
    )
elif check_status == "error":
    st.markdown(
        dedent(
            f"""
        <div class="verify-card error">
          <div class="verify-head">
            <div class="verify-title"><span class="verify-dot"></span>Login check failed</div>
            <div class="small-mono">checked {esc(checked_age_text)}</div>
          </div>
          <div class="verify-error">{esc(check_error or "Unknown connection error")}</div>
          <p class="note" style="margin-bottom:0;">
            Fix the credentials or terminal settings in the sidebar, then press
            Verify login again.
          </p>
        </div>
        """
        ),
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        dedent(
            """
        <div class="verify-card pending">
          <div class="verify-head">
            <div class="verify-title"><span class="verify-dot"></span>Not verified yet</div>
            <div class="small-mono">read-only check</div>
          </div>
          <p class="note" style="margin-bottom:0;">
            Enter MT5 credentials in the sidebar and press Verify login. The check
            runs on the Windows runner, logs into MT5, validates the terminal,
            symbols and market data, and writes the result back here. It does not
            place an order.
          </p>
        </div>
        """
        ),
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Equity curve
# ----------------------------------------------------------------------
if history:
    points = [item for item in history if item.get("equity") is not None]
    if points:
        times = [to_nairobi(item.get("time")) for item in points]
        equities = [float(item.get("equity") or 0) for item in points]
        balances = [float(item.get("balance") or 0) for item in points]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=times,
                y=equities,
                mode="lines",
                name="Equity",
                line={"color": ACCENT, "width": 2},
                fill="tozeroy",
                fillcolor="rgba(74, 222, 128, 0.08)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=balances,
                mode="lines",
                name="Balance",
                line={"color": BLUE, "width": 1.4, "dash": "dot"},
            )
        )
        fig.update_layout(
            template="plotly_dark",
            height=280,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend={"orientation": "h", "y": 1.12, "x": 0},
            xaxis={"showgrid": False},
            yaxis={"gridcolor": "rgba(148, 163, 184, 0.12)"},
        )
        st.markdown('<div class="section-title">Equity curve</div>', unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ----------------------------------------------------------------------
# Price chart
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">Market</div>', unsafe_allow_html=True)

if not symbols_state:
    st.info("No symbol data in state.json yet.")
else:
    symbol_names = list(symbols_state.keys())
    selected = symbol_names[0]
    if len(symbol_names) > 1:
        selected = st.selectbox("Symbol", symbol_names, index=0)

    payload = symbols_state.get(selected) or {}
    chart = payload.get("chart") or []
    basket = payload.get("basket")

    if payload.get("error"):
        st.error(f"{selected}: {payload['error']}")

    chart_tf = payload.get("chart_timeframe") or config.get("timeframe", "M15")

    # Mirror the bot's RSI resolution so the chart grid matches the signal.
    chart_rsi_period = int(config.get("rsi_period") or 7)
    chart_oversold = float(config.get("rsi_oversold") or 30)
    chart_overbought = float(config.get("rsi_overbought") or 70)
    for entry in str(config.get("rsi_profile") or "").split(","):
        parts = [part.strip() for part in entry.split(":")]
        if len(parts) == 4 and parts[0].upper() == str(chart_tf).upper():
            try:
                chart_rsi_period = int(parts[1])
                chart_oversold = float(parts[2])
                chart_overbought = float(parts[3])
            except ValueError:
                pass
            break
    for entry in str(config.get("rsi_symbol_levels") or "").split(","):
        parts = [part.strip() for part in entry.split(":")]
        if not parts or parts[0].upper() != str(selected).upper():
            continue
        try:
            if len(parts) == 3:
                chart_oversold = float(parts[1])
                chart_overbought = float(parts[2])
            elif len(parts) == 4:
                chart_rsi_period = int(parts[1])
                chart_oversold = float(parts[2])
                chart_overbought = float(parts[3])
        except ValueError:
            pass
        break

    timeframe_payload = payload.get("timeframes") or {}
    if timeframe_payload:
        st.markdown(
            f'<div class="eyebrow">Timeframe scan · chart {esc(chart_tf)}</div>',
            unsafe_allow_html=True,
        )
        configured_frames = config.get("timeframes") or list(
            timeframe_payload.keys()
        )
        rows = []
        for frame in configured_frames:
            candidate = timeframe_payload.get(frame)
            if not candidate:
                continue
            rows.append(
                {
                    "TF": frame,
                    "Signal": candidate.get("direction") or "—",
                    "RSI": (
                        round(float(candidate["rsi"]), 2)
                        if candidate.get("rsi") is not None
                        else None
                    ),
                    "Trend": candidate.get("trend_timeframe") or "off",
                    "Reason": candidate.get("reason") or "",
                }
            )
        st.dataframe(rows, hide_index=True, use_container_width=True)

    if chart:
        times = [
            datetime.fromtimestamp(int(candle["time"]), tz=timezone.utc).astimezone(
                NAIROBI
            )
            for candle in chart
            if candle.get("time")
        ]
        closes = [float(candle.get("close") or 0) for candle in chart]
        rsi_values = rsi_series(closes, chart_rsi_period)

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            row_heights=[0.72, 0.28],
            vertical_spacing=0.04,
        )
        fig.add_trace(
            go.Candlestick(
                x=times,
                open=[float(c.get("open") or 0) for c in chart],
                high=[float(c.get("high") or 0) for c in chart],
                low=[float(c.get("low") or 0) for c in chart],
                close=closes,
                name=selected,
                increasing_line_color=ACCENT,
                decreasing_line_color=RED,
                increasing_fillcolor="rgba(74, 222, 128, 0.35)",
                decreasing_fillcolor="rgba(248, 113, 113, 0.35)",
            ),
            row=1,
            col=1,
        )

        if basket:
            avg = basket.get("avg_entry")
            tp = basket.get("tp")
            if avg:
                fig.add_hline(
                    y=float(avg),
                    line_dash="dot",
                    line_color=BLUE,
                    line_width=1.2,
                    row=1,
                    col=1,
                    annotation_text="Avg entry",
                    annotation_position="bottom right",
                )
            if tp:
                fig.add_hline(
                    y=float(tp),
                    line_dash="dash",
                    line_color=ACCENT,
                    line_width=1.2,
                    row=1,
                    col=1,
                    annotation_text="Basket TP",
                    annotation_position="top right",
                )

        rsi_x = times[-len(rsi_values) :] if rsi_values else []
        rsi_y = rsi_values[-len(rsi_x) :] if rsi_x else []
        fig.add_trace(
            go.Scatter(
                x=rsi_x,
                y=rsi_y,
                mode="lines",
                name="RSI",
                line={"color": AMBER, "width": 1.4},
            ),
            row=2,
            col=1,
        )
        fig.add_hline(
            y=chart_oversold,
            line_dash="dot",
            line_color=RED,
            line_width=1,
            row=2,
            col=1,
        )
        fig.add_hline(
            y=chart_overbought,
            line_dash="dot",
            line_color=ACCENT,
            line_width=1,
            row=2,
            col=1,
        )
        fig.update_layout(
            template="plotly_dark",
            height=560,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_rangeslider_visible=False,
            showlegend=False,
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        info_cols = st.columns(5)
        info_cols[0].metric("Price", number(payload.get("price"), 2))
        info_cols[1].metric("RSI", number(payload.get("rsi"), 2))
        info_cols[2].metric("ATR", number(payload.get("atr"), 2))
        info_cols[3].metric("Spread", f"{number(payload.get('spread_points'), 0)} pts")
        signal = (payload.get("signal") or {}).get("direction") or "NEUTRAL"
        signal_tf = (payload.get("signal") or {}).get("timeframe") or chart_tf
        info_cols[4].metric("Signal", f"{signal} · {signal_tf}")
    else:
        st.info(f"No candles stored for {selected}.")


# ----------------------------------------------------------------------
# Quant swing desk
# ----------------------------------------------------------------------
swing_rows = []
for symbol_name, payload in symbols_state.items():
    if not isinstance(payload, dict):
        continue
    swing = payload.get("swing")
    if not isinstance(swing, dict) or not swing:
        continue
    confluence = swing.get("confluence") or {}
    capital = swing.get("capital") or {}
    swing_rows.append(
        {
            "Symbol": symbol_name,
            "State": swing.get("state") or "—",
            "Side": swing.get("direction") or swing.get("model_side") or "—",
            "P(up)": (
                round(float(swing["probability"]), 3)
                if swing.get("probability") is not None
                else None
            ),
            "Conf": (
                round(float(confluence["confidence"]), 3)
                if confluence.get("confidence") is not None
                else None
            ),
            "W1": swing.get("w1_bias") or "—",
            "H4": swing.get("h4_bias") or "—",
            "COT z": (
                round(float(swing["cot_z"]), 2)
                if swing.get("cot_z") is not None
                else None
            ),
            "Gate": (
                round(float(swing["threshold"]), 2)
                if swing.get("threshold") is not None
                else None
            ),
            "Capital": capital.get("reason") or "—",
            "Why": confluence.get("reason") or "—",
        }
    )

if swing_rows:
    st.markdown('<div class="section-title">Quant swing</div>', unsafe_allow_html=True)
    st.dataframe(swing_rows, hide_index=True, use_container_width=True)


# ----------------------------------------------------------------------
# Baskets and positions
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">Active baskets</div>', unsafe_allow_html=True)

if not baskets:
    st.info("No active baskets. The bot is flat.")
else:
    for basket in baskets:
        direction = basket.get("direction") or "-"
        symbol = basket.get("symbol") or "-"
        basket_name = basket.get("name") or f"B{int(basket.get('slot') or 0) + 1}"
        side_class = "green" if direction == "BUY" else "red"
        st.markdown(
            f"""
            <div class="card">
              <div class="basket-head">
                <div class="basket-title">{esc(symbol)} / {esc(direction)} / {esc(basket_name)}</div>
                <div class="basket-meta">
                  {esc(basket.get("levels"))} levels /
                  {number(basket.get("volume"), 2)} lots /
                  P/L {money(basket.get("profit"), currency)}
                </div>
              </div>
              <div class="pill-row">
                <span class="pill {side_class}">{esc(direction)}</span>
                <span class="pill">AVG {number(basket.get("avg_entry"), 2)}</span>
                <span class="pill blue">TP {number(basket.get("tp"), 2)}</span>
                <span class="pill">LAST {number(basket.get("last_entry"), 2)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        positions = basket.get("positions") or []
        if positions:
            rows = [
                {
                    "Ticket": position.get("ticket"),
                    "Side": position.get("side"),
                    "Volume": position.get("volume"),
                    "Open": position.get("price_open"),
                    "Current": position.get("price_current"),
                    "TP": position.get("tp"),
                    "P/L": position.get("profit"),
                    "Comment": position.get("comment"),
                }
                for position in positions
            ]
            st.dataframe(rows, hide_index=True, use_container_width=True)
        st.write("")


# ----------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">Recent actions</div>', unsafe_allow_html=True)
actions = state.get("actions") or []
if not actions:
    st.info("No actions recorded yet.")
else:
    rows = []
    for action in reversed(actions[-30:]):
        rows.append(
            {
                "Time": format_time(action.get("time")),
                "Action": action.get("action"),
                "Symbol": action.get("symbol"),
                "Side": action.get("side"),
                "Volume": action.get("volume"),
                "TP": action.get("tp"),
                "OK": "yes" if action.get("ok") is True else ("no" if action.get("ok") is False else ""),
                "Detail": action.get("reason")
                or action.get("error")
                or action.get("comment")
                or "",
            }
        )
    st.dataframe(rows, hide_index=True, use_container_width=True)


# ----------------------------------------------------------------------
# Run history
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">Workflow runs</div>', unsafe_allow_html=True)
if runs_error:
    st.caption(f"Run history unavailable: {runs_error}")
elif not runs:
    st.info("No workflow runs found.")
else:
    rows = []
    for run in runs[:10]:
        rows.append(
            {
                "Created": format_time(run.get("created_at")),
                "Event": run.get("event"),
                "Status": run.get("status"),
                "Conclusion": run.get("conclusion"),
                "Run": github_client.run_url(run),
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Run": st.column_config.LinkColumn("Run", display_text="open"),
        },
    )

footer_links: list[str] = []
if telegram_url:
    footer_links.append(
        f'<a href="{esc(telegram_url)}" target="_blank" rel="noopener">Telegram group</a>'
    )
if whatsapp_url:
    footer_links.append(
        f'<a href="{esc(whatsapp_url)}" target="_blank" rel="noopener">'
        f"WhatsApp {esc(whatsapp_number)}</a>"
    )
footer_contact = " · ".join(footer_links)
year = datetime.now(timezone.utc).year
st.markdown(
    dedent(
        f"""
    <div class="footer">
      <div>© {year} {esc(company_name)} · AI trading control room</div>
      <div>{footer_contact or "MT5 automation · M15 RSI basket"}</div>
    </div>
    """
    ),
    unsafe_allow_html=True,
)

st.caption(
    "Credentials entered in the dispatch form are sent as workflow inputs and are "
    "visible in GitHub run metadata. Repository secrets are the safer default. "
    "The Verify login action is read-only and never places an order."
)
