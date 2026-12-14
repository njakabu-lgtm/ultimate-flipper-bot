"""Broker symbol normalisation shared by the bot and the quant pipeline.

Brokers rename two things at once: the instrument (``GOLD`` vs ``XAUUSD``) and
the contract suffix (``XAUUSDm``, ``XAUUSD.pro``, ``GOLD#``, ``EURUSD.a``).
Trading always uses the broker's own string; models, COT lookup and capital
routing use the canonical name.
"""

from __future__ import annotations

import re

SYMBOL_ALIASES: dict[str, str] = {
    "GOLD": "XAUUSD",
    "GOLDSPOT": "XAUUSD",
    "XAU": "XAUUSD",
    "XAUUSD": "XAUUSD",
    "SILVER": "XAGUSD",
    "XAGUSD": "XAGUSD",
    "NAS100": "NAS100",
    "NAS": "NAS100",
    "NASDAQ": "NAS100",
    "NDX": "NAS100",
    "US100": "NAS100",
    "USTEC": "NAS100",
    "USTECHCASH": "NAS100",
    "NSXUSD": "NAS100",
    "USNDAQ100": "NAS100",
    "USNDAQ": "NAS100",
    "SPX500": "US500",
    "SP500": "US500",
    "US500": "US500",
    "GER40": "GER40",
    "DAX": "GER40",
    "DE40": "GER40",
}


def canonical_symbol(symbol: str) -> str:
    """Map ``GOLD#`` / ``XAUUSDm`` / ``NAS100.pro`` to the dataset name."""

    raw = re.sub(r"[^A-Z0-9]", "", (symbol or "").upper())
    if not raw:
        return ""
    if raw in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[raw]
    for alias in sorted(SYMBOL_ALIASES, key=len, reverse=True):
        if len(alias) < 3:
            continue
        if raw.startswith(alias) or raw.endswith(alias):
            return SYMBOL_ALIASES[alias]
    # Broker suffixes such as ``EURUSD.a`` / ``GBPJPY_raw`` collapse to the
    # six-letter ISO pair hiding inside the string.
    match = re.search(r"[A-Z]{6}", raw)
    if match:
        return match.group(0)
    return raw


# Broker-native spellings seen in the wild.  Resolution tries the configured
# string first, then these candidates, so a deployment can keep canonical
# names (``US100``, ``XAUUSD``) while orders use the broker's own symbol.
BROKER_SYMBOL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "XAUUSD": ("XAUUSD", "GOLD", "GOLDoz", "GOLD#", "XAUUSDm", "XAUUSD.a"),
    "XAGUSD": ("XAGUSD", "SILVER", "SILVER#", "XAGUSDm"),
    "NAS100": (
        "NAS100",
        "US100",
        "USTEC",
        "USNDAQ100",
        "#USNDAQ100",
        "NAS100.cash",
        "USTECHCASH",
        "US100Cash",
        "US100CASH",
        "US100-DEC26",
        "NSXUSD",
    ),
    "US500": ("US500", "SPX500", "USSPX500", "#USSPX500", "SP500"),
    "GER40": ("GER40", "DAX", "DE40", "GER40.cash", "#Germany40"),
}


def broker_symbol_candidates(symbol: str) -> tuple[str, ...]:
    """Return the configured name plus every known broker alias, in order."""

    configured = (symbol or "").strip()
    canonical = canonical_symbol(configured)
    candidates: list[str] = []
    for item in (configured, *BROKER_SYMBOL_CANDIDATES.get(canonical, ())):
        if item and item not in candidates:
            candidates.append(item)
    return tuple(candidates)


def symbol_family(symbol: str) -> str:
    """Broad class used by capital routing (``FX`` / ``METAL`` / ``INDEX``)."""

    canonical = canonical_symbol(symbol)
    if canonical in {"XAUUSD", "XAGUSD"}:
        return "METAL"
    if canonical in {"NAS100", "US500", "GER40"}:
        return "INDEX"
    return "FX"
