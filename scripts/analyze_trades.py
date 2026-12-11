"""Summarise the closed-trade journal that the flipper persists in state.

Usage:
    python -m scripts.analyze_trades state.live.json
    python -m scripts.analyze_trades            # defaults to state.live.json

Prints per-side and per-exit-reason expectancy, plus the AI self-report and
the trailing statistics, so an hour of live running can be audited from the
committed state file alone.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stats(profits: Iterable[float]) -> dict[str, float]:
    values = [float(value) for value in profits]
    if not values:
        return {"n": 0, "net": 0.0, "wins": 0, "win_rate": 0.0, "avg_win": 0.0,
                "avg_loss": 0.0, "expectancy": 0.0, "profit_factor": 0.0}
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "n": len(values),
        "net": round(sum(values), 2),
        "wins": len(wins),
        "win_rate": round(len(wins) / len(values), 3),
        "avg_win": round(gross_win / len(wins), 2) if wins else 0.0,
        "avg_loss": round(-gross_loss / len(losses), 2) if losses else 0.0,
        "expectancy": round(sum(values) / len(values), 3),
        "profit_factor": (
            round(gross_win / gross_loss, 3) if gross_loss else float("inf")
        ),
    }


def _print_group(title: str, groups: dict[str, list[float]]) -> None:
    if not groups:
        return
    print(f"\n{title}")
    print(
        f"  {'key':<22} {'n':>3} {'net':>8} {'win%':>6} "
        f"{'avgW':>7} {'avgL':>7} {'PF':>6}"
    )
    for key in sorted(groups):
        stats = _stats(groups[key])
        print(
            f"  {key:<22} {stats['n']:>3} {stats['net']:>8.2f} "
            f"{stats['win_rate'] * 100:>5.1f}% {stats['avg_win']:>7.2f} "
            f"{stats['avg_loss']:>7.2f} {stats['profit_factor']:>6.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default="state.live.json",
        help="state file to read (default: state.live.json)",
    )
    args = parser.parse_args(argv)
    state = _load(Path(args.path))

    journal = state.get("trade_journal") or []
    print(f"trades recorded: {len(journal)}")
    if not journal:
        print("no closed trades in this state file yet")
        return 0

    by_side: dict[str, list[float]] = defaultdict(list)
    by_reason: dict[str, list[float]] = defaultdict(list)
    by_levels: dict[str, list[float]] = defaultdict(list)
    by_peak: dict[str, list[float]] = defaultdict(list)
    for trade in journal:
        profit = float(trade.get("profit") or 0.0)
        by_side[str(trade.get("side") or "?")].append(profit)
        by_reason[str(trade.get("reason") or "?")].append(profit)
        by_levels[f"L{int(trade.get('levels') or 0)}"].append(profit)
        peak = trade.get("peak")
        bucket = "peak=?"
        if peak is not None:
            value = float(peak)
            bucket = (
                "peak<2" if value < 2 else
                "peak 2-5" if value < 5 else
                "peak 5-10" if value < 10 else "peak>=10"
            )
        by_peak[bucket].append(profit)

    total = _stats([float(t.get("profit") or 0.0) for t in journal])
    print(
        f"net {total['net']:.2f}  win {total['win_rate'] * 100:.1f}%  "
        f"expectancy {total['expectancy']:.2f}/trade  "
        f"PF {total['profit_factor']:.2f}"
    )
    _print_group("by side", by_side)
    _print_group("by exit reason", by_reason)
    _print_group("by legs", by_levels)
    _print_group("by peak banked", by_peak)

    ai = state.get("ai") or {}
    skill = ai.get("skill") or {}
    trade_skill = ai.get("trade_skill") or {}
    print("\nai")
    print(
        f"  labels {skill.get('labels', skill.get('samples', 0))}  "
        f"brier {skill.get('brier', 0.0):.4f}  "
        f"hit {skill.get('hit_rate', 0.0):.3f}  ready {skill.get('ready')}"
    )
    print(
        f"  trades {trade_skill.get('trades', 0)}  "
        f"wins {trade_skill.get('wins', 0)}  "
        f"net {trade_skill.get('net', 0.0)}  "
        f"PF {trade_skill.get('profit_factor', 0.0)}"
    )
    growth = state.get("growth") or {}
    if growth:
        print(
            "\ngrowth"
            f"\n  cycles {growth.get('cycles', 0)}  "
            f"multiplier {growth.get('multiplier', 1.0)}  "
            f"streak {growth.get('streak', 0)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
