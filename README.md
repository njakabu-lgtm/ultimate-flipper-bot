# Ultimate Flipper

Native MetaTrader 5 bot with a Martingale basket engine, a GitHub Actions
execution path, and a password-protected Streamlit control room.

- **Entry:** multi-timeframe RSI with per-timeframe presets. 30/70 signal mode by default; optional always-in mode.
- **Basket:** independent baskets, each with its own magic number and TP. The
  engine sizes the burst from equity, free margin, drawdown room, ATR and
  signal strength. Hard ceiling `MAX_BASKETS_PER_SYMBOL`, default 100.
- **Exit:** every basket has its own take profit, spaced on an ATR ladder.
- **Risk:** 30% daily drawdown circuit breaker, per-basket volume cap, and a
  global volume cap across every basket.
- **Control:** dashboard reads `state.json`, shows equity, baskets, positions,
  BITCOIN candles and RSI, and dispatches the workflow with credentials or
  repository secrets.
- **Local proof:** deterministic simulator and 99 unit tests, no Windows needed.

---

## Architecture

```
Streamlit dashboard (dashboard.py)
  |  GitHub REST: workflow_dispatch + contents/state.json + actions/runs
  v
GitHub Actions (mt5_bot.yml)  --  windows-latest, rolling 5h40m stream
  |  installs MT5, writes startup config, launches terminal
  v
main.py --max-seconds 20400
  |  continuous 30-second scan loop
  |  state pushed every 5 minutes by scripts/state_sync.py
  v
MT5 terminal  ->  broker
  |
  v
state.json  -- committed back by the workflow  -->  dashboard
```

The bot is stateless between runs. Live MT5 positions are the source of truth;
`state.json` is a reporting and control artifact, not a position database.

---

## Repository layout

```
ultimate-flipper-bot/
├── .github/workflows/
│   ├── mt5_bot.yml          # scheduled + manual trading workflow
│   └── tests.yml            # Linux unit tests
├── .streamlit/
│   ├── config.toml          # dark theme
│   └── secrets.toml.example # auth + GitHub + branding template
├── assets/
│   ├── ai-trading-bot.jpg   # dashboard background
│   ├── logo.svg             # brand mark
│   └── README.md            # asset source and license
├── core/
│   ├── basket_manager.py    # grid, sizing, basket TP
│   ├── ezee_features.py     # ported 3H/10M feature engineering
│   ├── ezee_model.py        # Ezee 3H fallback inference
│   ├── github_api.py        # dispatch, state, runs
│   ├── indicators.py        # Wilder RSI and ATR
│   ├── ml_pipeline.py       # point-in-time dataset + walk-forward train
│   ├── models.py            # MT5 data models
│   ├── mt5_client.py        # native Windows + mt5linux RPC client
│   ├── risk_manager.py      # daily drawdown breaker
│   ├── simulator.py         # deterministic fake broker
│   ├── state_store.py       # atomic JSON state
│   ├── swing.py             # barrier, partial, trail, add arithmetic
│   └── symbols.py           # GOLD/XAUUSD, NAS100/US100 normalisation
├── deploy/vps/
│   ├── linux/               # Android-friendly Docker VPS path
│   │   ├── Dockerfile.mt5   # upstream MT5 image + pinned bridge
│   │   ├── bootstrap.sh
│   │   ├── manage.sh
│   │   ├── mt5-start.sh
│   │   └── README.md
│   └── windows/             # optional Windows VPS scripts
├── scripts/generate_auth.py # bcrypt master password + cookie key
├── strategy/engine.py       # multi-timeframe RSI signal
├── tests/                   # 370 tests
├── config.py                # environment settings
├── dashboard.py             # Streamlit control room
├── docker-compose.yml       # MT5 + bot + state sync
├── Dockerfile               # Linux bot image
├── main.py                  # --once / --check / --simulate / loop
├── requirements-bot.txt     # Windows bot runtime (MetaTrader5)
├── requirements-bot-linux.txt # Linux bot runtime (mt5linux)
├── requirements.txt         # dashboard runtime (Linux-safe)
├── requirements-test.txt    # Linux test runtime
└── state.json               # committed by the workflow
```

---

## OFI scalper (active engine)

`ENGINE=ofi` (the workflow and VPS agent default) runs the order-flow scalper.
`ENGINE=legacy` keeps the RSI/grid engine below available for older runs.

The scalper has no RSI, MA or efficiency-ratio calculations:

- Level-2 depth is fetched with `market_book_add` / `market_book_get`.
- `OFI = (BidSize - AskSize) / (BidSize + AskSize)` on the top of book.
- A **BUY STOP** is placed above price only when `OFI > OFI_THRESHOLD`, price is
  above the current M1 open, and the microprice model's `P(up)` is above
  `AI_BUY_THRESHOLD`. SELL is the mirror.
- `core/ai_agent.py` maintains an online microprice model. A daemon thread
  refreshes `P(up)` every `AI_INTERVAL_MS` (default 500 ms). The entropy of the
  last `AI_WINDOW` return signs decides the regime; when it is at or above
  `AI_ENTROPY_LIMIT`, the bot sits in cash, cancels entry/reverse pending
  orders, and does not pyramid.
- Up to `MAX_OPEN_POSITIONS` (default 10) positions are pyramided per symbol as
  price moves in favor by `PYRAMID_STEP_POINTS`.
- Every position carries the same basket stop. The stop trails
  `TRAILING_DISTANCE_POINTS` behind price and never moves backward.
- A reverse pending STOP sits on the stop level. When the trailing stop closes
  the basket, the reverse order triggers immediately and opens the opposite
  basket. There is no hard take profit.

The state file exposes `engine`, `ai.probability`, `ai.regime`,
`ai.entropy`, `pending_orders`, `total_volume`, and the usual `baskets` array.

---

## Strategy math

### Entry

- Timeframes: every entry in `TIMEFRAMES`
  (`M1,M5,M15,M30,H1,H4` by default)
- RSI period: per timeframe via `RSI_PROFILE` (M1 7, M5 9, M15 9, M30/H1/H4
  14 by default), with `RSI_PERIOD` as the global fallback
- `ENTRY_MODE=signal`: RSI < `RSI_OVERSOLD` -> **BUY**, RSI >
  `RSI_OVERBOUGHT` -> **SELL**, otherwise hold
- `ENTRY_MODE=always`: RSI <= 50 -> **BUY**, RSI > 50 -> **SELL**

Every timeframe is evaluated each loop. When several timeframes have a valid
signal, the highest timeframe wins; ties inside one timeframe go to the more
stretched RSI. A symbol only opens one burst at a time, and existing baskets
are managed with the ATR of the timeframe that opened them.

The workflow defaults to `ENTRY_MODE=signal`. The continuous loop still scans
every 30 seconds, so a signal is acted on immediately instead of waiting for
the next candle close.

`ENTRY_MODE=always` is the aggressive mode. It keeps an adaptive burst of
baskets active per symbol: when the baskets close at TP, the next scan
re-enters in the mean-reversion direction. It can sit in drawdown while the
grid works. The daily breaker, per-basket cap and global volume cap still
apply. It is not a guarantee of profit.

By default the signal uses the last **closed** candle on each timeframe. MT5
returns the still-forming bar as the newest element; using it makes the signal
repaint inside the candle. Set `SIGNAL_ON_CLOSED_CANDLES=false` if you want the
live bar.

### Grid

If a basket is open and price moves against it by the grid step:

```
grid_step = max(GRID_STEP_ATR * ATR, GRID_STEP_MIN_POINTS * point)
```

A new same-direction position opens at:

```
next_lot = round_up(last_lot * MARTINGALE_MULT, volume_step)
```

`round_up` matters. With a 0.01 lot step and a 1.6 multiplier, flooring
`1.6 x 0.01` would keep the lot at 0.01 forever. The default sequence is:

```
0.01 -> 0.02 -> 0.04 -> 0.07 -> 0.12 -> 0.20
```

Total volume at six levels: `0.46` lots. The default
`MAX_TOTAL_VOLUME=0.5` allows the full ladder. A larger base lot can hit the
volume cap before six levels.

Guards on every add:

- `MAX_LEVELS` (default 6)
- `MAX_TOTAL_VOLUME` (default 0.5 lots per basket)
- `MAX_GLOBAL_VOLUME` (default 0.5 lots across every bot basket)
- free margin must cover the new position plus `FREE_MARGIN_BUFFER`
- optional `MAX_SPREAD_POINTS` filter (0 disables it)

### Multi-basket sizing

On a 30/70 signal the bot can open several independent baskets instead of
one. Each basket gets a unique magic number, its own grid and its own take
profit. The count is not fixed. The engine reads the live account and takes
the smallest of:

```
MAX_BASKETS_PER_SYMBOL                    hard ceiling (default 100)
SIGNAL_RISK_PERCENT * equity / risk       equity risk budget
daily drawdown room / risk                circuit-breaker headroom
(MAX_GLOBAL_VOLUME - open volume) / lot   global volume room
free margin / margin per basket           broker margin room
```

Per-basket risk is estimated from volatility:

```
risk_per_basket = base_lot * contract_size * ATR * BASKET_RISK_ATR
```

Signal strength scales the risk budget from `0.5` at the 30/70 threshold to
`1.0` when RSI is 20 points beyond it. A weak signal opens fewer baskets. A
strong signal on a healthy account opens more. A small account or a basket
already in drawdown opens fewer, or zero.

Example with a `$780` equity, `ATR=600`, `BASE_LOT=0.01`,
`BASKET_RISK_ATR=0.75`, and `SIGNAL_RISK_PERCENT=10`:

```
risk_per_basket = 0.01 * 1 * 600 * 0.75 = $4.50
risk_budget     = 780 * 10%               = $78
equity slots    = 78 / 4.50               = 17 baskets
```

The global volume cap still limits the burst to 50 lots at `0.01` per basket.
The daily drawdown breaker and free-margin guard can reduce it further.

Only one burst per symbol is active at a time. While any basket remains open,
new signals are ignored; the engine manages the existing baskets until they
close. Each basket's TP is spaced by `BASKET_TP_LADDER_ATR`, so basket 1 takes
the nearest target and later baskets take progressively farther targets.

The account must be a **hedging** account. On a netting account MT5 merges
same-symbol positions and independent baskets cannot exist as separate tickets.
The bot reads `margin_mode` from MT5 and automatically limits a netting account
to one basket per symbol instead of firing a burst.

### Multi-timeframe mode

A raw RSI trigger on any timeframe is noisy. The multi-timeframe configuration
adds these filters:

- **Per-timeframe trend filter.** `TREND_TIMEFRAME=auto` walks one step higher
  for confirmation. M1 uses M15 EMA50, M5 uses M30, M15 uses H1, M30 uses H4,
  H1 uses D1. BUY only above the EMA, SELL only below.
- **Reversal confirmation.** A BUY requires the RSI to cross back above the
  oversold line; a SELL requires a cross back below the overbought line. The bot
  does not catch a falling knife and does not enter just because RSI is extreme.
- **Adaptive burst cap.** `MAX_BURSTS_PER_DAY=0` means no fixed daily cap; the
  sizer decides how many bursts the account can afford. Set a number to impose
  a manual cap.
- **Session and spread guards.** `TRADE_HOURS_UTC` and `MAX_SPREAD_POINTS`
  reject thin or out-of-hours entries.

Use this multi-timeframe preset:

```env
# Chart timeframe; the scanner covers every entry in TIMEFRAMES.
TIMEFRAME=M15
TIMEFRAMES=M1,M5,M15,M30,H1,H4
HISTORY_CANDLES=400
# Per-timeframe preset: TF:PERIOD:OVERSOLD:OVERBOUGHT
RSI_PROFILE=M1:7:20:80,M5:9:25:75,M15:9:30:70,M30:14:30:70,H1:14:30:70,H4:14:30:70
# Optional per-symbol override: SYMBOL:OVERSOLD:OVERBOUGHT
# (or SYMBOL:PERIOD:OVERSOLD:OVERBOUGHT to pin the period too)
RSI_SYMBOL_LEVELS=
# Global fallback for any timeframe not listed above.
RSI_PERIOD=9
RSI_OVERSOLD=30
RSI_OVERBOUGHT=70
ATR_PERIOD=14
CONFIRM_REVERSAL=true
TREND_TIMEFRAME=auto
TREND_EMA_PERIOD=50
TRADE_HOURS_UTC=0-24
MAX_BURSTS_PER_DAY=0

MAX_LEVELS=6
MARTINGALE_MULT=1.3
GRID_STEP_ATR=1.25
BASKET_TP_ATR=0.50
BASKET_TP_SPREAD_MULT=3.0
BASKET_TP_LADDER_ATR=0.20
SIGNAL_RISK_PERCENT=3
BASKET_RISK_ATR=1.0
MAX_BASKETS_PER_SYMBOL=100
MAX_GLOBAL_VOLUME=10.0
MAX_DAILY_DRAWDOWN=15
MAX_SPREAD_POINTS=3000
DEVIATION=500
```

`TRADE_HOURS_UTC=0-24` is a 24-hour window. Set `7-21` to trade only the
London and New York sessions. Leave `TREND_TIMEFRAME` blank (or set `off`) to
disable the trend filter, or set `CONFIRM_REVERSAL=false` to enter at the raw
RSI extreme.

With `TIMEFRAMES`, every listed timeframe is scanned each loop. When more than
one timeframe has a valid signal, the highest timeframe wins; ties inside one
timeframe go to the more stretched RSI. `TREND_TIMEFRAME=auto` walks one step
higher for confirmation: M1→M15, M5→M30, M15→H1, M30→H4, H1→D1, H4→D1.

`RSI_PROFILE` lets each timeframe keep its own period and bands. Resolution
order is: the timeframe preset, then a matching `RSI_SYMBOL_LEVELS` entry, then
the global `RSI_PERIOD` / `RSI_OVERSOLD` / `RSI_OVERBOUGHT` fallback. A symbol
entry can pin its period too, for example `BITCOIN:14:25:75`. Leave
`RSI_PROFILE` blank to use one global setting everywhere.

### Basket take profit

```
avg_entry = sum(price_open * volume) / sum(volume)
buffer    = max(
    BASKET_TP_ATR * ATR,
    BASKET_TP_MIN_POINTS * point,
    spread * BASKET_TP_SPREAD_MULT
)
TP = avg_entry + buffer   # BUY
TP = avg_entry - buffer   # SELL
```

Every position in the basket is modified to the same TP. After a new grid
level fills, the average moves, so the bot rebuilds the basket from live
positions and updates every TP again. The spread buffer is there because a BUY
opens at ask and closes at bid; without it a "one point" TP can be a loss.

`TP_UPDATE_TOLERANCE_POINTS` (default 20) prevents rewriting every TP on every
run for tiny ATR drift.

### Circuit breaker

- Anchor: equity at the start of the current **UTC** day.
- Drawdown: `(start_equity - equity) / start_equity * 100`.
- Trigger: `MAX_DAILY_DRAWDOWN` (default 30%).
- Action: close positions according to `BREAKER_CLOSE_SCOPE` and set
  `daily.halted=true`.
- Reset: the next UTC day, or manually editing `state.json`.

`BREAKER_CLOSE_SCOPE=bot` (default) closes only positions carrying the bot's
magic numbers, so manual trades are never flattened. Set it to `all` if you
want the breaker to flatten the entire account.

To clear the account and reset the daily breaker in one shot, dispatch the
workflow with `action=flatten`, or run `python main.py --flatten --live`.

---

## Quick start

### 1. Local simulation (no Windows, no MT5)

```bash
cd ultimate-flipper-bot
python3 -m unittest discover -s tests -v
python3 main.py --simulate --steps 40
```

The simulator builds 200 warm-up candles, a 20-candle decline that forces an
oversold BUY, grid adds on the way down, and a recovery that trips the basket
TP. It writes `state.sim.json` and `logs/sim.log` by default.

### 2. Check a real terminal

On Windows, install the bot runtime (the dashboard requirements are separate):

```powershell
pip install -r requirements-bot.txt
```

Then:

```bash
export MT5_LOGIN=12345678
export MT5_PASSWORD='...'
export MT5_SERVER='YourBroker-Demo'
export MT5_PATH='C:\Program Files\MetaTrader 5\terminal64.exe'   # Windows
export DRY_RUN=true

python main.py --check
```

`--check` connects, prints account and terminal state, current RSI/ATR, spread,
signal and basket TP. It does not place orders. It also writes a `check` block
into `state.json`, so the dashboard can show the login verification result.

### 3. Dry run

```bash
python main.py --once
```

`DRY_RUN=true` still reads live prices and computes intended actions, but sends
no orders. Inspect `state.json` and `logs/flipper.log`.

### 4. Live

```bash
DRY_RUN=false python main.py --once
```

Only after the dry run matches what you expect.

---

## GitHub setup

### Create the repository

Create a **private** repository, then push this directory to `main`.

```bash
git init
git add .
git commit -m "initial ultimate flipper"
git branch -M main
git remote add origin https://github.com/YOUR_NAME/ultimate-flipper-bot.git
git push -u origin main
```

### Repository secrets

Settings -> Secrets and variables -> Actions -> **Secrets**:

| Secret | Value |
|---|---|
| `MT5_LOGIN` | MT5 account number |
| `MT5_PASSWORD` | MT5 password |
| `MT5_SERVER` | exact broker server name |

These are the recommended path. The workflow masks them with `::add-mask::`
before any command uses them.

### Repository variables

Same screen -> **Variables**. All are optional; the defaults are in the
workflow.

| Variable | Default | Meaning |
|---|---|---|
| `DRY_RUN` | `false` | `true` keeps scheduled runs order-free |
| `SYMBOLS` | `BITCOIN` | comma-separated symbols |
| `TIMEFRAME` | `M15` | chart timeframe on the dashboard |
| `TIMEFRAMES` | `M1,M5,M15,M30,H1,H4` | entry timeframes scanned each loop |
| `ENTRY_MODE` | `signal` | `signal` uses the RSI bands; `always` keeps a basket burst active |
| `BASE_LOT` | `0.01` | first level |
| `MARTINGALE_MULT` | `1.6` | grid multiplier |
| `HISTORY_CANDLES` | `400` | candles loaded per timeframe |
| `RSI_PERIOD` | `7` | global RSI lookback; used when no profile entry matches |
| `RSI_PROFILE` | per-timeframe preset | `TF:PERIOD:OVERSOLD:OVERBOUGHT` entries, comma-separated |
| `RSI_SYMBOL_LEVELS` | blank | `SYMBOL:OVERSOLD:OVERBOUGHT` or `SYMBOL:PERIOD:OVERSOLD:OVERBOUGHT` |
| `ATR_PERIOD` | `14` | ATR lookback |
| `CONFIRM_REVERSAL` | `false` | require RSI to cross back before entry |
| `TREND_TIMEFRAME` | `auto` | higher timeframe for the EMA filter; `auto`, blank/off, or one timeframe |
| `TREND_EMA_PERIOD` | `50` | EMA period on the trend timeframe |
| `TRADE_HOURS_UTC` | blank | entry window, for example `7-21` |
| `MAX_BURSTS_PER_DAY` | `0` | daily burst cap; `0` means no cap |
| `MAX_LEVELS` | `6` | maximum grid levels per basket |
| `MAX_BASKETS_PER_SYMBOL` | `100` | hard ceiling; the adaptive sizer usually opens fewer |
| `SIGNAL_RISK_PERCENT` | `10` | percent of equity risked per signal burst |
| `BASKET_RISK_ATR` | `0.75` | ATR multiple used for per-basket risk |
| `BASKET_TP_LADDER_ATR` | `0.10` | ATR spacing between basket TPs |
| `GRID_STEP_ATR` | `0.75` | ATR multiple for grid spacing |
| `BASKET_TP_ATR` | `0.15` | ATR multiple for basket TP |
| `BASKET_TP_SPREAD_MULT` | `1.5` | spread multiple for TP buffer |
| `MAX_DAILY_DRAWDOWN` | `30` | percent |
| `MAX_TOTAL_VOLUME` | `0.5` | lots per basket |
| `MAX_GLOBAL_VOLUME` | `10.0` | lots across every bot basket |
| `MAX_SPREAD_POINTS` | `0` | spread ceiling; `0` disables the guard |
| `DEVIATION` | `30` | maximum market-order slippage in points |
| `BREAKER_CLOSE_SCOPE` | `bot` | `all` or `bot` |
| `MAGIC` | `20261205` | bot position tag |
| `FLIP_PROFILE` | `institutional` | `institutional`, `scalp`, or `swing` |
| `FLIP_QUANT_MIN_PROB` | `0.60` | D1 model confidence for a normal setup |
| `FLIP_QUANT_A_PLUS_PROB` | `0.85` | D1 confidence required for Gold/NAS100 under $300 |
| `FLIP_QUANT_RISK_PERCENT` | `1.5` | balance risked per swing entry (`1-2%`) |
| `FLIP_QUANT_MAX_RISK_PERCENT` | `2.0` | hard cap when broker minimum lot exceeds the risk budget |
| `FLIP_QUANT_COT_Z` | `2.0` | COT z-score that vetoes a crowded side |
| `FLIP_QUANT_SAFE_CAPITAL` | `300` | balance that unlocks high-vol symbols |

**Before enabling the schedule, set `DRY_RUN=true`.** Validate on a demo
account. Then set it to `false` when the state looks right.

### Actions permissions

Settings -> Actions -> General -> Workflow permissions:

- **Read and write permissions** (the workflow commits `state.json`)
- Allow GitHub Actions to create and approve pull requests: not required

### Manual run

Actions -> **MT5 Flipper Bot** -> Run workflow:

- Leave credential fields blank to use repository secrets.
- `dry_run` defaults to `false` (live orders); switch it on to test.
- `symbols` defaults to `BITCOIN` (the FxPro name for Bitcoin).
- `action` defaults to `trade`. Set it to `check` to verify the login without
  placing an order.

Inputs are **not secret**. GitHub stores them in the workflow run event and
they are visible to anyone who can read the repository. Use repository secrets
for a funded account. The dashboard warns about this too.

### Continuous stream

The workflow runs a rolling continuous stream instead of a one-shot every
15 minutes:

```yaml
schedule:
  - cron: "0 */5 * * *"   # a new 5-hour block every 5 hours
```

Each block runs `main.py` in a **30-second scan loop** for up to 5h40m. The
next block replaces it, so the bot keeps trading through the day. The
`concurrency` group cancels the old stream when a new block or a manual
restart is dispatched.

The cron is only the backstop. Ten minutes before a block expires it
dispatches its own successor with `workflow_dispatch` (see
`FLIP_HANDOFF_SECONDS`, default `600`, `0` disables it). That closes the one
hole a 5-hour cadence cannot: a scheduled run that GitHub delays or silently
skips past the 40-minute overlap. The successor picks the same concurrency
group, so it cancels the dying block instead of running beside it, and every
open basket is re-adopted from the broker on the next scan.

GitHub-hosted jobs have a hard **6-hour limit** and scheduled runs can be
delayed. A rolling block plus a self-dispatch handoff is the closest
continuous mode GitHub Actions allows.
For zero-gap 24/7 execution, use the Linux VPS path in
[`deploy/vps/linux/README.md`](deploy/vps/linux/README.md). It runs MT5 under
Wine in Docker and the bot in a restart-safe container, managed entirely from
Termux over SSH.

`scripts/state_sync.py` commits `state.json` every 5 minutes while the stream
runs, so the dashboard stays current without waiting for the job to end.

---

## ML entry gate

The blind momentum flip is gone. Every structural direction now passes through
a spread/session gate and the bot's own learned model. The model never picks a
side. It can only veto the side the structure already chose.

By default `FLIP_ENTRY_MODEL=ai`: the online MicropriceAI (tens of thousands
of labels, calibrated, skill-gated) scores the wanted side and must clear
`FLIP_AI_ENTRY_MIN_PROB` (default `0.55`). It must also be trusted -- enough
labels and non-negative out-of-sample skill -- or the gate refuses the entry.
No separate training run is needed; the model learned from live candles and is
persisted in `state.json`.

| Layer | File | What it decides |
|---|---|---|
| Features | `core/features.py` | EMA distance in ATR, RSI velocity, Bollinger compression, ATR-normalised returns, candle anatomy, hour/day cycles |
| Spread + session | `core/spread_filter.py` | `spread / ATR` ceiling and blocked UTC hours (`FLIP_BLOCK_HOURS`, default `21,22`) |
| Model gate (default) | `core/ml_entry.py` + `core/ai_agent.py` | online AI probability for the wanted direction, above `FLIP_AI_ENTRY_MIN_PROB`, and `ai_trusted` |
| Model gate (optional) | `core/ml_entry.py` | LightGBM booster P(target before stop), above `FLIP_ML_MIN_PROB` |
| Journal | `core/trade_db.py` | SQLite `trades` and `signals` tables beside `state.json` |
| Training (optional) | `scripts/build_training_set.py`, `scripts/train_entry_model.py` | Triple-barrier labels, LightGBM, optional Optuna and SHAP |

`FLIP_ENTRY_MODEL=ml` switches to a LightGBM artefact at
`models/entry_lgbm.txt`; with no artefact the bot **stands down**
(`model_missing`) instead of trading blind. `FLIP_ENTRY_MODEL=structure`
bypasses the model gate entirely, and `FLIP_ML_FALLBACK_STRUCTURE=true` keeps
structural trading while a model is warming up or untrusted.

Train the optional LightGBM gate where MT5 history is available (Windows
runner or VPS):

```bash
pip install -r requirements-ml.txt
python scripts/build_training_set.py --symbol GOLD --timeframe M5 --count 60000
python scripts/train_entry_model.py --optuna 40 --shap
```

`build_training_set.py` also accepts `--csv path.csv` with
`time,open,high,low,close` columns, so a model can be trained from an export
on any machine. The trainer writes `models/entry_lgbm.txt` plus a JSON
sidecar with out-of-sample accuracy, Brier score and the exact feature order.

The gate decision is published into `state.json` under
`flip.decision.entry_gate` (`reason`, `ml_prob`, `spread_ratio`,
`model_ready`), so the dashboard shows exactly why a setup was refused.

---

## Swing / quant desk

`FLIP_PROFILE=swing` hands direction to a three-timeframe vote instead of the
scalp structure loop. The workflow keeps `institutional` as the live default;
swing only activates when the variable is set.

| Timeframe | Owner | Rule |
|---|---|---|
| W1 | macro bias | close above EMA10 above EMA30 = `BUY`; mirrored for `SELL`; anything else abstains |
| D1 | LightGBM probability | predicts the sign of the next **10 trading days**; must clear the account threshold |
| H4 | entry trigger | close beyond EMA20 and EMA20 on the right side of EMA50 |
| COT | contrarian veto | if the z-score is `>= +2` a long is crowded, `<= -2` a short is crowded |

All three timeframes must agree and COT must not be extreme. A single conflict
means no trade, not a smaller trade.

### Point-in-time and walk-forward

`core/ml_pipeline.py` builds the training frame only from information that was
available at the time:

- W1, macro (`US10Y`, `DXY`, `VIX`) and COT columns are shifted **one period**
  before `pd.merge_asof(..., direction="backward")` onto D1.
- Labels are `sign(close[t+10] / close[t] - 1)`, never a same-bar outcome.
- Training rolls **5 years train / 1 year test** with a strict **10-day
  embargo** after every train window. No test row is ever inside a train fold.

Rebuild the vendored macro snapshot or retrain where the raw dataset lives:

```bash
python -m core.ml_pipeline --write-context
python -m core.ml_pipeline --backend lightgbm --horizon 10
```

The CLI falls back `LightGBM -> sklearn HistGradientBoosting -> pure-numpy
logistic regression`, so a Termux box without heavy wheels can still produce
artefacts. The committed `models/quant/*.json` were trained with the logistic
fallback: out-of-sample AUC is **0.47-0.56** (GBPJPY best at `0.5556`). That is
honest near-random performance, and it is why the D1 model is a confidence
filter rather than a standalone oracle. Retrain with LightGBM before trusting
the source column in production.

### Capital-aware routing

| Balance | Symbols | Threshold |
|---|---|---|
| under `$300` | GBPJPY, USDJPY, AUDUSD, NZDUSD, USDCAD, EURGBP | `0.60` |
| under `$300` | Gold, NAS100 | `0.85` (A+ only) |
| `$300+` | every symbol | `0.60` |

Broker names are normalised for model/macro/COT lookup while orders keep the
broker's own string: `GOLD`, `GOLD#`, `XAUUSDm`, `XAUUSD.pro` all map to
`XAUUSD`; `NAS100`, `US100`, `USTEC`, `NAS100m` map to `NAS100`;
`EURUSD.a`, `GBPJPY_raw` collapse to the six-letter pair. Routing uses
`core/symbols.py`, so adding a broker's suffix does not break a model.

### Sizing and management

- Lot size comes from `calculate_dynamic_lot`: balance x `FLIP_QUANT_RISK_PERCENT`
  over the D1 ATR stop, floored to the broker step and **clamped up to the
  broker minimum**. A `$25` account still trades `0.01`; it never skips.
- As balance grows the same formula scales the lot automatically.
- Entry places a symmetric ATR barrier (`FLIP_SWING_SL_ATR` / `TP_ATR`).
- 40% is banked at 35% of the barrier, the stop moves to break-even, then an
  ATR trail arms at `1R`. A runner extends to `FLIP_SWING_EXTEND_ATR` when the
  model still leans the same way. Re-confirmed scale-ins add at most
  `FLIP_SWING_MAX_LEVELS`.
- A D1 model flip against an underwater basket closes it as `swing_reversal`.

The decision is published under `swing` in `state.json`: `w1_bias`, `h4_bias`,
`cot_z`, model source, `capital`, `confluence` votes and the active `plan`.

---

## Cost and visibility

- **Public repository:** GitHub Actions is free, including Windows runners.
  The catch is that the source and `state.json` are public. The dashboard
  login and repository secrets still protect credentials.
- **Private repository:** Windows runners bill at **2x** minutes. Continuous
  operation is not free; use a Windows VPS or a self-hosted runner.
- The bot's account name, balance, positions and actions appear in
  `state.json`. If that must stay private, use a private repo plus a VPS.

Cheap **Linux** VPS options for true 24/7 (2026 pricing): Hetzner CX22 around
€3.79/mo for 2GB, Contabo VPS S around €5.50/mo, Netcup VPS 1000 around
€4/mo. Choose **x86_64**, not ARM: the MT5 Wine image does not support ARM.
See [`deploy/vps/linux/README.md`](deploy/vps/linux/README.md) for the
one-command bootstrap.

---

## MT5 on a Windows runner

The workflow does four things that matter:

1. Downloads `mt5setup.exe` and runs it with `/auto`.
2. Writes a startup config:

```ini
[Common]
Login=...
Password=...
Server=...
KeepPrivate=1
NewsEnable=0

[Experts]
AllowLiveTrading=1
Enabled=1
Api=0
Account=0
Profile=0
```

`AllowLiveTrading=1` and `Enabled=1` enable automated trading.
`Api=0` enables trading through the external Python API. Without it,
`terminal_info().tradeapi_disabled` is true and every order is rejected.

3. Starts `terminal64.exe /config:C:\mt5\start.ini` and waits.
4. Runs the bot, which verifies `terminal_info().trade_allowed`. If AutoTrading
   is off, the bot sends `Ctrl+E` itself, re-checks, and then fails loudly if
   the toggle could not reach the window.

GitHub-hosted Windows runners do not always provide an interactive desktop
session. If `trade_allowed` stays false, the fix is a self-hosted Windows
runner or a VPS with an interactive session. The bot never pretends to trade.

The startup file contains the password and is deleted in an `always()` cleanup
step. The runner is ephemeral, but do not upload that file as an artifact.

---

## Dashboard

### Generate the master password

```bash
pip install -r requirements.txt
python scripts/generate_auth.py --write
```

This writes `.streamlit/secrets.toml` with a bcrypt hash and a random cookie
key. It never stores the plaintext password. Add the `[github]` section:

```toml
[github]
token = "github_pat_..."
owner = "your-github-name"
repo = "ultimate-flipper-bot"
workflow = "mt5_bot.yml"
ref = "main"

[branding]
company_name = "Ultimate Flipper"
tagline = "AI-assisted MT5 execution"
whatsapp_number = "+254727971091"
# telegram_url = "https://t.me/your_group_name"
logo_path = "assets/logo.svg"
```

The token needs, scoped to this one repository:

- **Contents: read** — read `state.json`
- **Actions: read and write** — dispatch the workflow and list runs

A fine-grained PAT is enough. Do not reuse a broad classic token.

The dashboard ships with a local AI-trading background
(`assets/ai-trading-bot.jpg`) and a brand mark (`assets/logo.svg`). Both are
committed, so Streamlit Cloud does not hotlink an external image. Replace
`assets/logo.svg` or point `logo_path` at your own file to use a company logo.
The Telegram button stays hidden until `telegram_url` is set.

### Run locally

```bash
streamlit run dashboard.py
```

Open the URL, enter the master password, and the control room loads.

### Deploy to Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with the GitHub account that owns
   this repository. Grant the `repo` OAuth scope so Streamlit can read the
   private repository.
2. Create app -> **Yup, I have an app**.
3. Repository: `mwendajames030-wq/ultimate-flipper-bot`
4. Branch: `main`
5. Main file: `dashboard.py`
6. Choose a custom subdomain, for example `ultimate-flipper`.
7. Open **Advanced settings** -> Python `3.11` or `3.12`.
8. Paste the full contents of `.streamlit/secrets.toml` into the Secrets panel.
   Keep the `[auth]`, `[github]` and `[branding]` sections.
9. Deploy and wait for the build.
10. In GitHub repo **Settings -> Secrets and variables -> Actions -> Variables**,
    add `DASHBOARD_URL` with the final `https://....streamlit.app` URL.

The `.github/workflows/keepalive.yml` workflow visits the app every 6 hours.
Community Cloud hibernates apps after 12 hours without traffic, so the ping
keeps the dashboard awake even when Termux is closed. You can also use
UptimeRobot as a second monitor.

The dashboard reads `state.json` from GitHub, so it works from anywhere. It
does not need MT5 installed.

### What the dashboard shows

- Branded header with the local AI trading background, logo, WhatsApp contact
  and optional Telegram group link
- Mode pill: live, dry run, simulate, check, halted
- Last run status, run kind (trade or check), and staleness
- MT5 connection card: verified login, server, balance, equity, leverage,
  terminal build, symbol spreads, and AutoTrading/API warnings
- Equity, balance, floating P/L, daily drawdown, basket count, open volume
- Equity curve from `state.json` history
- Candlestick chart with weighted average entry and basket TP
- RSI subplot with the timeframe's own period and bands
- Active baskets and every position
- Recent actions (opens, TP updates, grid skips, breaker, errors)
- Workflow run history with links

### Dispatch panel

- **Repository secrets (recommended):** sends `symbols`, `dry_run` and `action`.
- **Enter credentials:** sends login, password and server as workflow inputs.
  The panel warns that those inputs are visible in run metadata.
- **Verify login:** dispatches `action=check`. It logs in, validates symbols and
  market data, and writes the result to the MT5 connection card without placing
  an order.

The dashboard uses `.streamlit/secrets.toml` for the optional `[branding]`
section. If `telegram_url` is blank, the Telegram button is hidden. WhatsApp
defaults to `+254727971091` and can be overridden with `whatsapp_number`.

`FLIPPER_DEV_NO_AUTH=1` bypasses auth for local UI work. It prints a red warning
and must never be used on a deployed instance.

---

## Android app and control agent

The phone client is a signed, sideloadable APK with two modes.

**AGENT** talks to a small control agent running beside the bot. The agent owns
`main.py`, so **START**, **STOP** and **FLATTEN** act on the real process.

**GITHUB** talks to GitHub Actions directly:

- **PROFILE** selects `SCALP`, `INST` or `SWING`. `SWING` dispatches all eight
  quant symbols (`GOLD,GBPJPY,USDJPY,AUDUSD,NZDUSD,USDCAD,US100,EURGBP`);
  the runner resolves `US100` to the broker's native index symbol. Other
  profiles keep the single-symbol `GOLD` stream.
- **START** dispatches `.github/workflows/mt5_bot.yml` with `action=trade`,
  `dry_run=false`, the selected profile, and the MT5 login/password/server
  from the setup screen.
- **STOP** fetches active runs from
  `/repos/{owner}/{repo}/actions/runs?status=in_progress`, finds the
  `mt5_bot.yml` run, and cancels it with the exact endpoint
  `POST /repos/{owner}/{repo}/actions/runs/{run_id}/cancel`.
- The dashboard polls `state.json` every five seconds and shows `P(up)`,
  regime, basket average, total volume, drawdown, and pending orders.
- The PAT, MT5 password and agent token are encrypted with AES-GCM in the
  Android Keystore. No secret is stored in plaintext preferences.

`workflow_dispatch` inputs are **not secret** in GitHub's event payload. Leave
the app's three MT5 fields blank to use the `MT5_LOGIN`, `MT5_PASSWORD` and
`MT5_SERVER` repository secrets. Filling them overrides the secrets for that
dispatch and exposes them in run metadata, so use that only with a throwaway
demo account.

`keep_alive.yml` runs on `0 */5 * * *` with the `BOT_PAT` secret. It exits
without doing anything while `mt5_bot.yml` is disabled in the Actions UI, so
the workflow is the single manual kill switch. Once enabled, keep-alive checks
`mt5_bot.yml` for `in_progress` and `queued` runs and dispatches a fresh block
only when the bot is idle. `mt5_bot.yml` keeps its own five-hour schedule as a
second trigger; the concurrency group makes a duplicate dispatch harmless.

- APK source: `android/` (Java + WebView, no Gradle required).
- Agent source: `agent/` (Python standard library, no pip installs).
- Mobile panel: served by the agent at `http://<host>:8080/m`.
- Pairing: the agent prints a token at boot; paste it with the host URL.

Build on Termux:

```bash
cd android
./make-keystore.sh                 # once, keep ~/.flipper-android safe
ANDROID_JAR=$HOME/android-sdk/android.jar ./build.sh
adb install -r UltimateFlipper.apk # or tap the file in Downloads
```

For a personal build that opens straight into the GitHub dashboard, create a
gitignored `android/local.properties` before building:

```properties
owner=your-github-user
repo=ultimate-flipper-bot
pat=your-fine-grained-token
```

`build.sh` turns those values into a compile-time default and writes only to
the APK you name. The public APK stays free of credentials. Prefer a
fine-grained token limited to this repository with **Actions: read/write** and
**Contents: read**.

Run the agent on the trading host:

```bash
cd /root/flipper
AGENT_PORT=8080 python3 -m agent.agent
```

On the Altare Wine layout, `deploy/vps/linux-native/start-all.sh` starts Xvfb,
MT5, the state publisher and the agent with the correct `WINEPREFIX`,
`DISPLAY`, `WINEDLLPATH`, `BOT_WINE` and `BOT_PYTHON`. See
[`agent/README.md`](agent/README.md) for the API, security notes and an HTTPS
tunnel recipe.

---

## State file

`state.json` is written atomically after every run and committed by the
workflow with `[skip ci]`.

```json
{
  "schema_version": 1,
  "updated_at": "2026-12-05T12:00:00+00:00",
  "mode": "live",
  "engine": "ofi",
  "total_volume": 0.07,
  "ai": {
    "probability": 0.71,
    "entropy": 0.42,
    "regime": "TREND",
    "samples": 118,
    "window": 50,
    "weights": [0.1, 2.2, 0.5, 0.4, 0.0],
    "entropy_limit": 0.85
  },
  "pending_orders": [],
  "account": {
    "login": "****1234",
    "server": "Broker-Demo",
    "balance": 10000.0,
    "equity": 10042.0,
    "margin": 210.0,
    "margin_free": 9832.0,
    "profit": 42.0,
    "currency": "USD",
    "leverage": 100
  },
  "daily": {
    "date": "2026-12-05",
    "start_equity": 10000.0,
    "peak_equity": 10042.0,
    "drawdown_pct": 0.0,
    "halted": false,
    "halt_reason": "",
    "halt_time": null
  },
  "baskets": [
    {
      "symbol": "BTCUSD",
      "direction": "BUY",
      "levels": 3,
      "volume": 0.07,
      "avg_entry": 88400.0,
      "last_entry": 88200.0,
      "tp": 88420.0,
      "profit": -12.4,
      "positions": []
    }
  ],
  "symbols": {
    "BTCUSD": {
      "price": 88310.0,
      "rsi": 24.1,
      "atr": 180.0,
      "signal": {"direction": "BUY"},
      "chart": []
    }
  },
  "actions": [],
  "history": [],
  "last_run": {
    "status": "ok",
    "kind": "trade",
    "error": null,
    "started_at": "2026-12-05T11:59:00+00:00",
    "finished_at": "2026-12-05T11:59:08+00:00",
    "duration_ms": 8000
  },
  "check": {
    "status": "ok",
    "error": null,
    "checked_at": "2026-12-05T11:58:00+00:00",
    "account": {"login": "****1234", "server": "Broker-Demo", "balance": 10000.0, "equity": 10000.0, "currency": "USD", "leverage": 100},
    "terminal": {"connected": true, "trade_allowed": true, "tradeapi_disabled": false, "build": 4755},
    "symbols": {"BTCUSD": {"signal": {"direction": "BUY"}, "tick": {"bid": 88300.0, "ask": 88320.0}}},
    "dry_run": false
  },
  "config": {}
}
```

No password or full login is stored. The account login is masked to the last
four digits.

---

## Operations

### Stop trading now

- Set the `DRY_RUN` repository variable to `true`, or
- disable the workflow in the Actions tab, or
- cancel the queued/running workflow.

Open positions stay open until the basket TP, the circuit breaker, or a manual
close in MT5.

### Reset a circuit breaker

It resets automatically at the next UTC day. To reset sooner, edit
`state.json`:

```json
"daily": {
  "halted": false,
  "halt_reason": "",
  "halt_time": null
}
```

Commit and push. The next run sees the reset. Only do this after understanding
why the breaker fired.

### Rotate credentials

1. Change the MT5 password with the broker.
2. Update the `MT5_PASSWORD` repository secret.
3. Update local `.env` if used.
4. Trigger a dry run.

### Change symbols

Set the `SYMBOLS` variable, for example `BITCOIN,ETHEREUM`. Brokers often use
different names (`BTCUSD`, `BITCOIN`, `BTCUSD.a`). FxPro MT5 calls Bitcoin
`BITCOIN`, and Ethereum `ETHEREUM`. Use the exact Market Watch name. The bot
calls `symbol_select` and records a clear symbol error if it cannot load
candles, while still verifying the login.

### Change risk

Tune `BASE_LOT`, `MARTINGALE_MULT`, `MAX_LEVELS`, `MAX_BASKETS_PER_SYMBOL`,
`SIGNAL_RISK_PERCENT`, `BASKET_RISK_ATR`, `MAX_GLOBAL_VOLUME`,
`GRID_STEP_ATR`, `BASKET_TP_ATR`, and `MAX_DAILY_DRAWDOWN` through repository
variables. Run the simulator and a dry run before changing live values.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `MT5 initialize failed ... -10005` | terminal not running, IPC timeout, wrong user session | increase `MT5_CONNECT_RETRIES`, run `--check`, use a self-hosted interactive runner |
| `AutoTrading is disabled` | `Ctrl+E` could not reach the window | set `AllowLiveTrading=1` and `Enabled=1`, use an interactive session |
| `Python trade API is disabled` | `[Experts] Api=1` or missing | set `Api=0`, restart terminal |
| `symbol_select` false | wrong symbol suffix | use the exact Market Watch name |
| `retcode 10030` | broker rejects the filling mode | bot tries IOC, FOK, then RETURN automatically |
| `retcode 10027` | AutoTrading off | enable AutoTrading, verify `trade_allowed` |
| `retcode 10019` | insufficient margin | lower `BASE_LOT`, raise `MAX_TOTAL_VOLUME` carefully, or add funds |
| `retcode 10018` | market closed | trade a 24/7 symbol or wait for the session |
| dashboard `401` | PAT expired or missing scope | new fine-grained PAT with Contents read + Actions write |
| dashboard `404` on state | no `state.json` yet | dispatch once, then refresh |
| dashboard login loop | cookie key changed or cookies stale | clear site cookies, keep one stable `cookie.key` |
| `ModuleNotFoundError: MetaTrader5` | running on Linux/Termux | runtime is Windows-only; tests and simulator do not need it |
| state push conflict | two runs wrote at once | concurrency should prevent it; the commit step rebases and retries |
| schedule stops | GitHub disables schedules on inactive repos | re-enable the workflow; push a commit |
| run delayed | GitHub cron backlog | the block self-dispatches a successor; check `handoff` lines in the log |
| `Handoff dispatch failed: HTTP 403` | token cannot dispatch | grant Actions: write to the PAT, or rely on the automatic `GITHUB_TOKEN` fallback |

Logs are uploaded as the `flipper-<run_id>` artifact and written to
`logs/flipper.log`.

---

## Testing

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q .
```

Coverage:

- Wilder RSI and ATR edge cases
- RSI entry signals (oversold, overbought, neutral, short history)
- Weighted average entry, mixed TPs, basket TP buffers
- Grid step and trigger
- Martingale round-up, max levels, max volume, margin guard
- TP update tolerance
- Daily drawdown, new-day reset, halt persistence
- Atomic state round-trip, corrupt state, history cap, no password key
- Full simulated basket cycle: entry, grid adds, TP close, profit
- Dry run places no orders
- Circuit breaker flattens and halts
- Halted state skips trading
- Native client connect, AutoTrading guard, Python API guard, order filling retry, SLTP modify, close, close-all magic filter
- Simulator positions marked to market
- GitHub dispatch payload, base64 state decode, 404 handling, API errors
- Workflow YAML: triggers, Windows runner, MT5 install, `Api=0`, masking,
  continuous `--max-seconds`, live state sync, state persistence, artifacts, cleanup

The test suite does not import `MetaTrader5`, `streamlit`, `plotly` or
`streamlit-authenticator`.

---

## Notes and limits

- The bot is a **Martingale grid**. Adding to a losing basket increases size
  and drawdown. The 30% breaker and the volume cap are the hard stops. Test on
  a demo account first.
- The dashboard is a control surface, not a broker. It cannot close a position
  directly; it dispatches the workflow, and the workflow trades.
- `state.json` is committed to the repository. The repository is currently
  public, so account name, balance, positions and actions are visible. Use a
  private repo plus a VPS if that must stay private.
- The workflow installs MT5 on every hosted block. A self-hosted Windows
  runner removes that startup cost and the 6-hour job cap.
- The simulator is deterministic for tests, not a backtest. It proves the
  plumbing and the basket math, not future profitability.
- One basket per symbol is expected. If manual trades create the opposite
  direction, the bot manages the older basket and leaves the other alone.
