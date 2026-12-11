# Ultimate Flipper control agent

The agent is the bridge between the Android app and the trading host. It owns
the bot process, stores the MT5 credentials, and serves a mobile control panel.

```
Android app ──HTTPS/HTTP──> agent (port 8080) ──spawn──> main.py --live
                                  │                        │
                                  │                        └── MetaTrader 5 (Wine or native)
                                  ├── state.json
                                  └── logs/flipper.log
```

The agent is pure Python standard library. No pip install, no framework, no
database. It runs on a bare Ubuntu/KVM host, in Termux, or inside the Altare
proot sandbox.

## Run it on the trading host

Native Python host (MT5 installed for Windows Python, agent for Linux Python):

```bash
cd /root/flipper
AGENT_HOST=0.0.0.0 AGENT_PORT=8080 python3 -m agent.agent
```

Wine host (the current Altare layout):

```bash
export WINEPREFIX=/root/mt5rootfs/opt/wineprefix
export DISPLAY=:99
export WINEDLLPATH="$(find /root/mt5rootfs/opt/wine-stable -type d -name x86_64-unix | head -1):$(find /root/mt5rootfs/opt/wine-stable -type d -name x86_64-windows | head -1)"
cd /root/flipper
BOT_WINE=/root/mt5rootfs/opt/wine-stable/bin/wine64 \
BOT_PYTHON='C:\Python311\python.exe' \
python3 -m agent.agent
```

On boot the agent prints the pairing token and writes it to
`agent/runtime.json` (mode 0600). `agent/pairing.txt` is reserved for a copied
token if you add one.

`deploy/vps/linux-native/start-all.sh` starts Xvfb, MT5, the state publisher and
the agent in the right environment. The agent then owns the bot.

## Pair the app

1. Install `android/UltimateFlipper.apk`.
2. Enter the agent URL, e.g. `http://203.0.113.10:8080` or
   `http://192.168.1.10:8080` on the same Wi-Fi.
3. Paste the token printed by the agent.
4. Press **CONNECT**.

The app remembers the URL and token. **SETUP → CHANGE SERVER / UNPAIR** clears
them.

## API

All routes except `/health`, `/m` and `/api/pair` need
`Authorization: Bearer <token>`.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness |
| GET | `/m` | mobile panel |
| POST | `/api/pair` | `{"token": "..."}` |
| GET | `/api/status` | bot state, account, trimmed state |
| GET | `/api/state` | full `state.json` |
| GET | `/api/config` | masked configuration |
| POST | `/api/config` | update MT5 / settings / autostart |
| POST | `/api/start` | start `main.py --live` |
| POST | `/api/stop` | stop the bot process group |
| POST | `/api/flatten` | close all positions, reset the daily breaker |
| GET | `/api/logs?lines=200&source=bot` | `bot`, `out` or `agent` |

The API only accepts whitelisted bot settings. It can never be used to set
`PATH`, `LD_PRELOAD`, `WINEPREFIX` or any other process environment variable.

## Configuration

`agent/runtime.json` (0600, gitignored):

```json
{
  "token": "pairing-token",
  "mt5": {"login": "...", "password": "...", "server": "...", "path": "", "portable": false},
  "settings": {"SYMBOLS": "BITCOIN", "TIMEFRAMES": "M1,M5,M15,M30,H1,H4"},
  "autostart": true,
  "started_at": 0
}
```

On the first boot the agent imports `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`,
`MT5_PATH`, `MT5_PORTABLE` and the whitelisted strategy keys from `.env`, so the
existing VPS install does not need to be retyped.

## Security

- Bind to `127.0.0.1` and use an SSH tunnel when you only need local access.
- For phone access over the internet, put the agent behind HTTPS. A Cloudflare
  Tunnel is the easiest option because it needs no open inbound port:

  ```bash
  cloudflared tunnel --url http://127.0.0.1:8080
  ```

  Use the printed `https://...trycloudflare.com` URL in the app. Quick tunnels
  get a new URL on every restart; a named tunnel is stable.
- The token is the only credential the app holds. Rotate it by deleting
  `agent/runtime.json` and restarting the agent.
- `runtime.json` holds the MT5 password in plaintext with mode 0600. Keep the
  host account private. For a shared host, use full-disk encryption.

## Android build

The APK is built on Termux without Gradle:

```bash
cd android
./make-keystore.sh      # once; keep ~/.flipper-android/ forever
python3 make-icon.py    # regenerate icons
ANDROID_JAR=$HOME/android-sdk/android.jar ./build.sh
```

`build.sh` uses `aapt2`, `javac`, `d8` and `apksigner` from Termux. The signed
APK lands at `android/UltimateFlipper.apk`. The signing key lives outside the
repo; updates must use the same key.
