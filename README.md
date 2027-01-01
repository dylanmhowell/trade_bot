# Dillybar's Value Area Trade Bot

Live / replay / test harness for an MNQ value-area strategy, with a dark React dashboard and optional TopstepX (ProjectX Gateway) order routing.

**Not financial advice.** Paper/sim first. Live orders can lose real money.

## What it does

- Builds a developing **value area** (POC / VAH / VAL) from RTH ticks
- Arms after a POC cross, then enters on a **VAH** (short) or **VAL** (long) cross
- Switch **MNQ / MES** in the UI:
  - **MNQ**: stop 60pt ($120/lot), push +25pt, $0.50/tick
  - **MES**: stop 12pt ($60/lot), no push, $1.25/tick
  - **TP1**: `0.75 ×` mean of prior **5** sessions' **ATR(14) on 15m RTH** (instrument-native). Enter 5d ATR manually if history isn't available.
  - **BE@TP1**, **no Friday**, 2 lots
- In **Live** mode, rests broker limit TPs + a stop on entry, syncs to Topstep positions, and can reclaim a stolen API session

All session rules and UI times are **US/Eastern**.

| Window | Eastern |
| --- | --- |
| RTH | 09:30–16:00 |
| Entries | 10:15–15:00 |
| Flatten | by 16:00 |

POC distance filter: VA trigger must be ≥ **30 points** from POC on MNQ (**6 points** on MES).

## Modes

| Mode | Purpose |
| --- | --- |
| **Test** | Random-walk ticks + sample VA (no broker) |
| **Replay** | Historical RTH ticks from `output/sessions/*.npy` |
| **Live** | Topstep quotes/trades + optional real orders |

## Quick start

### 1. Python backend

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install fastapi uvicorn httpx numpy numba pydantic-settings signalrcore python-dotenv
```

Copy env template and fill in Topstep credentials (for Live):

```bash
cp .env.example .env
```

Run the API (serves WebSocket + REST on port **8000**):

```bash
python main.py
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** (Vite proxies `/api` and `/ws` to the backend).

### 3. Topstep Live setup

1. Create an API key in TopstepX settings.
2. Set in `.env`:
   - `TOPSTEP_USERNAME`
   - `TOPSTEP_API_KEY`
3. Practice/sim accounts usually need:
   - `TOPSTEP_CONTRACT_LIVE=false`
4. Optional: pin `TOPSTEP_ACCOUNT_ID` and/or `TOPSTEP_CONTRACT_ID`.
5. `TOPSTEP_ENABLE_ORDERS` defaults to `false` (stream/dry-run only); set `TOPSTEP_ENABLE_ORDERS=true` to place broker orders when the strategy fires.

See `.env.example` for the full list.

## Using the dashboard

1. Choose **Test**, **Replay**, or **Live**.
2. **Start strategy** / **Start replay**.
3. Watch **Rules** pills (VA seeded, entry window, armed, broker sync, Topstep session).
4. In a live trade you’ll see Entry / TP1 / Runner TP / Stop on the chart.
5. Drag **Runner TP** to amend the resting limit (and the engine target).
6. **Sync broker** reconciles local state with Topstep open size.
7. **Close all positions** cancels working orders and flattens.

Live diagnostics append to `output/live/YYYY-MM-DD.log`.

### Shadow strategies

The **Shadow** bar at the bottom of the dashboard shows the daily simulated P&L and trade count for the two strategies that are not currently selected. Each uses its default risk. The bar uses recorded live ticks for the current or latest regular session, and follows replay progress during a replay. **Details** lists the simulated trades.

Shadow calculations run in separate background processes, place no orders, and do not modify live ATR history. Completed live-day results are cached in `output/live/shadow/`. If recording started after the open, the bar marks the day as **Partial data**.

## Important Topstep notes

- Topstep allows **one concurrent session**. Logging into the Topstep chart can kick the bot (and the reverse). Prefer watching this UI while the bot runs.
- The bot detects a lost session, plays an alert, and tries to **re-login** (which can kick the chart again).
- Turn off account-level auto take-profit / flatten rules that fight the strategy (e.g. a blanket $120 TP).
- After exits, the bot cancels open orders so leftover brackets don’t fire later.

## Replay data

Replay reads session files under `output/sessions/` (see `manifest.json`). Those artifacts are gitignored; generate them with the convert/backtest scripts in this repo if you need history locally. Longer research sets live under `output/datasets/` (tick / ohlcv-1s).

### Day features (IB / ATR)

Build a one-row-per-RTH-day CSV for idea screens (IB range, IB break high/low/both, 5m & 15m ATR). Works from session folders or the long 1s parquet:

```bash
python day_features.py --sessions output/datasets/tick_2026-06-15_to_2026-09-10
python day_features.py --parquet data/raw/NQ.parquet --out output/day_features_nq.csv
```

### Research charts and data tools

With the Vite development server running, open **http://localhost:3000/trade-days.html** to review the best and worst MNQ trading days, or **http://localhost:3000/tick-vs-1s.html** to see the historical July 31, 2026 comparison between tick and one-second data.

Regenerate the trading-day chart from the current datasets:

```bash
python run_mnq_tick_all_staleva.py
python export_extreme_trade_days.py
```

Pass `--sessions <directories>` to the first command to choose specific MNQ datasets.

Compare tick data with one-second bars:

```bash
python downsample_sessions_to_1s_ohlc.py --sessions output/datasets/tick_2026-06-15_to_2026-09-10
python compare_tick_vs_1s_ohlc.py --ticks output/datasets/tick_2026-06-15_to_2026-09-10
```

`downsample_sessions_to_1s.py` creates close-only one-second data, and `convert_databento_ohlcv.py` converts Databento OHLCV-1s files (requires `pip install databento`). `analyze_red_days_atr.py` and `diag_2025_vs_2026.py` analyze losing days, volatility, and differences between datasets. Run any of these scripts with `--help` for input and output options.

## Repo layout

| Path | Role |
| --- | --- |
| `main.py` | FastAPI app, strategy engine, Topstep REST/order routing |
| `topstep_live.py` | SignalR market hub + developing VA |
| `live_log.py` | Live session diagnostic log |
| `config.py` | Settings from `.env` |
| `frontend/` | Vite + React dashboard |
| `day_features.py` | Per-day IB / ATR feature table for idea screens |
| `sweep.py` / `backtest_va.py` | Offline research / variants |

## Safety

- Keep `.env` private; never commit API keys.
- Start with **Test** / **Replay**, then Live with `TOPSTEP_ENABLE_ORDERS=false`, then enable orders on a practice account.
- You are responsible for risk limits, contract month rolls, and prop-firm rules.

## License

MIT — see [LICENSE](LICENSE).
