# Decisions

Log every material project decision here with the **why**, so future work (and agents) can stay consistent without rediscovering context.

Format:

```
| N | YYYY-MM-DD |
**Short title.**
Reasoning and consequences in a short paragraph.
```

Append new decided items under **Decided** with the next integer. Put unfinished ideas under **Proposed**.

---

## Decided

| 1 | 2026-11-28 |
**NinjaTrader exports are UTC, not Central.**
Afternoon CVD / session windows that assumed CT were wrong. Load and filter RTH in Eastern from UTC timestamps (`analyze_cvd_va --tz utc`, RTH-only). Re-runs after this fix are the trustworthy ones.

| 2 | 2026-11-28 |
**Prove the strategy on tick data; bar VA is not close enough for claims.**
Jul-31 showed 1s-path + tick VA ≈ pure tick, while 1s-built VA invented phantom entries. Non-tick / TV-style VP is fine for screenshots or rough screens only. Prioritize multi-year MNQ (and MES) ticks; hold out OOS after rules freeze.

| 3 | 2026-11-28 |
**Skip reclaim→retest entries after leaving the value area.**
If price prints through VAL (long-armed) or VAH (short-armed) without a fill, disarm. Re-arm only via a fresh POC cross (other side). Stops “outside → back in → re-cross” setups that often appear when the 10:15 window (or a gap) missed the first pierce. Implemented in `sweep.simulate` and live `main.py`.

| 4 | 2026-11-28 |
**Champion TP1 uses 15m ATR, not 5m.**
TP1 = 0.75 × mean of prior 5 RTH sessions’ ATR(14) on 15-minute bars, clamped to instrument min/max. Optional manual 5d ATR override for live. Session developing Wilder ATR(14) is shown on the dashboard for comparison only — it does not size TP1 unless wired that way later.

| 5 | 2026-11-28 |
**Live late-start VA is seeded from 1s OHLC history, not ticks.**
`_seed_live_value_area` pulls Topstep 1s bars (1m fallback) from 09:30 ET → now, then continues on live ticks. Entries stay disabled until seed finishes. For the most accurate developing VA, start the strategy at or before RTH open so the whole profile is tick-built.

| 6 | 2026-11-28 |
**Research charts that must survive Pi-hole / IDE canvas issues go on localhost Vite.**
Cursor canvases are local IDE previews (not the Vite app); failures were compile/worker issues. Durable research UIs live under `frontend/` (e.g. `tick-vs-1s.html`, `trade-days.html`) with no Google Fonts dependency. Vite proxy targets `127.0.0.1:8000` (IPv4) because uvicorn binds there and Windows `localhost` can resolve to `::1`.

| 7 | 2026-11-30 |
**Project decisions are recorded in `docs/DECISIONS.md`.**
Same pattern as a friend project log: numbered decided items with date + why, plus a proposed section. Agents and humans should read this before changing strategy geometry, data assumptions, or live seeding behavior, and append when a new decision sticks.

| 8 | 2026-11-30 |
**Persist live RTH ticks and prefer them when reseeding VA.**
Append prints to `output/live/ticks/{instrument}/{day}.bin`. On live start, rebuild VA from stored ticks first; use Topstep 1s/1m bars only for the gap before the first stored tick (or the full open→now window if no file). Same store exports to session `.npz` for backtests (`python live_tick_store.py export --day …`). Avoids losing tick-accurate VA across Cursor/API restarts mid-session.

| 9 | 2026-12-01 |
**Live value area starts at 09:30 ET. Tick files may include the full clock.**
Supersedes the RTH-only persistence part of #8. Starting the bot before the cash open must not fold pre-market prints into POC/VAH/VAL. `_process_live_trade` updates the developing profile only from 09:30–16:00 ET; a restart still seeds from that same window. Every print, including outside RTH, is still appended to the live tick store so later backtests can use the overnight tape.

| 10 | 2026-12-01 |
**Auto-start live mode at 7:15 local (9:15 ET) every day the PC is already on.**
A Windows task runs `start_live_day.py`, which launches `main.py` if port 8000 is down and then POSTs live start. It does not wake the machine. ATR and the rest of the live defaults stay whatever is already configured (manual ATR file included). Friday still blocks new entries via the existing no-Friday rule.

| 11 | 2026-12-02 |
**A TP1 scale-out must not market-close the runner.**
The resting TP1 limit often fills before the engine sends its own partial close. Closing whenever the broker still has at least one contract then flattens the runner. After the engine has booked the leg, market out only the contracts still open above the engine's remaining size. A failed partial close does not fall back to closing the whole position.
| 12 | 2026-12-01 |
**Live max drawdown follows the Topstep combine, not the intraday peak.**
The dashboard number is the worst gap between account equity (cash plus open P&L) and max(starting balance, highest prior end-of-day close). A profitable tick today does not raise that basis; the basis moves only after a daily close. Replay and backtests still use their own session peak-to-trough.

| 13 | 2026-12-01 |
**Two realized drawdowns: day-open, and highest prior close.**
Supersedes the single equity figure in #11. While trading, "Day drawdown" is the worst drop in account cash from the balance at the start of that day. Open P&L does not count. "Prior close" is the worst cash gap versus max(starting balance, highest prior end-of-day close). Sweeps report the same pair as `max_day_start_dd` and `max_close_dd`. The older intraday peak-to-trough stays in `max_daily_dd` / `max_eod_dd`.

| 14 | 2026-12-02 |
**Live daily P&L comes from today's Topstep fills.**
The engine's daily total starts at zero on every process start, so a restart hid trades already closed at the broker. While live, the card is today's Topstep profitAndLoss minus fees and commissions, plus the engine's open P&L. Replay still uses the engine total.

| 15 | 2026-12-07 |
**Prior-day value and range are a label, saved at the cash close.**
If the bot is still running at 16:00 ET it stores that session's VAH, VAL, high, and low for the next session. The dashboard compares the next 09:30 open to those levels and shows two different days: outside yesterday's value but still inside yesterday's high/low, or outside the prior day's range entirely. The label does not change entries or size. A manual entry covers mornings the bot was off at the close. The open only counts from a print in the first two minutes of RTH, so a late start cannot treat a later price as the open.

| 16 | 2026-12-08 |
**Entries can be paused without stopping the session.**
Pause blocks new orders only. Ticks, the value area, arm checks, and exits on an open trade keep running. A trigger that prints while paused is logged and not filled; the next entry needs a fresh cross after resume. The flag lives on the running process and starts off after a restart.

| 17 | 2026-12-11 |
**Three selectable strategy modes: Value Area, Combine VWAP, and XFA Breakout.**
Multi-year 1s-bar testing on NQ (2010–2026, IS 2010–2021 / OOS 2022–2026) showed breakout/trend geometry with ATR-scaled dollar-risk sizing outperforms fading across regimes, and Topstep's $50 Combine (50% consistency rule) vs. $150 XFA ($2k EOD MLL, uncapped upside) reward two different profiles. The bot now exposes three selectable modes (`GET/POST /api/strategy/mode`, persisted to `output/live/strategy_mode.json`): `value_area` (unchanged live champion), `combine_vwap` (RTH VWAP ±1.5σ trade-through breakout, 1.0× ATR5 stop, 1.5× ATR5 TP, max 2 trades/day, $1,450 daily profit cap, Fridays on), and `xfa_breakout` (30m TPO VA breakout aligned with RTH VWAP & 15m slope, 1.0× ATR5 stop, BE + VWAP trail after +1R to 16:00 ET, +1.5R 0.5× house-money pyramid raising unified stop to +0.5R before 14:00 ET). Live seeding populates VA, VWAP, and 30m TPO together from stored ticks and Topstep 1s bars.

| 18 | 2026-12-11 |
**Always collect live ticks while `main.py` is running and CME futures are open.**
Previously, prints were only persisted to `output/live/ticks/{instrument}/{day}.bin` while the strategy was started in live mode. A background tick collector now starts with FastAPI's lifespan and records `GatewayTrade` prints during CME Globex hours (Sun 18:00 ET → Fri 17:00 ET, pausing for the Mon–Thu 17:00–18:00 ET maintenance break) regardless of whether the strategy is stopped, paused, or running a replay/test. It yields cleanly (flushing and closing its `LiveTickStore` and SignalR hub) before live strategy mode takes over or an instrument switch runs, preventing duplicate ticks and Topstep token conflicts, and resumes automatically when live mode stops. Status is exposed at `GET /api/tick-collector` and shown in the dashboard header; toggleable via `ENABLE_BG_TICK_COLLECTOR` in `.env`.

| 19 | 2026-12-11 |
**`atr_daily.json` overrides same-day-only manual ATR; fix XFA tick touch-disarm; lower Combine default risk.**
Late 2026 tick testing + a 3,616-session (2010–2026) NQ study showed three issues: (1) a stale `atr_manual.json` (55 pt) stayed active across days and overrode rolling 5-day `atr_daily.json` (85–111 pt in Dec 2026), making stops too tight; `atr_daily.json` now takes priority whenever 5+ sessions exist, and manual ATR is date-stamped (`date: YYYY-MM-DD` ET) so it applies only as a fallback on the day it is set (never leaking across days or into historical replays). (2) `XFA Breakout` disarmed on the exact touch tick (`price >= tpo.vah` / `<= tpo.val`) and required a 2-tick jump (`prev_price < vah and price > vah`), missing almost every tick-by-tick breakout; it now triggers on `price > prev_tpo_vah` / `< prev_tpo_val` while armed and disarms only strictly outside VA. (3) `Combine VWAP` default risk is lowered from scale 3 ($500 MNQ, 26.8% 16-yr $50k Combine pass rate) to scale 2 ($350 MNQ, 35.7% pass rate); keeping Trade #2 after a loss is preserved because cutting it halved 16-year profit (+171R → +85R).

| 20 | 2026-12-11 |
**Floor XFA Breakout pyramid add size (`floor(base_qty * 0.5)`) for a strict ≥0R house-money floor.**
Previously `max(1, round(base_qty * 0.5))` rounded 3 base lots up to +2 add lots (and added +1 on a 1-lot base), which caused a stop-out at the +0.5R unified floor to lose `-0.5R` instead of scratching at `0R` (seen on Dec 2 & Dec 3, 2026). `pyramid_add_lots()` now floors `base_qty * 0.5` (`1 → 0`, `2 → 1`, `3 → 1`, `4 → 2`, `5 → 2`), guaranteeing ≥0R on the +0.5R unified stop across every lot size.

| 21 | 2026-12-17 |
**Live seed binds `session_date`; None→today must not wipe VWAP/TPO.**
`_seed_live_value_area` already rebuilt RTH VWAP + 30m TPO from stored ticks / Topstep bars, but left `engine.session_date` unset. The first live `on_tick` treated `None → today` as a day roll and called `vwap.reset()` / `tpo.reset()`, so Combine/XFA showed a few-point ±1.5σ band after every restart despite a successful seed log. After seeding, bind `engine.session_date` to the Eastern day, and only clear session-scoped state when rolling from a prior non-None date.

| 22 | 2026-12-27 |
**Keep the Vite development proxy on `localhost:8000`.**
Supersedes only the proxy-address part of #6. The existing network setup works with the dashboard at `localhost:3000` and the proxy forwarding to `localhost:8000`. Research charts remain available as separate Vite pages.

| 23 | 2026-12-27 |
**Show the other two strategies' daily simulated results in a bottom shadow bar.**
Separate background processes simulate the inactive strategies from recorded ticks at each strategy's default risk, following the current replay position when replaying. This lets the user compare strategies without sending orders or changing live trading state. Completed live days are cached separately from live ATR history.

---

## Proposed, awaiting review

| P1 | 2026-11-28 |
**How much tick history is “enough” before calling the edge proven.**
Working bar: ≥1–2 years RTH across regimes for a believable claim; 3+ with locked rules + OOS / walk-forward for a stronger one. Current 2026 slices are develop/stress-test only — not proof. Revisit after more continuous MNQ/MES ticks land.

| P2 | 2026-12-14 |
**Whether DroidSpy cloud levels should ever gate entries or size.**
Dashboard now overlays call/put walls, OI, HVN, and flip from droidspydata.com as visuals only (`GET /api/cloud-levels`). No strategy mode reads them. Revisit only after multi-session observation against MNQ/MES tape.
