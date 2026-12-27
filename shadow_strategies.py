"""Simulated daily results for all strategy modes, isolated from live trading.

A separate worker process reads recorded ticks. It never connects to a broker
and discards every simulated order action.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np

from live_tick_store import DEFAULT_ROOT, EASTERN, RECORD_SIZE, day_path
from strategy_modes import STRATEGY_MODE_ORDER, get_strategy_mode

logger = logging.getLogger(__name__)
TICK_DTYPE = np.dtype([("ts", "<i8"), ("last", "<i4"), ("vol", "<i4")])
SIZE_FIELDS = ("STRATEGY_MODE", "LOTS", "TP1_LOTS", "SIZE_SCALE", "TARGET_RISK_DOLLARS")
SHADOW_DIR = Path("output/live/shadow")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows can reject replacement while the API is reading the file.
            if attempt == 9:
                raise
            time.sleep(0.01)


def read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def session_bounds(day: str) -> tuple[datetime, datetime]:
    d = date.fromisoformat(day)
    return (
        datetime(d.year, d.month, d.day, 9, 30, tzinfo=EASTERN),
        datetime(d.year, d.month, d.day, 16, 0, tzinfo=EASTERN),
    )


def _seek_open(path: Path, day: str) -> int:
    """Return the index of the first tick at or after the regular-session open."""
    try:
        n = path.stat().st_size // RECORD_SIZE
        opened, _ = session_bounds(day)
        lo_ts = int(opened.timestamp()) * 10_000_000
        with path.open("rb") as f:
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                f.seek(mid * RECORD_SIZE)
                stamp = int.from_bytes(f.read(8), "little", signed=True)
                if stamp < lo_ts:
                    lo = mid + 1
                else:
                    hi = mid
            return lo
    except OSError:
        return 0


def _has_rth(path: Path, day: str) -> bool:
    """Check whether a chronological tick file contains any regular-session tick."""
    try:
        n = path.stat().st_size // RECORD_SIZE
        if n <= 0:
            return False
        _, closed = session_bounds(day)
        hi_ts = int(closed.timestamp()) * 10_000_000
        index = _seek_open(path, day)
        if index >= n:
            return False
        with path.open("rb") as f:
            f.seek(index * RECORD_SIZE)
            stamp = int.from_bytes(f.read(8), "little", signed=True)
        return stamp < hi_ts
    except (OSError, ValueError):
        return False


def latest_live_day(instrument: str, now: datetime, root: Path = DEFAULT_ROOT) -> str:
    """Today once its regular session has ticks; otherwise the latest recorded session."""
    now = now.astimezone(EASTERN)
    today = now.date().isoformat()
    if _has_rth(day_path(instrument, today, root), today):
        return today
    folder = root / instrument.lower()
    if folder.exists():
        days = sorted(
            (
                p.stem
                for p in folder.glob("*.bin")
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.stem) and p.stem < today
            ),
            reverse=True,
        )
        for day in days:
            if _has_rth(day_path(instrument, day, root), day):
                return day
    return today


def _noop(*args, **kwargs):
    return None


class _UnusedIndicator:
    vwap_ticks = 0.0
    std_ticks = 0.0
    slope = 0
    poc = 0
    vah = 0
    val = 0

    def add_tick(self, *args, **kwargs):
        return None

    add = add_tick
    reset = add_tick


class ShadowDay:
    """Run independent copies of the existing engine over one day's ticks."""

    def __init__(self, m, instrument: str, day: str, modes=STRATEGY_MODE_ORDER):
        self.m = m
        self.instrument = instrument
        self.day = day
        self.modes = tuple(modes)
        self.opened, self.closed_at = session_bounds(day)
        self.closed = False
        self.first_ts: Optional[datetime] = None
        self.last_ts: Optional[datetime] = None
        self.last_price: Optional[int] = None
        self.ticks = 0

        from topstep_live import DevelopingValueArea

        self.value_area = DevelopingValueArea()
        saved = self._save_globals()
        try:
            m.apply_instrument_profile(instrument)
            self.instrument_config = {
                k: getattr(m, k)
                for k in (
                    "INSTRUMENT", "STOP_TICKS", "TP1_TICKS", "MOVE_BE",
                    "OPP_PULL_TICKS", "NO_FRIDAY", "ATR_MULT", "ATR_LOOKBACK_DAYS",
                    "TP1_MIN_TICKS", "TP1_MAX_TICKS", "MIN_POC_DIST", "TICK_CENTS",
                )
            }
            self.configs = {}
            self.engines = {}
            for mode in self.modes:
                m.STRATEGY_MODE = mode
                scale = int(get_strategy_mode(mode)["default_size_scale"])
                m._apply_size_scale(scale)
                self.configs[mode] = {k: getattr(m, k) for k in SIZE_FIELDS}
                engine = m.KTwoLot60Engine(strategy_mode=mode)
                engine._save_atr_history = _noop
                engine._save_manual_atr = _noop
                engine.session_date = day
                # Skip indicators that this strategy does not use for trading.
                engine.atr_5m = _UnusedIndicator()
                engine._update_atr_bars = _noop
                engine._note_rth_range = _noop
                if mode != "value_area":
                    engine.cvd = _UnusedIndicator()
                else:
                    engine.vwap = _UnusedIndicator()
                if mode != "xfa_breakout":
                    engine.tpo = _UnusedIndicator()
                self._cache_session_timing(engine)
                self.engines[mode] = engine
            self.refresh_atr()
        finally:
            self._restore_globals(saved)

    @staticmethod
    def _cache_session_timing(engine) -> None:
        """Entry windows change only on minute boundaries within one RTH session."""
        original = engine._update_session_state
        last_minute = -1

        def update(ts, is_rth):
            nonlocal last_minute
            minute = ts.hour * 60 + ts.minute
            if is_rth and engine.rth_active and minute == last_minute:
                return
            original(ts, is_rth)
            last_minute = minute

        engine._update_session_state = update

    def _save_globals(self) -> dict:
        keys = set(SIZE_FIELDS) | {
            "INSTRUMENT", "STOP_TICKS", "TP1_TICKS", "MOVE_BE", "OPP_PULL_TICKS",
            "NO_FRIDAY", "ATR_MULT", "ATR_LOOKBACK_DAYS", "TP1_MIN_TICKS",
            "TP1_MAX_TICKS", "MIN_POC_DIST", "TICK_CENTS", "TOPSTEP_SYMBOL_SEARCH",
            "ENABLED_INSTRUMENTS", "BASE_LOTS", "BASE_RISK_DOLLARS",
            "STOP_RISK_DOLLARS", "RISK_STEPS_DOLLARS",
        }
        return {k: getattr(self.m, k) for k in keys}

    def _restore_globals(self, saved: dict) -> None:
        for k, v in saved.items():
            setattr(self.m, k, v)

    def refresh_atr(self) -> None:
        for engine in self.engines.values():
            engine._load_atr_history()
            engine._atr_history = [
                row for row in engine._atr_history if row["date"] < self.day
            ]
            pts, saved_day = self.m._read_manual_atr_entry(self.day)
            engine._manual_atr_pts = pts
            engine._manual_atr_date = saved_day

    def feed(self, stamps, prices, volumes, *, replay: bool = False) -> None:
        if self.closed or len(stamps) == 0:
            return
        m = self.m
        saved = self._save_globals()
        try:
            for k, v in self.instrument_config.items():
                setattr(m, k, v)
            opened = int(self.opened.timestamp()) * 10_000_000
            closed = int(self.closed_at.timestamp()) * 10_000_000
            engines = [
                (engine, self.configs[mode])
                for mode, engine in self.engines.items()
            ]
            g = m.__dict__
            from_100ns = m.from_100ns
            add_profile = self.value_area.add
            needs_profile = "value_area" in self.engines
            single = len(engines) == 1
            if single:
                g.update(engines[0][1])
            for stamp, price, volume in zip(
                np.asarray(stamps).tolist(),
                np.asarray(prices).tolist(),
                np.asarray(volumes).tolist(),
            ):
                if stamp < opened:
                    continue
                if stamp >= closed:
                    self._close(price, from_100ns(stamp).astimezone(EASTERN))
                    break
                ts = from_100ns(stamp).astimezone(EASTERN)
                profile_volume = volume
                if replay:
                    volume = 1 if volume <= 0 or volume > 500 else volume
                else:
                    volume = max(1, volume)
                    profile_volume = volume
                shared_profile = None
                if needs_profile:
                    profile = add_profile(price, profile_volume)
                    if profile:
                        shared_profile = m.Profile(
                            poc=profile[0], vah=profile[1], val=profile[2], timestamp=ts
                        )
                for engine, config in engines:
                    if not single:
                        g.update(config)
                    if shared_profile is not None:
                        engine.profile = shared_profile
                    # Simulated actions are intentionally discarded.
                    engine.on_tick(price, ts, True, volume=volume)
                if self.first_ts is None:
                    self.first_ts = ts
                self.last_ts = ts
                self.last_price = price
                self.ticks += 1
        finally:
            self._restore_globals(saved)

    def _close(
        self, price: Optional[int] = None, ts: Optional[datetime] = None
    ) -> None:
        if self.closed:
            return
        m = self.m
        saved = self._save_globals()
        try:
            for k, v in self.instrument_config.items():
                setattr(m, k, v)
            close_price = price if price is not None else self.last_price
            for mode, engine in self.engines.items():
                for k, v in self.configs[mode].items():
                    setattr(m, k, v)
                if engine.position and close_price is not None:
                    engine._close_all(
                        "session_close", close_price, ts or self.closed_at
                    )
                engine.entries_enabled = False
            self.closed = True
        finally:
            self._restore_globals(saved)

    def close(self) -> None:
        self._close()

    def snapshot(self) -> dict:
        m = self.m
        saved_tick = m.TICK_CENTS
        results = {}
        try:
            m.TICK_CENTS = self.instrument_config["TICK_CENTS"]
            for mode, engine in self.engines.items():
                pos = engine.position
                unrealized = engine._unrealized_cents()
                # Include profit already booked by a partial exit of an open trade.
                partial = pos.gross_pnl_cents if pos else 0
                realized = engine.daily_realized_cents + partial
                results[mode] = {
                    "strategy_mode": mode,
                    "label": get_strategy_mode(mode)["label"],
                    "daily_pnl": (realized + unrealized) / 100.0,
                    "realized_pnl": realized / 100.0,
                    "unrealized_pnl": unrealized / 100.0,
                    "trades": len(engine.daily_trades) + (1 if pos else 0),
                    "position": (
                        "long" if pos and pos.direction == 1
                        else "short" if pos and pos.direction == -1
                        else "flat"
                    ),
                    "risk_dollars": self.configs[mode]["TARGET_RISK_DOLLARS"],
                    "trade_history": [asdict(t) for t in engine.daily_trades],
                }
        finally:
            m.TICK_CENTS = saved_tick
        partial_day = bool(
            self.first_ts
            and (self.first_ts - self.opened).total_seconds() > 120
        )
        return {
            "date": self.day,
            "instrument": self.instrument,
            "ticks": self.ticks,
            "first_tick": self.first_ts.isoformat() if self.first_ts else None,
            "last_tick": self.last_ts.isoformat() if self.last_ts else None,
            "partial_day": partial_day,
            "closed": self.closed,
            "results": results,
        }


def _lower_priority() -> None:
    try:
        if os.name == "nt":
            import ctypes

            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(10)
    except Exception:
        pass


def _live_fingerprint(path: Path, sim: ShadowDay, control: dict) -> str:
    """Identify a completed live session and the inputs used to simulate it."""
    h = hashlib.sha256()
    opened = int(sim.opened.timestamp()) * 10_000_000
    closed = int(sim.closed_at.timestamp()) * 10_000_000
    if path.exists():
        n = path.stat().st_size // RECORD_SIZE
        if n:
            arr = np.memmap(path, dtype=TICK_DTYPE, mode="r", shape=(n,))
            try:
                mask = arr["ts"] >= opened
                relevant = arr[mask]
                after = np.flatnonzero(relevant["ts"] >= closed)
                if len(after):
                    relevant = relevant[: int(after[0]) + 1]
                h.update(relevant.tobytes())
            finally:
                del arr
    engine = next(iter(sim.engines.values()))
    base = Path(__file__).resolve().parent
    for name in (
        "shadow_strategies.py", "main.py", "strategy_modes.py",
        "instruments.py", "topstep_live.py", "backtest_va.py", "cvd.py",
    ):
        h.update((base / name).read_bytes())
    h.update(json.dumps({
        "instrument": sim.instrument,
        "day": sim.day,
        "modes": sim.modes,
        "atr": [r for r in engine._atr_history if r["date"] < sim.day],
        "manual": [engine._manual_atr_pts, engine._manual_atr_date],
        "cvd": {
            k: control.get(k)
            for k in ("cvd_slope", "cvd_div", "cvd_slope_secs", "cvd_div_secs")
        },
    }, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def run_worker(config: dict) -> None:
    _lower_priority()
    os.environ["TOPSTEP_ENABLE_ORDERS"] = "false"
    control = dict(config.get("control") or {})

    def listen() -> None:
        try:
            for line in sys.stdin:
                try:
                    control.update(json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    continue
        finally:
            os._exit(0)

    threading.Thread(target=listen, daemon=True).start()

    output = Path(config["output"])
    try:
        import main as m

        m.TOPSTEP_ENABLE_ORDERS = False
        # Strategy definitions are constant for the lifetime of this worker.
        mode_configs = {mode: get_strategy_mode(mode) for mode in STRATEGY_MODE_ORDER}
        m.get_strategy_mode = lambda mode: mode_configs[mode]

        source = config["source"]
        instrument = config["instrument"]
        day = config["date"]
        path = Path(config["path"])
        modes = tuple(config.get("modes") or STRATEGY_MODE_ORDER)
        sim = ShadowDay(m, instrument, day, modes=modes)
        cache_path = SHADOW_DIR / instrument / day / ("-".join(modes) + ".json")

        if source == "live" and datetime.now(EASTERN) >= sim.closed_at:
            cached = read_json(cache_path)
            if cached and cached.get("fingerprint") == _live_fingerprint(path, sim, control):
                write_json(output, cached["snapshot"])
                while True:
                    time.sleep(30)

        offset = 0
        replay_data = None
        if source == "replay":
            data = np.load(path)
            try:
                replay_data = (
                    np.asarray(data["ts_100ns"], dtype=np.int64),
                    np.asarray(data["last"], dtype=np.int32),
                    np.asarray(data["volume"], dtype=np.int64),
                )
            finally:
                if hasattr(data, "close"):
                    data.close()
        else:
            offset = _seek_open(path, day)

        last_publish = 0.0
        last_atr = time.monotonic()
        dirty = True
        cache_saved = False

        while True:
            m.CVD_SLOPE_FILTER = bool(control.get("cvd_slope", False))
            m.CVD_DIV_FILTER = bool(control.get("cvd_div", False))
            m.CVD_SLOPE_SECS = int(control.get("cvd_slope_secs", 300))
            m.CVD_DIV_SECS = int(control.get("cvd_div_secs", 300))

            if time.monotonic() - last_atr >= 30:
                last_atr = time.monotonic()
                if not sim.closed:
                    sim.refresh_atr()

            if source == "replay":
                limit = min(int(control.get("limit", 0)), len(replay_data[0]))
                end = min(limit, offset + 20000)
                if end > offset:
                    sim.feed(
                        replay_data[0][offset:end],
                        replay_data[1][offset:end],
                        replay_data[2][offset:end],
                        replay=True,
                    )
                    offset = end
                    dirty = True
                behind = offset < limit
            else:
                size = path.stat().st_size // RECORD_SIZE if path.exists() else 0
                if size < offset:
                    sim = ShadowDay(m, instrument, day, modes=modes)
                    offset = 0
                    cache_saved = False
                    dirty = True
                if sim.closed:
                    offset = size
                count = min(20000, size - offset)
                if count > 0:
                    with path.open("rb") as f:
                        f.seek(offset * RECORD_SIZE)
                        raw = f.read(count * RECORD_SIZE)
                    arr = np.frombuffer(
                        raw[: len(raw) // RECORD_SIZE * RECORD_SIZE], dtype=TICK_DTYPE
                    )
                    offset += len(arr)
                    opened = int(sim.opened.timestamp()) * 10_000_000
                    closed = int(sim.closed_at.timestamp()) * 10_000_000
                    relevant = arr[arr["ts"] >= opened]
                    if len(relevant):
                        # Keep one post-close tick so the simulation closes in order.
                        after = np.flatnonzero(relevant["ts"] >= closed)
                        if len(after):
                            relevant = relevant[: int(after[0]) + 1]
                        sim.feed(relevant["ts"], relevant["last"], relevant["vol"])
                        dirty = True
                behind = offset < size
                if (
                    not behind
                    and not sim.closed
                    and datetime.now(EASTERN) >= sim.closed_at
                ):
                    sim.close()
                    dirty = True

            now_mono = time.monotonic()
            if dirty and (now_mono - last_publish >= 1.0 or not behind):
                snap = sim.snapshot()
                snap.update(
                    source=source,
                    state=(
                        "catching_up" if behind
                        else "closed" if sim.closed
                        else "running" if sim.ticks
                        else "waiting"
                    ),
                )
                write_json(output, snap)
                if (
                    source == "live"
                    and sim.closed
                    and sim.ticks
                    and not behind
                    and not cache_saved
                ):
                    try:
                        write_json(cache_path, {
                            "fingerprint": _live_fingerprint(path, sim, control),
                            "snapshot": snap,
                        })
                        cache_saved = True
                    except OSError:
                        logger.warning("Could not save shadow strategy results")
                last_publish = now_mono
                dirty = False

            if not behind:
                time.sleep(0.5)
    except Exception as exc:
        logger.exception("Shadow strategy worker failed")
        try:
            previous = read_json(output) or {}
            previous.update(state="error", error=str(exc))
            write_json(output, previous)
        except OSError:
            pass
        raise


def _stop_process(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin:
            proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


class ShadowService:
    """Manage background workers for the session shown by the dashboard."""

    def __init__(self):
        self._lock = threading.Lock()
        self._workers: dict[str, dict] = {}
        self._key = None
        self._tmp: Optional[tempfile.TemporaryDirectory] = None

    def _stop(self) -> None:
        workers = list(self._workers.values())
        self._workers = {}
        for worker in workers:
            try:
                if worker["proc"].stdin:
                    worker["proc"].stdin.close()
            except OSError:
                pass
        for worker in workers:
            _stop_process(worker["proc"])
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
        self._key = None

    def stop(self) -> None:
        with self._lock:
            self._stop()

    def get(self, config: dict, control: dict, modes=STRATEGY_MODE_ORDER) -> dict:
        key = (
            config["source"], config["instrument"], config["date"],
            config["path"], config.get("run_id"),
        )
        with self._lock:
            if key != self._key:
                self._stop()
                self._tmp = tempfile.TemporaryDirectory(
                    prefix="mnq-shadow-", ignore_cleanup_errors=True
                )
                self._key = key

            # Keep previously simulated strategies for this session so switching
            # back to an earlier selection does not require another calculation.
            for mode in modes:
                worker = self._workers.get(mode)
                if worker is None:
                    self._start(mode, config, control)
                elif worker["proc"].poll() is not None:
                    if time.monotonic() - worker["started"] >= 30:
                        _stop_process(worker["proc"])
                        self._start(mode, config, control)
                elif control != worker["control"]:
                    try:
                        worker["proc"].stdin.write(json.dumps(control) + "\n")
                        worker["proc"].stdin.flush()
                        worker["control"] = dict(control)
                    except OSError:
                        logger.warning("Could not update shadow strategy worker")

            merged: dict = {"state": "loading", "results": {}}
            states = []
            errors = []
            for mode in modes:
                worker = self._workers[mode]
                snap = read_json(worker["output"])
                if snap:
                    results = snap.pop("results", {}) or {}
                    for result in results.values():
                        result["state"] = snap.get("state", "loading")
                    merged.update({k: v for k, v in snap.items() if k != "error"})
                    merged["results"].update(results)
                    states.append(snap.get("state", "loading"))
                    if snap.get("error"):
                        errors.append(snap["error"])
                else:
                    states.append("loading")
                if worker["proc"].poll() is not None:
                    states.append("error")
                    if not (snap and snap.get("error")):
                        errors.append("Shadow worker stopped")

            for state in ("error", "loading", "catching_up"):
                if state in states:
                    merged["state"] = state
                    break
            else:
                if states:
                    merged["state"] = states[0]
            if errors:
                merged["error"] = errors[0]
            return merged

    def _start(self, mode: str, config: dict, control: dict) -> None:
        assert self._tmp is not None
        output = Path(self._tmp.name) / f"{mode}.json"
        try:
            output.unlink(missing_ok=True)
        except OSError:
            pass
        payload = {
            **config,
            "modes": [mode],
            "output": str(output),
            "control": control,
        }
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        env = dict(os.environ)
        env["TOPSTEP_ENABLE_ORDERS"] = "false"
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(payload)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=None,
            text=True,
            cwd=os.getcwd(),
            env=env,
            **kwargs,
        )
        self._workers[mode] = {
            "proc": proc,
            "output": output,
            "control": dict(control),
            "started": time.monotonic(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    args = parser.parse_args()
    run_worker(json.loads(args.worker))
