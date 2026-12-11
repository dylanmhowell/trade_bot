"""Unit tests for always-on market-hours background tick collection."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import unittest

import live_tick_store
import main
from live_tick_store import EASTERN, LiveTickStore, is_futures_market_open, load_ticks
from topstep_live import TopstepMarketHub


class MarketHoursTests(unittest.TestCase):
    def test_sunday_open_boundary(self):
        # 2026-12-13 is Sunday
        self.assertFalse(
            is_futures_market_open(datetime(2026, 12, 13, 17, 59, 59, tzinfo=EASTERN))
        )
        self.assertTrue(
            is_futures_market_open(datetime(2026, 12, 13, 18, 0, 0, tzinfo=EASTERN))
        )

    def test_weekday_daily_maintenance_break(self):
        # 2026-12-14 is Monday .. 2026-12-17 is Thursday
        for day in (14, 15, 16, 17):
            self.assertTrue(
                is_futures_market_open(datetime(2026, 12, day, 16, 59, 59, tzinfo=EASTERN))
            )
            self.assertFalse(
                is_futures_market_open(datetime(2026, 12, day, 17, 0, 0, tzinfo=EASTERN))
            )
            self.assertFalse(
                is_futures_market_open(datetime(2026, 12, day, 17, 59, 59, tzinfo=EASTERN))
            )
            self.assertTrue(
                is_futures_market_open(datetime(2026, 12, day, 18, 0, 0, tzinfo=EASTERN))
            )

    def test_friday_close_and_saturday_closed(self):
        # 2026-12-11 is Friday, 2026-12-12 is Saturday
        self.assertTrue(
            is_futures_market_open(datetime(2026, 12, 11, 16, 59, 59, tzinfo=EASTERN))
        )
        self.assertFalse(
            is_futures_market_open(datetime(2026, 12, 11, 17, 0, 0, tzinfo=EASTERN))
        )
        self.assertFalse(
            is_futures_market_open(datetime(2026, 12, 12, 12, 0, 0, tzinfo=EASTERN))
        )

    def test_converts_utc_timestamps_to_eastern(self):
        # 2026-12-14 22:30 UTC == 17:30 EST (daily break)
        self.assertFalse(
            is_futures_market_open(datetime(2026, 12, 14, 22, 30, tzinfo=timezone.utc))
        )
        # 2026-12-14 23:05 UTC == 18:05 EST (reopened)
        self.assertTrue(
            is_futures_market_open(datetime(2026, 12, 14, 23, 5, tzinfo=timezone.utc))
        )


class MarketHubQuoteFlagTests(unittest.TestCase):
    def test_subscribe_quotes_false_only_subscribes_trades(self):
        sent: list[tuple[str, list]] = []

        class FakeConn:
            def send(self, method, args):
                sent.append((method, args))

            def stop(self):
                pass

        loop = asyncio.new_event_loop()
        try:
            q: asyncio.Queue = asyncio.Queue()
            hub = TopstepMarketHub(
                token_factory=lambda: "tok",
                contract_id="CON.F.US.MNQ.Z26",
                event_queue=q,
                loop=loop,
                subscribe_quotes=False,
            )
            hub.connection = FakeConn()
            hub._started = True
            hub._on_open()
            hub.stop()
            methods = [m for m, _ in sent]
            self.assertEqual(
                methods,
                ["SubscribeContractTrades", "UnsubscribeContractTrades"],
            )
        finally:
            loop.close()


class FakeTopstepClient:
    def __init__(self, healthy: bool = True):
        self.token = "fake-jwt"
        self.account_id = 12345
        self.healthy = healthy
        self.auth_calls = 0
        self.resolve_calls = 0
        self.closed = False

    async def authenticate(self) -> bool:
        self.auth_calls += 1
        self.healthy = True
        self.token = f"fake-jwt-{self.auth_calls}"
        return True

    async def session_healthy(self) -> bool:
        return self.healthy

    async def resolve_contract(self, contract_id=None, search_text=None, live=False):
        self.resolve_calls += 1
        sym = (search_text or "MNQ").upper()
        return {"id": f"CON.F.US.{sym}.Z26", "name": f"{sym}Z6"}

    async def close(self):
        self.closed = True


class FakeMarketHub:
    instances: list["FakeMarketHub"] = []

    def __init__(
        self,
        token_factory,
        contract_id,
        event_queue,
        loop,
        hub_url="",
        subscribe_quotes=True,
    ):
        self.token_factory = token_factory
        self.contract_id = contract_id
        self.event_queue = event_queue
        self.loop = loop
        self.subscribe_quotes = subscribe_quotes
        self.started = False
        self.stopped = False
        FakeMarketHub.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def emit_trade(self, price: float, volume: int, ts_iso: str):
        self.event_queue.put_nowait((
            "trade",
            self.contract_id,
            {"price": price, "volume": volume, "timestamp": ts_iso},
        ))

    def emit_hub_lost(self, reason: str = "closed"):
        self.event_queue.put_nowait(("hub_lost", reason))


class BackgroundCollectorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        FakeMarketHub.instances.clear()

    async def _wait_for(self, predicate, timeout: float = 3.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if predicate():
                return
            await asyncio.sleep(0.02)
        self.fail("Condition not met before timeout")

    async def test_collects_when_stopped_and_during_replay_and_pauses_for_live(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = main.ConnectionManager()
            fake_client = FakeTopstepClient()

            async def fake_ensure_topstep():
                mgr.topstep = fake_client
                return fake_client

            mgr.ensure_topstep = fake_ensure_topstep  # type: ignore[method-assign]

            def make_store(inst: str):
                return LiveTickStore(inst, root=root)

            with (
                patch.object(main, "ENABLE_BG_TICK_COLLECTOR", True),
                patch.object(main, "TOPSTEP_USERNAME", "user"),
                patch.object(main, "TOPSTEP_API_KEY", "key"),
                patch.object(main, "INSTRUMENT", "mnq"),
                patch.object(main, "TOPSTEP_SYMBOL_SEARCH", "MNQ"),
                patch.object(main, "TOPSTEP_CONTRACT_ID", ""),
                patch.object(main, "BG_COLLECTOR_IDLE_POLL_SEC", 0.05),
                patch.object(main, "BG_COLLECTOR_FLUSH_SEC", 0.02),
                patch.object(main, "BG_COLLECTOR_BACKOFF_MIN_SEC", 0.05),
                patch.object(main, "is_futures_market_open", return_value=True),
                patch.object(main, "TopstepMarketHub", FakeMarketHub),
                patch.object(main, "LiveTickStore", side_effect=make_store),
            ):
                mgr.start_bg_tick_collector()
                try:
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 1
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                    hub1 = FakeMarketHub.instances[0]
                    self.assertFalse(hub1.subscribe_quotes)

                    # Strategy stopped: ticks are persisted
                    hub1.emit_trade(26250.25, 3, "2026-12-11T15:00:01-05:00")
                    hub1.emit_trade(26250.50, 2, "2026-12-11T15:00:02-05:00")
                    await self._wait_for(
                        lambda: mgr.bg_tick_collector_status()["ticks_saved"] == 2
                    )

                    # Strategy running in replay/test mode: collector stays active!
                    mgr.running = True
                    mgr.mode = "replay"
                    hub1.emit_trade(26251.00, 5, "2026-12-11T15:00:03-05:00")
                    await self._wait_for(
                        lambda: mgr.bg_tick_collector_status()["ticks_saved"] == 3
                    )
                    self.assertFalse(hub1.stopped)

                    # Pause for live strategy handoff -> hub stopped & file flushed
                    await mgr._pause_bg_tick_collector()
                    self.assertTrue(hub1.stopped)
                    self.assertTrue(mgr._bg_collector_idle.is_set())

                    ts, px, vol = load_ticks("mnq", "2026-12-11", root=root)
                    self.assertEqual(len(ts), 3)
                    self.assertEqual(px.tolist(), [105001, 105002, 105004])
                    self.assertEqual(vol.tolist(), [3, 2, 5])

                    # Stop strategy -> background collector resumes automatically
                    await mgr.stop_async(resume_bg=True)
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 2
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                    hub2 = FakeMarketHub.instances[1]
                    hub2.emit_trade(26252.00, 1, "2026-12-11T15:00:04-05:00")
                    await self._wait_for(
                        lambda: mgr.bg_tick_collector_status()["ticks_saved"] == 4
                    )
                finally:
                    await mgr.stop_bg_tick_collector()

            ts, px, vol = load_ticks("mnq", "2026-12-11", root=root)
            self.assertEqual(len(ts), 4)
            self.assertEqual(px[-1], 105008)

    async def test_disconnects_when_market_closes_and_reconnects_on_open(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = main.ConnectionManager()
            fake_client = FakeTopstepClient()
            market_open = {"value": False}

            async def fake_ensure_topstep():
                mgr.topstep = fake_client
                return fake_client

            mgr.ensure_topstep = fake_ensure_topstep  # type: ignore[method-assign]

            with (
                patch.object(main, "ENABLE_BG_TICK_COLLECTOR", True),
                patch.object(main, "TOPSTEP_USERNAME", "user"),
                patch.object(main, "TOPSTEP_API_KEY", "key"),
                patch.object(main, "INSTRUMENT", "mnq"),
                patch.object(main, "TOPSTEP_SYMBOL_SEARCH", "MNQ"),
                patch.object(main, "TOPSTEP_CONTRACT_ID", ""),
                patch.object(main, "BG_COLLECTOR_IDLE_POLL_SEC", 0.05),
                patch.object(main, "BG_COLLECTOR_FLUSH_SEC", 0.02),
                patch.object(
                    main,
                    "is_futures_market_open",
                    side_effect=lambda *a, **kw: market_open["value"],
                ),
                patch.object(main, "TopstepMarketHub", FakeMarketHub),
                patch.object(
                    main,
                    "LiveTickStore",
                    side_effect=lambda inst: LiveTickStore(inst, root=root),
                ),
            ):
                mgr.start_bg_tick_collector()
                try:
                    await self._wait_for(
                        lambda: mgr.bg_tick_collector_status()["state"] == "market_closed"
                    )
                    self.assertEqual(len(FakeMarketHub.instances), 0)

                    # Market opens -> connects and collects
                    market_open["value"] = True
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 1
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                    hub1 = FakeMarketHub.instances[0]

                    # Market closes -> stops hub and marks market_closed
                    market_open["value"] = False
                    mgr._signal_bg_collector_wake()
                    await self._wait_for(
                        lambda: hub1.stopped
                        and mgr.bg_tick_collector_status()["state"] == "market_closed"
                    )
                finally:
                    await mgr.stop_bg_tick_collector()

    async def test_reconnects_after_hub_lost_and_expired_session(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = main.ConnectionManager()
            fake_client = FakeTopstepClient()

            async def fake_ensure_topstep():
                mgr.topstep = fake_client
                return fake_client

            mgr.ensure_topstep = fake_ensure_topstep  # type: ignore[method-assign]

            with (
                patch.object(main, "ENABLE_BG_TICK_COLLECTOR", True),
                patch.object(main, "TOPSTEP_USERNAME", "user"),
                patch.object(main, "TOPSTEP_API_KEY", "key"),
                patch.object(main, "INSTRUMENT", "mnq"),
                patch.object(main, "TOPSTEP_SYMBOL_SEARCH", "MNQ"),
                patch.object(main, "TOPSTEP_CONTRACT_ID", ""),
                patch.object(main, "BG_COLLECTOR_IDLE_POLL_SEC", 0.05),
                patch.object(main, "BG_COLLECTOR_BACKOFF_MIN_SEC", 0.05),
                patch.object(main, "is_futures_market_open", return_value=True),
                patch.object(main, "TopstepMarketHub", FakeMarketHub),
                patch.object(
                    main,
                    "LiveTickStore",
                    side_effect=lambda inst: LiveTickStore(inst, root=root),
                ),
            ):
                mgr.start_bg_tick_collector()
                try:
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 1
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                    hub1 = FakeMarketHub.instances[0]
                    fake_client.healthy = False
                    hub1.emit_hub_lost("socket drop")

                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 2
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                    self.assertTrue(hub1.stopped)
                    self.assertEqual(fake_client.auth_calls, 1)
                finally:
                    await mgr.stop_bg_tick_collector()

    async def test_resumes_if_live_start_auth_fails(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = main.ConnectionManager()
            fake_client = FakeTopstepClient()

            async def fake_ensure_topstep():
                mgr.topstep = fake_client
                return fake_client

            class FailingAuthClient(FakeTopstepClient):
                async def authenticate(self) -> bool:
                    return False

            async def fake_replace_client():
                mgr.topstep = FailingAuthClient()
                return mgr.topstep

            mgr.ensure_topstep = fake_ensure_topstep  # type: ignore[method-assign]
            mgr._replace_topstep_client = fake_replace_client  # type: ignore[method-assign]

            with (
                patch.object(main, "ENABLE_BG_TICK_COLLECTOR", True),
                patch.object(main, "TOPSTEP_USERNAME", "user"),
                patch.object(main, "TOPSTEP_API_KEY", "key"),
                patch.object(main, "INSTRUMENT", "mnq"),
                patch.object(main, "TOPSTEP_SYMBOL_SEARCH", "MNQ"),
                patch.object(main, "TOPSTEP_CONTRACT_ID", ""),
                patch.object(main, "BG_COLLECTOR_IDLE_POLL_SEC", 0.05),
                patch.object(main, "BG_COLLECTOR_BACKOFF_MIN_SEC", 0.05),
                patch.object(main, "is_futures_market_open", return_value=True),
                patch.object(main, "TopstepMarketHub", FakeMarketHub),
                patch.object(
                    main,
                    "LiveTickStore",
                    side_effect=lambda inst: LiveTickStore(inst, root=root),
                ),
            ):
                mgr.start_bg_tick_collector()
                try:
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 1
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                    with self.assertRaises(RuntimeError):
                        await mgr.start_strategy(mode="live")

                    # Collector must resume instead of remaining paused
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 2
                        and mgr.bg_tick_collector_status()["state"] == "collecting"
                    )
                finally:
                    await mgr.stop_bg_tick_collector()

    async def test_follows_instrument_switch(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = main.ConnectionManager()
            fake_client = FakeTopstepClient()

            async def fake_ensure_topstep():
                mgr.topstep = fake_client
                return fake_client

            mgr.ensure_topstep = fake_ensure_topstep  # type: ignore[method-assign]

            with (
                patch.object(main, "ENABLE_BG_TICK_COLLECTOR", True),
                patch.object(main, "TOPSTEP_USERNAME", "user"),
                patch.object(main, "TOPSTEP_API_KEY", "key"),
                patch.object(main, "INSTRUMENT", "mnq"),
                patch.object(main, "TOPSTEP_SYMBOL_SEARCH", "MNQ"),
                patch.object(main, "TOPSTEP_CONTRACT_ID", ""),
                patch.object(main, "BG_COLLECTOR_IDLE_POLL_SEC", 0.05),
                patch.object(main, "BG_COLLECTOR_FLUSH_SEC", 0.02),
                patch.object(main, "is_futures_market_open", return_value=True),
                patch.object(main, "TopstepMarketHub", FakeMarketHub),
                patch.object(
                    main,
                    "LiveTickStore",
                    side_effect=lambda inst: LiveTickStore(inst, root=root),
                ),
            ):
                mgr.start_bg_tick_collector()
                try:
                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 1
                        and mgr.bg_tick_collector_status()["contract_id"]
                        == "CON.F.US.MNQ.Z26"
                    )
                    await mgr._pause_bg_tick_collector()
                    main.INSTRUMENT = "mes"
                    main.TOPSTEP_SYMBOL_SEARCH = "MES"
                    mgr._resume_bg_tick_collector()

                    await self._wait_for(
                        lambda: len(FakeMarketHub.instances) == 2
                        and mgr.bg_tick_collector_status()["contract_id"]
                        == "CON.F.US.MES.Z26"
                    )
                    hub2 = FakeMarketHub.instances[1]
                    hub2.emit_trade(6010.50, 4, "2026-12-11T15:05:00-05:00")
                    await self._wait_for(
                        lambda: mgr.bg_tick_collector_status()["ticks_saved"] == 1
                    )
                finally:
                    await mgr.stop_bg_tick_collector()

            ts, px, vol = load_ticks("mes", "2026-12-11", root=root)
            self.assertEqual(len(ts), 1)
            self.assertEqual(px[0], 24042)
            self.assertEqual(vol[0], 4)


if __name__ == "__main__":
    unittest.main()
