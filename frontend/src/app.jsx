import React, { useState, useEffect, useRef } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  ReferenceLine,
} from 'recharts';
import { playTradeAction, playSessionLost } from './sounds.js';
import ShadowStrategies from './ShadowStrategies.jsx';

const WS_URL = `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}/ws`;
const ET = 'America/New_York';

const FAVICON_PALETTES = {
  live: { ring: '#3dd68c', bars: '#3dd68c', dot: '#3dd68c' },
  paused: { ring: '#f0b429', bars: '#f0b429', dot: '#f0b429' },
  replay: { ring: '#5b9cff', bars: '#5b9cff', dot: '#5b9cff' },
  alert: { ring: '#ff6b7a', bars: '#ff6b7a', dot: '#ff6b7a' },
  idle: { ring: '#3dd6c6', bars: '#3dd6c6', dot: null },
};

function buildFaviconDataUri(variant) {
  const { ring, bars, dot } = FAVICON_PALETTES[variant] || FAVICON_PALETTES.idle;
  const dotMarkup = dot
    ? `<circle cx="49" cy="15" r="8" fill="${dot}" stroke="#0b0f14" stroke-width="3"/>`
    : '';
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">` +
    `<rect x="3" y="3" width="58" height="58" rx="14" fill="#0b0f14" stroke="${ring}" stroke-width="5"/>` +
    `<rect x="14" y="15" width="14" height="5" rx="2.5" fill="#5f7085"/>` +
    `<rect x="14" y="23" width="24" height="5" rx="2.5" fill="${bars}"/>` +
    `<rect x="14" y="31" width="36" height="6" rx="3" fill="#e8eef6"/>` +
    `<rect x="14" y="40" width="26" height="5" rx="2.5" fill="${bars}"/>` +
    `<rect x="14" y="48" width="16" height="5" rx="2.5" fill="#5f7085"/>` +
    dotMarkup +
    `</svg>`;
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

/** Format timestamps in US/Eastern so UI matches strategy rules. */
function formatEtTime(value) {
  const d = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleTimeString('en-US', {
    timeZone: ET,
    hour: 'numeric',
    minute: '2-digit',
    second: '2-digit',
    hour12: true,
  });
}

function App() {
  const [connected, setConnected] = useState(false);
  const [running, setRunning] = useState(false);
  const [mode, setMode] = useState('replay');
  const [sessions, setSessions] = useState([]);
  const [sessionDate, setSessionDate] = useState('');
  const [speed, setSpeed] = useState('50');
  const [status, setStatus] = useState(null);
  const [trades, setTrades] = useState([]);
  const [ticks, setTicks] = useState([]);
  const [pnl, setPnl] = useState(0);
  const [toast, setToast] = useState(null);
  const [closing, setClosing] = useState(false);
  const [pausingEntries, setPausingEntries] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [replayProgress, setReplayProgress] = useState(null);
  const [soundOn, setSoundOn] = useState(true);
  const [topstepSession, setTopstepSession] = useState(null);
  const [atrInfo, setAtrInfo] = useState(null);
  const [atrInput, setAtrInput] = useState('');
  const [atrSaving, setAtrSaving] = useState(false);
  const [priorInfo, setPriorInfo] = useState(null);
  const [priorVah, setPriorVah] = useState('');
  const [priorVal, setPriorVal] = useState('');
  const [priorHigh, setPriorHigh] = useState('');
  const [priorLow, setPriorLow] = useState('');
  const [priorSaving, setPriorSaving] = useState(false);
  const [instrument, setInstrument] = useState('mnq');
  const [enabledInstruments, setEnabledInstruments] = useState(['mnq']);
  const [sizeScale, setSizeScale] = useState(1);
  const [instrumentInfo, setInstrumentInfo] = useState(null);
  const [instrumentBusy, setInstrumentBusy] = useState(false);
  const [strategyMode, setStrategyMode] = useState('value_area');
  const [strategyModeBusy, setStrategyModeBusy] = useState(false);
  const [cvdSlopeFilter, setCvdSlopeFilter] = useState(false);
  const [cvdDivFilter, setCvdDivFilter] = useState(false);
  const [cvdBusy, setCvdBusy] = useState(false);
  const [tickCollector, setTickCollector] = useState(null);
  const [atr5m, setAtr5m] = useState(null);
  const [cloudLevels, setCloudLevels] = useState(null);
  const [showCloudLevels, setShowCloudLevels] = useState(true);
  const [cloudBusy, setCloudBusy] = useState(false);
  const wsRef = useRef(null);
  const soundOnRef = useRef(true);

  useEffect(() => {
    soundOnRef.current = soundOn;
  }, [soundOn]);

  const isDesync = Boolean(status?.broker?.desync);
  const isEntriesPaused = Boolean(status?.entries_paused);
  const topstepState = topstepSession?.state;
  const faviconVariant = !connected
    ? 'alert'
    : running && mode === 'live'
      ? isDesync || topstepState === 'lost'
        ? 'alert'
        : isEntriesPaused
          ? 'paused'
          : 'live'
      : running
        ? 'replay'
        : 'idle';

  useEffect(() => {
    let link = document.querySelector("link[rel~='icon']");
    if (!link) {
      link = document.createElement('link');
      link.rel = 'icon';
      document.head.appendChild(link);
    }
    link.type = 'image/svg+xml';
    link.href = buildFaviconDataUri(faviconVariant);
  }, [faviconVariant]);

  const loadCloudLevels = async (inst, { refresh = false } = {}) => {
    setCloudBusy(true);
    try {
      const q = new URLSearchParams({
        instrument: inst || instrument || 'mnq',
      });
      if (refresh) q.set('refresh', 'true');
      const res = await fetch(`/api/cloud-levels?${q}`);
      const data = await res.json();
      if (data?.success) setCloudLevels(data);
      else if (data?.error) {
        setCloudLevels((prev) =>
          prev?.levels?.length
            ? { ...prev, warning: data.error }
            : { success: false, error: data.error, levels: [] }
        );
      }
    } catch (err) {
      setCloudLevels((prev) =>
        prev?.levels?.length
          ? { ...prev, warning: String(err?.message || err) }
          : {
              success: false,
              error: String(err?.message || err),
              levels: [],
            }
      );
    } finally {
      setCloudBusy(false);
    }
  };

  useEffect(() => {
    if (!connected) return undefined;
    let cancelled = false;
    (async () => {
      if (!cancelled) await loadCloudLevels(instrument);
    })();
    const id = setInterval(() => {
      if (!cancelled) loadCloudLevels(instrument);
    }, 5 * 60 * 1000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [connected, instrument]);

  useEffect(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => {
      setConnected(false);
      setRunning(false);
    };
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      handleMessage(msg);
    };

    return () => ws.close();
  }, []);

  const loadSessions = async (inst) => {
    const res = await fetch(
      `/api/sessions?instrument=${encodeURIComponent(inst || instrument)}`
    );
    const data = await res.json();
    if (!data.success) return;
    const list = data.sessions || [];
    setSessions(list);
    if (data.champion) setInstrumentInfo(data.champion);
    if (list.length) {
      setSessionDate((prev) =>
        list.some((s) => s.date === prev) ? prev : list[0].date
      );
    } else {
      setSessionDate('');
    }
  };

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const instRes = await fetch('/api/strategy/instrument');
        const instData = await instRes.json();
        if (cancelled || !instData.success) return;
        const inst = (instData.instrument || 'mnq').toLowerCase();
        setInstrument(inst);
        if (instData.strategy_mode) {
          setStrategyMode(String(instData.strategy_mode).toLowerCase());
        }
        setEnabledInstruments(
          Array.isArray(instData.enabled) && instData.enabled.length
            ? instData.enabled.map((x) => String(x).toLowerCase())
            : [inst]
        );
        setSizeScale(Math.max(1, Math.min(4, Number(instData.size_scale) || 1)));
        setInstrumentInfo(instData);
        await loadSessions(inst);
        try {
          const tcRes = await fetch('/api/tick-collector');
          if (tcRes.ok) {
            const tcData = await tcRes.json();
            if (!cancelled && tcData.success) {
              setTickCollector(tcData);
              if (tcData.atr_5m_1h) setAtr5m(tcData.atr_5m_1h);
            }
          }
        } catch {
          // Optional on older backend before restart
        }
        try {
          const a5Res = await fetch('/api/atr-5m');
          if (a5Res.ok) {
            const a5Data = await a5Res.json();
            if (!cancelled && a5Data.success) setAtr5m(a5Data);
          }
        } catch {
          // Optional on older backend before restart
        }
      } catch {
        // Backend may not be up yet; user can retry after starting main.py
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [connected]);

  const applyInstrumentConfig = async ({
    nextInstrument,
    nextEnabled,
    nextScale,
  }) => {
    if (running || instrumentBusy) return;
    const inst = (nextInstrument || instrument || 'mnq').toLowerCase();
    const enabled = (nextEnabled || enabledInstruments || [inst])
      .map((x) => String(x).toLowerCase())
      .filter((x) => x === 'mnq' || x === 'mes');
    if (!enabled.length) {
      showToast('Enable MNQ, MES, or both', true);
      return;
    }
    if (!enabled.includes(inst)) {
      showToast(`${inst.toUpperCase()} is not enabled`, true);
      return;
    }
    const scale = Math.max(
      1,
      Math.min(4, Number(nextScale ?? sizeScale) || 1)
    );
    setInstrumentBusy(true);
    try {
      const res = await fetch('/api/strategy/instrument', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          instrument: inst,
          enabled,
          size_scale: scale,
        }),
      });
      const data = await res.json();
      if (!data.success) {
        showToast(data.error || 'Instrument update failed', true);
        return;
      }
      const active = (data.instrument || inst).toLowerCase();
      setInstrument(active);
      setEnabledInstruments(
        Array.isArray(data.enabled) && data.enabled.length
          ? data.enabled.map((x) => String(x).toLowerCase())
          : enabled
      );
      setSizeScale(Math.max(1, Math.min(4, Number(data.size_scale) || scale)));
      setInstrumentInfo(data);
      setAtr5m(null);
      await loadSessions(active);
      const lots = Number(data.lots) || 2 * scale;
      const tp1 = Number(data.tp1_lots) || Math.max(1, Math.floor(lots / 2));
      const runner = Number(data.runner_lots) || lots - tp1;
      const risk$ = Number(data.stop_risk_dollars) || scale * 240;
      showToast(
        `${active.toUpperCase()} · ${scale}× · $${risk$.toFixed(0)} stop risk · ${lots} lots (${tp1}@TP1 + ${runner} runner)`
      );
    } catch (e) {
      showToast(String(e.message || e), true);
    } finally {
      setInstrumentBusy(false);
    }
  };

  const enableMode = (() => {
    const hasMnq = enabledInstruments.includes('mnq');
    const hasMes = enabledInstruments.includes('mes');
    if (hasMnq && hasMes) return 'both';
    if (hasMes) return 'mes';
    return 'mnq';
  })();

  const setEnableMode = (mode) => {
    if (running) return;
    if (mode === 'both') {
      applyInstrumentConfig({
        nextInstrument: instrument,
        nextEnabled: ['mnq', 'mes'],
      });
      return;
    }
    applyInstrumentConfig({
      nextInstrument: mode,
      nextEnabled: [mode],
    });
  };

  const switchInstrument = (next) => {
    if (next === instrument || running) return;
    if (!enabledInstruments.includes(next) && enableMode !== 'both') {
      // Selecting a disabled instrument turns that mode on exclusively
      applyInstrumentConfig({ nextInstrument: next, nextEnabled: [next] });
      return;
    }
    applyInstrumentConfig({
      nextInstrument: next,
      nextEnabled:
        enableMode === 'both' ? ['mnq', 'mes'] : enabledInstruments,
    });
  };

  const switchStrategyMode = async (nextMode) => {
    if (running || strategyModeBusy || nextMode === strategyMode) return;
    setStrategyModeBusy(true);
    try {
      const res = await fetch('/api/strategy/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ strategy_mode: nextMode }),
      });
      const data = await res.json();
      if (!data.success) {
        showToast(data.error || 'Strategy mode update failed', true);
        return;
      }
      const activeMode = String(data.strategy_mode || nextMode).toLowerCase();
      setStrategyMode(activeMode);
      setSizeScale(Math.max(1, Math.min(4, Number(data.size_scale) || 1)));
      setInstrumentInfo(data);
      const risk$ = Number(data.target_risk_dollars ?? data.stop_risk_dollars ?? 0);
      showToast(
        `${data.strategy_mode_label || activeMode} · $${risk$.toFixed(0)} risk · ${Number(data.lots) || '—'} lots`
      );
    } catch (e) {
      showToast(String(e.message || e), true);
    } finally {
      setStrategyModeBusy(false);
    }
  };

  const changeSizeScale = (scale) => {
    if (running) return;
    const next = Math.max(1, Math.min(4, Number(scale) || 1));
    if (next === sizeScale) return;
    setSizeScale(next); // optimistic while request in flight
    applyInstrumentConfig({ nextScale: next });
  };

  const saveCvdFilters = async ({ slope, div }) => {
    const nextSlope = slope ?? cvdSlopeFilter;
    const nextDiv = div ?? cvdDivFilter;
    setCvdBusy(true);
    try {
      const res = await fetch('/api/strategy/cvd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          slope_filter: nextSlope,
          div_filter: nextDiv,
          slope_secs: 300,
          div_secs: 300,
        }),
      });
      const data = await res.json();
      if (data.success === false) {
        showToast(data.error || 'CVD update failed', true);
        return;
      }
      setCvdSlopeFilter(!!data.slope_filter);
      setCvdDivFilter(!!data.div_filter);
      if (data.status) setStatus(data.status);
      const bits = [];
      if (data.slope_filter) bits.push('5m slope');
      if (data.div_filter) bits.push('5m div');
      showToast(
        bits.length ? `CVD filter on: ${bits.join(' + ')}` : 'CVD filters off'
      );
    } catch (e) {
      showToast(String(e.message || e), true);
    } finally {
      setCvdBusy(false);
    }
  };

  useEffect(() => {
    if (!connected) return undefined;
    let cancelled = false;
    (async () => {
      try {
        const cvdRes = await fetch('/api/strategy/cvd');
        const cvdData = await cvdRes.json();
        if (!cancelled && cvdData.success !== false) {
          setCvdSlopeFilter(!!cvdData.slope_filter);
          setCvdDivFilter(!!cvdData.div_filter);
        }
      } catch {
        // Backend may not expose CVD yet
      }
      try {
        const priorRes = await fetch('/api/strategy/prior-session');
        const priorData = await priorRes.json();
        if (!cancelled && priorData.success !== false) {
          setPriorInfo(priorData);
          if (priorData.vah != null) {
            setPriorVah(String(priorData.vah));
            setPriorVal(String(priorData.val));
            setPriorHigh(String(priorData.high));
            setPriorLow(String(priorData.low));
          }
        }
        const res = await fetch('/api/strategy/atr-lookback');
        const data = await res.json();
        if (cancelled || !data.success) return;
        setAtrInfo(data);
        if (data.manual_pts != null) {
          setAtrInput(String(data.manual_pts));
        }
      } catch {
        // Backend may not be up yet
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [connected]);

  const showToast = (message, error = false) => {
    setToast({ message, error });
    window.setTimeout(() => setToast(null), 4000);
  };

  const savePriorSession = async (clear = false) => {
    setPriorSaving(true);
    try {
      const body = clear
        ? { clear: true }
        : {
            vah: Number(priorVah),
            val: Number(priorVal),
            high: Number(priorHigh),
            low: Number(priorLow),
          };
      if (
        !clear &&
        [body.vah, body.val, body.high, body.low].some(
          (n) => !Number.isFinite(n) || n <= 0
        )
      ) {
        showToast('Enter VAH, VAL, high, and low in points', true);
        return;
      }
      const res = await fetch('/api/strategy/prior-session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!data.success) {
        showToast(data.error || 'Prior session update failed', true);
        return;
      }
      setPriorInfo(data);
      if (data.status) setStatus(data.status);
      if (clear) {
        setPriorVah('');
        setPriorVal('');
        setPriorHigh('');
        setPriorLow('');
        showToast('Prior session levels cleared');
      } else {
        setPriorVah(String(data.vah));
        setPriorVal(String(data.val));
        setPriorHigh(String(data.high));
        setPriorLow(String(data.low));
        showToast(
          `Prior session ${data.session_date}: VAH ${data.vah} · VAL ${data.val}`
        );
      }
    } catch (e) {
      showToast(String(e.message || e), true);
    } finally {
      setPriorSaving(false);
    }
  };

  const saveAtrLookback = async (clear = false) => {
    setAtrSaving(true);
    try {
      const body = clear ? { atr_pts: null } : { atr_pts: Number(atrInput) };
      if (!clear && (!Number.isFinite(body.atr_pts) || body.atr_pts <= 0)) {
        showToast('Enter a 5d ATR in points (> 0)', true);
        return;
      }
      const res = await fetch('/api/strategy/atr-lookback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!data.success) {
        showToast(data.error || 'ATR update failed', true);
        return;
      }
      setAtrInfo(data);
      if (data.champion) setInstrumentInfo(data.champion);
      if (data.status) setStatus(data.status);
      if (clear) setAtrInput('');
      else if (data.atr_pts != null) setAtrInput(String(data.atr_pts));
      const pts = data.atr_pts;
      const look = data.lookback_pts;
      const tp1 = data.tp1_pts;
      if (pts == null) {
        showToast(
          look != null
            ? `Manual ATR cleared · using atr_daily (${Number(look).toFixed(1)} pt)`
            : '5d ATR cleared'
        );
      } else if (data.overridden_by_history && look != null) {
        showToast(
          `Saved today-only manual ATR (${Number(pts).toFixed(1)} pt) — atr_daily (${Number(look).toFixed(1)} pt) overrides`
        );
      } else {
        showToast(
          `5d ATR ${Number(pts).toFixed(2)} pt (today only) → TP1 ${Number(tp1 || 0).toFixed(2)} pt`
        );
      }
    } catch (e) {
      showToast(String(e.message || e), true);
    } finally {
      setAtrSaving(false);
    }
  };

  const setEntriesPaused = async (paused) => {
    setPausingEntries(true);
    try {
      const res = await fetch('/api/strategy/entries-paused', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paused }),
      });
      const data = await res.json();
      if (!data.success) {
        showToast(data.error || 'Could not change entries', true);
        return;
      }
      if (data.status) setStatus(data.status);
      showToast(paused ? 'Entries paused' : 'Entries resumed');
    } catch (e) {
      showToast(String(e.message || e), true);
    } finally {
      setPausingEntries(false);
    }
  };

  const handleMessage = (msg) => {
    switch (msg.type) {
      case 'tick':
        setStatus(msg.status);
        if (msg.status?.atr) {
          setAtrInfo(msg.status.atr);
        }
        if (msg.status?.prior_day) {
          setPriorInfo(msg.status.prior_day);
        }
        if (msg.status?.topstep_session) {
          setTopstepSession(msg.status.topstep_session);
        }
        setTicks((prev) => [
          ...prev.slice(-200),
          {
            time: formatEtTime(msg.timestamp),
            price: msg.price,
            poc: msg.status?.profile?.poc ?? null,
            vah: msg.status?.profile?.vah ?? null,
            val: msg.status?.profile?.val ?? null,
            vwap: msg.status?.vwap?.vwap ?? null,
            vwapUpper: msg.status?.vwap?.upper ?? null,
            vwapLower: msg.status?.vwap?.lower ?? null,
            tpoPoc: msg.status?.tpo?.poc ?? null,
            tpoVah: msg.status?.tpo?.vah ?? null,
            tpoVal: msg.status?.tpo?.val ?? null,
          },
        ]);
        break;
      case 'session': {
        if (msg.status) {
          setStatus(msg.status);
        }
        setTopstepSession({
          state: msg.state,
          message: msg.message,
          reason: msg.reason,
        });
        if (msg.state === 'lost' && soundOnRef.current) {
          playSessionLost();
        }
        if (msg.message) {
          showToast(
            msg.message,
            msg.state === 'lost' || msg.state === 'reclaiming'
          );
        }
        break;
      }
      case 'action':
        if (soundOnRef.current) {
          playTradeAction(msg.data);
        }
        if (msg.data.action === 'trade_summary') {
          setTrades((prev) => [msg.data.data, ...prev]);
          setPnl((prev) => prev + msg.data.data.net_pnl);
        }
        break;
      case 'replay_progress':
        setReplayProgress(msg);
        if (msg.done) {
          setRunning(false);
        }
        break;
      case 'close_all_result':
        setClosing(false);
        if (msg.data?.engine?.status) {
          setStatus(msg.data.engine.status);
        }
        showToast(msg.message || 'Close all finished', !msg.data?.success);
        break;
      case 'sync_result':
        setSyncing(false);
        if (msg.status) {
          setStatus(msg.status);
          if (msg.status.topstep_session) {
            setTopstepSession(msg.status.topstep_session);
          }
        }
        if (msg.message) {
          const bad =
            msg.status?.broker?.desync ||
            String(msg.message).toLowerCase().includes('fail');
          showToast(msg.message, bad);
        }
        break;
      case 'runner_update':
        if (msg.status) {
          setStatus(msg.status);
        }
        if (msg.message) {
          showToast(msg.message, msg.success === false);
        }
        break;
      case 'prior_session':
        if (msg.status) {
          setStatus(msg.status);
          if (msg.status.prior_day) setPriorInfo(msg.status.prior_day);
        }
        break;
      case 'atr_lookback':
        if (msg.status) {
          setStatus(msg.status);
          if (msg.status.atr) setAtrInfo(msg.status.atr);
        }
        if (msg.atr_pts !== undefined) {
          setAtrInfo((prev) => ({
            ...(prev || {}),
            manual_pts: msg.atr_pts,
            manual_date: msg.manual_date ?? null,
            lookback_pts: msg.lookback_pts ?? prev?.lookback_pts ?? msg.atr_pts,
            history_pts: msg.history_pts ?? prev?.history_pts ?? null,
            overridden_by_history: Boolean(msg.overridden_by_history),
            tp1_pts: msg.tp1_pts,
            source: msg.source || (msg.atr_pts == null ? 'none' : 'manual'),
            warm: msg.warm ?? msg.tp1_pts != null,
          }));
          if (msg.atr_pts == null) setAtrInput('');
          else setAtrInput(String(msg.atr_pts));
        }
        if (msg.message) {
          showToast(msg.message, msg.success === false);
        }
        break;
      case 'broker': {
        const broker = msg.data?.broker;
        const skipped = msg.data?.skipped;
        if (skipped) {
          showToast(`Order skipped: ${msg.data?.reason || 'disabled'}`);
        } else if (broker) {
          const ok = broker.success !== false;
          showToast(
            ok
              ? `Broker ${msg.data?.action || 'order'} ok`
              : `Broker error: ${broker.errorMessage || broker.errorCode || 'failed'}`,
            !ok
          );
        }
        break;
      }
      case 'tick_collector':
        if (msg.data) {
          setTickCollector(msg.data);
          if (msg.data.atr_5m_1h) {
            setAtr5m(msg.data.atr_5m_1h);
          }
        }
        break;
      case 'status':
        showToast(msg.message, String(msg.message || '').toLowerCase().includes('fail'));
        if (String(msg.message || '').toLowerCase().includes('start failed')) {
          setRunning(false);
        }
        if (String(msg.message || '').toLowerCase().includes('replay finished')) {
          setRunning(false);
        }
        break;
      default:
        break;
    }
  };

  const send = (payload) => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      showToast('WebSocket not connected', true);
      return false;
    }
    wsRef.current.send(JSON.stringify(payload));
    return true;
  };

  const startStrategy = () => {
    if (mode === 'replay' && !sessionDate) {
      showToast('Select a session date to replay', true);
      return;
    }
    setRunning(true);
    setTicks([]);
    setTrades([]);
    setPnl(0);
    setReplayProgress(null);
    setStatus(null);
    setTopstepSession(mode === 'live' ? { state: 'unknown', message: 'Starting…' } : null);
    send({
      command: 'start',
      mode,
      strategy_mode: strategyMode,
      session_date: mode === 'replay' ? sessionDate : undefined,
      speed: mode === 'replay' ? speed : undefined,
    });
  };

  const stopStrategy = () => {
    setRunning(false);
    send({ command: 'stop' });
  };

  const closeAllPositions = async () => {
    const confirmed = window.confirm(
      'Close all open positions and cancel working orders?'
    );
    if (!confirmed) return;

    setClosing(true);

    try {
      const res = await fetch('/api/positions/close-all', { method: 'POST' });
      const data = await res.json();
      if (data?.engine?.status) {
        setStatus(data.engine.status);
      }
      showToast(
        data.success ? 'All positions closed' : (data.error || 'Close-all finished with errors'),
        !data.success
      );
      setClosing(false);
      return;
    } catch {
      // Fall back to websocket command
    }

    if (!send({ command: 'close_all' })) {
      setClosing(false);
    }
  };

  const syncBroker = async () => {
    setSyncing(true);
    try {
      const res = await fetch('/api/positions/sync', { method: 'POST' });
      const data = await res.json();
      if (data?.status) {
        setStatus(data.status);
      }
      if (data?.success) {
        const note = data.broker?.note || 'ok';
        showToast(
          `Broker sync: ${String(note).replaceAll('_', ' ')}`,
          Boolean(data.broker?.desync)
        );
        setSyncing(false);
        return;
      }
      showToast(data.error || 'Broker sync failed', true);
    } catch {
      if (!send({ command: 'sync' })) {
        showToast('Broker sync failed', true);
        setSyncing(false);
        return;
      }
      return;
    }
    setSyncing(false);
  };

  const inPosition = Boolean(status?.in_position);
  const canStart =
    connected &&
    !running &&
    (mode !== 'replay' || Boolean(sessionDate));
  const liveSession = resolveTopstepSession(topstepSession, status);
  const activeAtr5m = running
    ? (status?.atr_5m_1h ?? null)
    : (status?.atr_5m_1h || atr5m);

  const activeStrategyMode = status?.strategy_mode || strategyMode || 'value_area';
  const activeStrategyLabel =
    activeStrategyMode === 'combine_vwap'
      ? 'Combine VWAP'
      : activeStrategyMode === 'xfa_breakout'
        ? 'XFA Breakout'
        : 'Value Area';

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <h1>Dillybar&apos;s Trade Bot · {activeStrategyLabel}</h1>
          <p>
            {(instrumentInfo?.instrument || instrument || 'mnq').toUpperCase()}
            {enableMode === 'both' ? ' (+both on)' : ''}{' '}
            · {instrumentInfo?.strategy_rules?.session || 'entries 10:15–15:00 ET · flatten by 16:00 ET'}
            {instrumentInfo
              ? ` · stop ~${Number(instrumentInfo.stop_pts).toFixed(0)}pt · $${Number(instrumentInfo.target_risk_dollars || instrumentInfo.stop_risk_dollars || 0).toFixed(0)} risk (${Number(instrumentInfo.lots) || '—'} lots)`
              : ''}
          </p>
        </div>
        <div className="status-pills">
          <div className={`pill ${connected ? 'online' : ''}`}>
            <span className="pill-dot" />
            {connected ? 'UI connected' : 'UI disconnected'}
          </div>
          {!status && (
            <div
              className={`pill atr5m-pill ${
                activeAtr5m?.warm
                  ? 'accent'
                  : activeAtr5m?.pts != null
                    ? 'warn'
                    : 'muted'
              }`}
              title={formatAtr5mHint(activeAtr5m, instrumentInfo?.tick_value)}
            >
              <span className="pill-dot" />
              1h 5m ATR {formatAtr5mValue(activeAtr5m)}
              {activeAtr5m?.pts != null && !activeAtr5m.warm
                ? ` (${activeAtr5m.bars}/${activeAtr5m.window_bars || 12})`
                : ''}
            </div>
          )}
          {tickCollector && tickCollector.enabled && (
            <div
              className={`pill ${tickCollector.collecting ? 'online' : ''}`}
              title={
                tickCollector.error
                  ? `Tick recorder: ${tickCollector.error}`
                  : `Tick recorder (${tickCollector.source || 'background'} · ${tickCollector.state || 'idle'}${
                      tickCollector.contract_id ? ` · ${tickCollector.contract_id}` : ''
                    })`
              }
            >
              <span className="pill-dot" />
              {tickCollector.collecting
                ? `Recording ${String(tickCollector.instrument || instrument).toUpperCase()}`
                : tickCollector.state === 'market_closed'
                  ? 'Market closed'
                  : tickCollector.state === 'error' || tickCollector.state === 'reconnecting'
                    ? 'Ticks reconnecting'
                    : 'Ticks idle'}
            </div>
          )}
          {mode === 'live' && (
            <div
              className={`pill topstep-pill ${topstepPillClass(liveSession)}`}
              title={liveSession?.reason || liveSession?.message || ''}
            >
              <span className="pill-dot" />
              {topstepSessionLabel(liveSession)}
            </div>
          )}
        </div>
      </header>

      {liveSession?.state === 'lost' && (
        <div className="session-banner">
          {liveSession.message ||
            'Topstep session lost — bot will try to reclaim. Avoid logging into the chart.'}
        </div>
      )}

      {toast && (
        <div className={`toast ${toast.error ? 'error' : ''}`}>{toast.message}</div>
      )}

      {replayProgress && (
        <div className="toast">
          Replaying {replayProgress.session_date} · {replayProgress.pct}%
          {replayProgress.done ? ' · done' : ''}
        </div>
      )}

      <section className="panel controls">
        <div className="mode-block">
          <div className="strategy-mode-row">
            <div
              className="mode-switch strategy-mode-switch"
              role="group"
              aria-label="Trading strategy mode"
            >
              {[
                {
                  id: 'value_area',
                  label: 'Value Area',
                  title: 'Existing tick Value Area fade (POC cross → VAH short / VAL long, ATR5×0.75 TP1 + runner)',
                },
                {
                  id: 'combine_vwap',
                  label: 'Combine VWAP',
                  title: 'Topstep Combine mode: RTH VWAP ±1.5σ breakout, 1× ATR stop, 1.5× ATR TP, max 2 trades/day, $1,450 day profit cap',
                },
                {
                  id: 'xfa_breakout',
                  label: 'XFA Breakout',
                  title: 'Funded XFA mode: 30m TPO VA breakout aligned with VWAP + 15m slope, BE + VWAP trail to 16:00 ET, +1.5R 0.5× house-money pyramid',
                },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`mode-btn ${
                    strategyMode === opt.id ? `active strategy-${opt.id}` : ''
                  }`}
                  disabled={running || strategyModeBusy || instrumentBusy}
                  onClick={() => switchStrategyMode(opt.id)}
                  title={opt.title}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <span className="strategy-mode-desc">
              {instrumentInfo?.strategy_rules?.setup || ''}
            </span>
          </div>

          <div className="mode-switch" role="group" aria-label="Enabled instruments">
            {[
              { id: 'mnq', label: 'MNQ', title: 'Enable MNQ only' },
              { id: 'mes', label: 'MES', title: 'Enable MES only' },
              { id: 'both', label: 'Both', title: 'Enable MNQ and MES' },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`mode-btn ${enableMode === opt.id ? 'active' : ''}`}
                disabled={running || instrumentBusy}
                onClick={() => setEnableMode(opt.id)}
                title={opt.title}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {enableMode === 'both' && (
            <div className="mode-switch" role="group" aria-label="Active instrument">
              {[
                { id: 'mnq', label: 'Trade MNQ' },
                { id: 'mes', label: 'Trade MES' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`mode-btn ${instrument === opt.id ? 'active' : ''}`}
                  disabled={running || instrumentBusy}
                  onClick={() => switchInstrument(opt.id)}
                  title={
                    opt.id === 'mes'
                      ? 'Dollar-matched MES: 24pt stop, +10pt push, $1.25/tick'
                      : 'MNQ champion: 60pt stop, +25pt push, $0.50/tick'
                  }
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          <label
            className="size-scale-field"
            title="Dollar stop-risk ladder (instrument-specific). MES floor is lower than MNQ. Lots are derived from stop × $/pt."
          >
            <span className="size-scale-label">
              Risk $
              {Number(
                instrumentInfo?.target_risk_dollars ??
                  instrumentInfo?.stop_risk_dollars ??
                  (instrument === 'mes' ? [60, 120, 240, 480] : [120, 240, 480, 720])[
                    sizeScale - 1
                  ]
              ).toFixed(0)}{' '}
              · {Number(instrumentInfo?.lots ?? '—')} lots
              {strategyMode === 'combine_vwap'
                ? ' (ATR-sized · $1,450 cap)'
                : strategyMode === 'xfa_breakout'
                  ? ` (ATR-sized + ${Math.max(1, Math.round((Number(instrumentInfo?.lots) || 1) * 0.5))} pyr @ +1.5R)`
                  : Number(instrumentInfo?.runner_lots) > 0
                    ? ` (${Number(instrumentInfo.tp1_lots)}@TP1 + ${Number(instrumentInfo.runner_lots)} runner)`
                    : ' (1@TP1)'}
            </span>
            <input
              className="runner-slider size-scale-slider"
              type="range"
              min={1}
              max={4}
              step={1}
              value={sizeScale}
              disabled={running || instrumentBusy}
              onChange={(e) => changeSizeScale(e.target.value)}
            />
            <div className="size-scale-ticks" aria-hidden="true">
              {(
                instrumentInfo?.risk_steps_dollars ||
                (instrument === 'mes'
                  ? [60, 120, 240, 480]
                  : [120, 240, 480, 720])
              ).map((d) => (
                <span key={d}>${Number(d).toFixed(0)}</span>
              ))}
            </div>
          </label>

          <div className="mode-switch" role="group" aria-label="Strategy mode">
            {[
              { id: 'test', label: 'Test' },
              { id: 'replay', label: 'Replay' },
              { id: 'live', label: 'Live' },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`mode-btn ${mode === opt.id ? 'active' : ''}`}
                disabled={running}
                onClick={() => setMode(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {mode === 'replay' && (
            <div className="replay-fields">
              <label className="field">
                <span>Session</span>
                <select
                  value={sessionDate}
                  onChange={(e) => setSessionDate(e.target.value)}
                  disabled={running || sessions.length === 0}
                >
                  {sessions.length === 0 && (
                    <option value="">No sessions found</option>
                  )}
                  {sessions.map((s) => (
                    <option key={s.date} value={s.date}>
                      {s.date}
                      {s.records ? ` · ${(s.records / 1e6).toFixed(2)}M ticks` : ''}
                      {s.include_in_primary ? '' : ' · secondary'}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Speed</span>
                <select
                  value={speed}
                  onChange={(e) => setSpeed(e.target.value)}
                  disabled={running}
                >
                  <option value="10">10x</option>
                  <option value="50">50x</option>
                  <option value="max">Max</option>
                </select>
              </label>
            </div>
          )}

          {mode === 'test' && (
            <p className="mode-hint">
              Random-walk ticks with a fixed sample value area. Session clock uses Eastern.
            </p>
          )}
          {mode === 'replay' && (
            <p className="mode-hint">
              Replays historical RTH ticks. Chart times and entry rules are Eastern.
            </p>
          )}
          {mode === 'live' && (
            <p className="mode-hint">
              Seeds today&apos;s VA from history, then streams live {instrument.toUpperCase()}. All session rules are Eastern.
            </p>
          )}

          {strategyMode === 'value_area' && (
            <div className="cvd-row" role="group" aria-label="CVD entry filters">
              <span className="cvd-label">CVD filters (5m)</span>
              <button
                type="button"
                className={`mode-btn ${cvdSlopeFilter ? 'active' : ''}`}
                disabled={!connected || cvdBusy}
                onClick={() =>
                  saveCvdFilters({ slope: !cvdSlopeFilter, div: cvdDivFilter })
                }
                title="Require CVD slope aligned with trade direction over 5 minutes"
              >
                Slope
              </button>
              <button
                type="button"
                className={`mode-btn ${cvdDivFilter ? 'active' : ''}`}
                disabled={!connected || cvdBusy}
                onClick={() =>
                  saveCvdFilters({ slope: cvdSlopeFilter, div: !cvdDivFilter })
                }
                title="Require supportive CVD swing divergence over 5 minutes"
              >
                Div
              </button>
              <span className="atr-hint">
                {status?.cvd
                  ? `samples ${status.cvd.samples || 0}${
                      status.cvd.slope_aligned == null
                        ? ''
                        : status.cvd.slope_aligned
                          ? ' · slope+'
                          : ' · slope−'
                    }${
                      status.cvd.swing_div === 1
                        ? ' · div+'
                        : status.cvd.swing_div === -1
                          ? ' · div−'
                          : ''
                    }`
                  : 'Lee-Ready from live bid/ask + prints'}
              </span>
            </div>
          )}

          <div className="atr-row">
            <label
              className="atr-label"
              title="Today-only manual fallback for 5-session 15m RTH ATR(14); atr_daily.json overrides whenever 5+ sessions exist"
            >
              5d ATR (pts)
              <input
                type="number"
                step="0.25"
                min="0"
                placeholder={
                  atrInfo?.history_pts != null
                    ? `${Number(atrInfo.history_pts).toFixed(1)} auto`
                    : 'today only'
                }
                value={atrInput}
                onChange={(e) => setAtrInput(e.target.value)}
                disabled={!connected || atrSaving}
              />
            </label>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => saveAtrLookback(false)}
              disabled={!connected || atrSaving}
            >
              {atrSaving ? 'Saving…' : 'Apply'}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => saveAtrLookback(true)}
              disabled={!connected || atrSaving || atrInfo?.manual_pts == null}
              title="Clear manual override"
            >
              Clear
            </button>
            <span className="atr-hint">
              {atrInfo?.source === 'history' && atrInfo?.lookback_pts != null
                ? `atr_daily ${Number(atrInfo.lookback_pts).toFixed(1)} pt · `
                : atrInfo?.source === 'manual' && atrInfo?.lookback_pts != null
                  ? `manual today ${Number(atrInfo.lookback_pts).toFixed(1)} pt · `
                  : ''}
              {strategyMode === 'combine_vwap'
                ? `${instrument.toUpperCase()} 5d ATR → 1.0× stop / 1.5× TP (min ${Number(instrumentInfo?.min_atr5_pts ?? 12).toFixed(0)} pt)`
                : strategyMode === 'xfa_breakout'
                  ? `${instrument.toUpperCase()} 5d ATR → 1.0× stop / VWAP trail / +1.5R pyr (min ${Number(instrumentInfo?.min_atr5_pts ?? 12).toFixed(0)} pt)`
                  : (
                    <>
                      {instrument.toUpperCase()} ATR(14) · 15m RTH · TP1 = 0.75×
                      {atrInfo?.tp1_pts != null
                        ? ` → ${Number(atrInfo.tp1_pts).toFixed(1)} pt`
                        : status?.atr?.tp1_pts != null
                          ? ` → ${Number(status.atr.tp1_pts).toFixed(1)} pt`
                          : ' (enter to size TP1)'}
                      {status?.atr?.tp1_dollars != null
                        ? ` ($${Number(status.atr.tp1_dollars).toFixed(0)})`
                        : atrInfo?.tp1_pts != null && instrumentInfo?.tick_value
                          ? ` ($${(Number(atrInfo.tp1_pts) * 4 * Number(instrumentInfo.tick_value)).toFixed(0)})`
                          : ''}
                    </>
                  )}
            </span>
          </div>
          <div className="atr-row">
            <label className="atr-label prior-label" title="Yesterday's value area high">
              VAH
              <input
                type="number"
                step="0.25"
                min="0"
                value={priorVah}
                onChange={(e) => setPriorVah(e.target.value)}
                disabled={!connected || priorSaving}
              />
            </label>
            <label className="atr-label prior-label" title="Yesterday's value area low">
              VAL
              <input
                type="number"
                step="0.25"
                min="0"
                value={priorVal}
                onChange={(e) => setPriorVal(e.target.value)}
                disabled={!connected || priorSaving}
              />
            </label>
            <label className="atr-label prior-label" title="Yesterday's RTH high">
              High
              <input
                type="number"
                step="0.25"
                min="0"
                value={priorHigh}
                onChange={(e) => setPriorHigh(e.target.value)}
                disabled={!connected || priorSaving}
              />
            </label>
            <label className="atr-label prior-label" title="Yesterday's RTH low">
              Low
              <input
                type="number"
                step="0.25"
                min="0"
                value={priorLow}
                onChange={(e) => setPriorLow(e.target.value)}
                disabled={!connected || priorSaving}
              />
            </label>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => savePriorSession(false)}
              disabled={!connected || priorSaving}
            >
              {priorSaving ? 'Saving…' : 'Apply'}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => savePriorSession(true)}
              disabled={!connected || priorSaving || priorInfo?.vah == null}
              title="Clear prior session levels"
            >
              Clear
            </button>
            <span className="atr-hint">{priorHint(priorInfo)}</span>
          </div>
        </div>

        {!running ? (
          <button
            className="btn btn-primary"
            onClick={startStrategy}
            disabled={!canStart}
          >
            {mode === 'replay' ? 'Start replay' : 'Start strategy'}
          </button>
        ) : (
          <>
            <button className="btn btn-danger" onClick={stopStrategy}>
              Stop
            </button>
            <button
              type="button"
              className={
                status?.entries_paused ? 'btn btn-primary' : 'btn btn-warning'
              }
              onClick={() => setEntriesPaused(!status?.entries_paused)}
              disabled={!connected || pausingEntries || !status}
              title="Keep collecting data and updating arm checks. Block new entries only."
            >
              {pausingEntries
                ? 'Updating…'
                : status?.entries_paused
                  ? 'Resume entries'
                  : 'Pause entries'}
            </button>
          </>
        )}

        <button
          className="btn btn-warning"
          onClick={closeAllPositions}
          disabled={!connected || closing}
          title="Flatten positions and cancel open orders"
        >
          {closing ? 'Closing…' : 'Close all positions'}
        </button>

        <button
          type="button"
          className="btn btn-ghost"
          onClick={syncBroker}
          disabled={!connected || syncing}
          title="Pull Topstep open position and reconcile engine state"
        >
          {syncing ? 'Syncing…' : 'Sync broker'}
        </button>

        <button
          type="button"
          className={`btn btn-ghost ${soundOn ? 'active-sound' : ''}`}
          onClick={() => setSoundOn((v) => !v)}
          title="Toggle trade sounds"
        >
          {soundOn ? 'Sound on' : 'Sound off'}
        </button>
      </section>

      {status && (
        <>
          <RuleIndicators status={status} />

          <section className="status-grid">
            <StatusCard
              title="Position"
              value={
                inPosition
                  ? `${status.direction.toUpperCase()} @ ${status.entry_price.toFixed(2)}`
                  : 'FLAT'
              }
              color={
                inPosition
                  ? status.direction === 'long'
                    ? 'var(--green)'
                    : 'var(--red)'
                  : 'var(--text-dim)'
              }
            />
            <StatusCard
              title="Unrealized P&L"
              value={`$${Number(status.unrealized_pnl || 0).toFixed(2)}`}
              color={(status.unrealized_pnl || 0) >= 0 ? 'var(--green)' : 'var(--red)'}
            />
            <StatusCard
              title="Daily P&L"
              hint={
                status.pnl_source === 'topstep'
                  ? "Today's Topstep fills, net of fees and commissions, plus open P&L"
                  : 'Engine realized P&L plus open P&L'
              }
              value={`$${Number(status.daily_pnl || 0).toFixed(2)}`}
              color={(status.daily_pnl || 0) >= 0 ? 'var(--green)' : 'var(--red)'}
            />
            <StatusCard
              title="Day drawdown"
              hint={
                status.drawdown?.day_open != null
                  ? `Worst realized drop from today's open $${Number(status.drawdown.day_open).toFixed(0)}. Open P&L is not included.`
                  : 'Worst realized drop from the cash balance at the start of the day'
              }
              value={`-$${Number(status.max_drawdown || 0).toFixed(2)}`}
              color={(status.max_drawdown || 0) > 0 ? 'var(--red)' : 'var(--text-dim)'}
            />
            <StatusCard
              title="Prior close"
              hint={
                status.drawdown?.basis != null
                  ? `Worst realized gap versus $${Number(status.drawdown.basis).toFixed(0)}, the starting balance or highest prior daily close.`
                  : 'Realized drawdown from the highest prior daily close'
              }
              value={`-$${Number(status.close_drawdown || 0).toFixed(2)}`}
              color={(status.close_drawdown || 0) > 0 ? 'var(--red)' : 'var(--text-dim)'}
            />
            <StatusCard title="Daily trades" value={status.daily_trades} />
            <StatusCard
              title="Commission"
              value={`$${Number(status.total_commission || 0).toFixed(2)}`}
            />
            <StatusCard
              title="1h 5m ATR"
              value={formatAtr5mValue(status.atr_5m_1h)}
              sub={formatAtr5mSub(status.atr_5m_1h)}
              color={
                status.atr_5m_1h?.pts != null
                  ? status.atr_5m_1h.warm
                    ? 'var(--accent)'
                    : 'var(--amber)'
                  : 'var(--text-dim)'
              }
              hint={formatAtr5mHint(
                status.atr_5m_1h,
                instrumentInfo?.tick_value
              )}
            />
          </section>
        </>
      )}

      {activeStrategyMode === 'value_area' && status?.profile && (
        <section className="panel profile-panel">
          <h3 className="section-title">Value area profile</h3>
          <div className="profile-row">
            <div className="profile-item">
              <span>POC</span>
              <strong>${status.profile.poc.toFixed(2)}</strong>
            </div>
            <div className="profile-item">
              <span>VAH</span>
              <strong>${status.profile.vah.toFixed(2)}</strong>
            </div>
            <div className="profile-item">
              <span>VAL</span>
              <strong>${status.profile.val.toFixed(2)}</strong>
            </div>
          </div>
        </section>
      )}

      {activeStrategyMode === 'combine_vwap' && status?.vwap && (
        <section className="panel profile-panel">
          <h3 className="section-title">Combine VWAP bands (±1.5σ)</h3>
          <div className="profile-row">
            <div className="profile-item">
              <span>VWAP</span>
              <strong>{Number(status.vwap.vwap).toFixed(2)}</strong>
            </div>
            <div className="profile-item">
              <span>+1.5σ Long</span>
              <strong>
                {status.vwap.upper != null ? Number(status.vwap.upper).toFixed(2) : '—'}
              </strong>
            </div>
            <div className="profile-item">
              <span>−1.5σ Short</span>
              <strong>
                {status.vwap.lower != null ? Number(status.vwap.lower).toFixed(2) : '—'}
              </strong>
            </div>
            <div className="profile-item">
              <span>Band Width</span>
              <strong>{Number(status.vwap.band_dist_pts || 0).toFixed(1)} pt</strong>
            </div>
            <div className="profile-item">
              <span>Daily Cap</span>
              <strong>
                {status.daily_profit_cap_hit
                  ? 'HIT ($1,450)'
                  : `$${Math.max(0, 1450 - Number(status.daily_pnl || 0)).toFixed(0)} left`}
              </strong>
            </div>
          </div>
        </section>
      )}

      {activeStrategyMode === 'xfa_breakout' && (status?.tpo || status?.vwap) && (
        <section className="panel profile-panel">
          <h3 className="section-title">XFA 30m TPO profile &amp; VWAP trend</h3>
          <div className="profile-row">
            <div className="profile-item">
              <span>TPO POC</span>
              <strong>
                {status.tpo?.poc != null ? Number(status.tpo.poc).toFixed(2) : '—'}
              </strong>
            </div>
            <div className="profile-item">
              <span>TPO VAH</span>
              <strong>
                {status.tpo?.vah != null ? Number(status.tpo.vah).toFixed(2) : '—'}
              </strong>
            </div>
            <div className="profile-item">
              <span>TPO VAL</span>
              <strong>
                {status.tpo?.val != null ? Number(status.tpo.val).toFixed(2) : '—'}
              </strong>
            </div>
            <div className="profile-item">
              <span>RTH VWAP</span>
              <strong>
                {status.vwap?.vwap != null ? Number(status.vwap.vwap).toFixed(2) : '—'}
              </strong>
            </div>
            <div className="profile-item">
              <span>15m Slope</span>
              <strong>
                {status.vwap?.slope > 0
                  ? '▲ Rising'
                  : status.vwap?.slope < 0
                    ? '▼ Falling'
                    : '— Flat'}
              </strong>
            </div>
          </div>
        </section>
      )}

      <section className="panel chart-panel">
        <div className="section-title-row">
          <h3 className="section-title">Price (Eastern)</h3>
          <div className="cloud-toolbar">
            <label className="cloud-toggle" title="Options cloud levels — visual only">
              <input
                type="checkbox"
                checked={showCloudLevels}
                onChange={(e) => setShowCloudLevels(e.target.checked)}
              />
              Cloud levels
            </label>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => loadCloudLevels(instrument, { refresh: true })}
              disabled={!connected || cloudBusy}
              title="Refresh from droidspydata.com"
            >
              {cloudBusy ? 'Refreshing…' : 'Refresh clouds'}
            </button>
          </div>
        </div>
        {showCloudLevels && (
          <CloudLevelsPanel
            info={cloudLevels}
            lastPrice={status?.last_price ?? ticks[ticks.length - 1]?.price}
          />
        )}
        {status?.trade_levels?.runner_open && (
          <RunnerTpControl
            levels={status.trade_levels}
            lastPrice={status.last_price}
            onCommit={(price) => {
              fetch('/api/trade/runner-tp', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ price }),
              })
                .then((r) => r.json())
                .then((data) => {
                  if (data?.status) setStatus(data.status);
                  if (!data?.success) {
                    showToast(data.error || 'Runner update failed', true);
                  }
                })
                .catch(() => {
                  send({ command: 'update_runner', price });
                });
            }}
          />
        )}
        <div className="chart-wrap">
          {ticks.length === 0 ? (
            <div className="empty">
              {mode === 'replay'
                ? 'Start a session replay to stream historical ticks.'
                : 'Start the strategy to stream ticks.'}
            </div>
          ) : (
            <PriceChart
              ticks={ticks}
              levels={status?.trade_levels}
              strategyMode={activeStrategyMode}
              cloudLevels={showCloudLevels ? cloudLevels?.levels : null}
            />
          )}
        </div>
      </section>

      <section className="panel trades-panel">
        <h3 className="section-title">
          Trade history
          {trades.length > 0 ? ` · total $${pnl.toFixed(2)}` : ''}
        </h3>
        {trades.length === 0 ? (
          <div className="empty">No closed trades yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Direction</th>
                  <th>Entry</th>
                  <th>Gross</th>
                  <th>Commission</th>
                  <th>Net</th>
                  <th>Exit</th>
                </tr>
              </thead>
              <tbody>
                {trades.map((t, i) => (
                  <tr key={`${t.exit_time}-${i}`}>
                    <td>{formatEtTime(t.exit_time)}</td>
                    <td>{t.direction.toUpperCase()}</td>
                    <td>{t.entry_price.toFixed(2)}</td>
                    <td className={t.gross_pnl >= 0 ? 'pnl-pos' : 'pnl-neg'}>
                      ${t.gross_pnl.toFixed(2)}
                    </td>
                    <td>${t.commission.toFixed(2)}</td>
                    <td className={t.net_pnl >= 0 ? 'pnl-pos' : 'pnl-neg'}>
                      ${t.net_pnl.toFixed(2)}
                    </td>
                    <td>
                      {t.exit_reasons?.map((r, j) => (
                        <span key={j} style={{ marginRight: 10 }}>
                          {r.kind}: {r.price.toFixed(2)}
                        </span>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <ShadowStrategies
        activeStrategy={strategyMode || activeStrategyMode}
        mode={mode}
        instrument={instrumentInfo?.instrument || instrument}
        running={running}
        ready={Boolean(instrumentInfo)}
      />
    </div>
  );
}

function StatusCard({ title, value, sub, color = 'var(--text)', hint }) {
  return (
    <div className="stat-card" style={{ '--card-accent': color }} title={hint}>
      <div className="stat-label">{title}</div>
      <div className="stat-value" style={{ color }}>
        {value}
      </div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

function formatAtr5mValue(info) {
  if (!info || info.pts == null) return '—';
  return `${Number(info.pts).toFixed(2)} pt`;
}

function formatAtr5mSub(info) {
  const windowBars = Number(info?.window_bars || 12);
  const bars = Number(info?.bars || 0);
  if (bars <= 0) return `0/${windowBars} bars`;
  return `${bars}/${windowBars} bars`;
}

function formatAtr5mHint(info, tickValue) {
  const windowBars = Number(info?.window_bars || 12);
  const bars = Number(info?.bars || 0);
  if (!info || info.pts == null) {
    return `Past hour 5-minute ATR (${bars}/${windowBars} completed 5m bars). Waiting for a completed 5m bar. Informational only.`;
  }
  const pts = Number(info.pts);
  const dollars =
    tickValue != null && Number.isFinite(Number(tickValue))
      ? ` · $${(pts * 4 * Number(tickValue)).toFixed(2)}/lot`
      : '';
  const curBar =
    info.current_bar_range_pts != null
      ? ` · current 5m bar ${Number(info.current_bar_range_pts).toFixed(2)} pt`
      : '';
  return `Past hour 5-minute ATR: ${pts.toFixed(2)} pt (${bars}/${windowBars} completed 5m bars${dollars}${curBar}). Informational only.`;
}

function snapTick(price) {
  return Math.round(Number(price) * 4) / 4;
}

const CLOUD_TONE_STROKE = {
  call: '#3dd68c',
  put: '#ff6b7a',
  neutral: '#5b9cff',
  amber: '#f0b429',
  flip: '#a371f7',
};

/** Collapse duplicate prices; keep primary wall labels when stacked. */
function dedupeCloudLevels(rows) {
  const byPrice = new Map();
  for (const row of rows || []) {
    if (row?.price == null || !Number.isFinite(Number(row.price))) continue;
    const px = Number(row.price);
    const key = px.toFixed(2);
    const prev = byPrice.get(key);
    if (!prev) {
      byPrice.set(key, { ...row, price: px, keys: [row.key] });
      continue;
    }
    prev.keys.push(row.key);
    if (row.primary && !prev.primary) {
      prev.key = row.key;
      prev.label = row.label;
      prev.tone = row.tone;
      prev.primary = true;
    }
  }
  return Array.from(byPrice.values());
}

function cloudLevelsInDomain(rows, domain) {
  if (!Array.isArray(domain) || domain[0] === 'auto') return [];
  const [lo, hi] = domain;
  return dedupeCloudLevels(rows).filter(
    (r) => r.price >= lo && r.price <= hi
  );
}

function PriceChart({
  ticks,
  levels,
  strategyMode = 'value_area',
  cloudLevels = null,
}) {
  const domain = chartDomain(ticks, levels, strategyMode);
  const visibleClouds = cloudLevelsInDomain(cloudLevels, domain);
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={ticks} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
        <XAxis
          dataKey="time"
          stroke="#5f7085"
          tick={{ fill: '#8b9bb0', fontSize: 11 }}
          minTickGap={24}
        />
        <YAxis
          domain={domain}
          stroke="#5f7085"
          tick={{ fill: '#8b9bb0', fontSize: 11 }}
          width={64}
          tickFormatter={(v) => Number(v).toFixed(0)}
        />
        <Tooltip
          contentStyle={{
            background: '#121820',
            border: '1px solid rgba(255,255,255,0.1)',
            borderRadius: 10,
            color: '#e8eef6',
          }}
        />
        <Legend
          wrapperStyle={{ color: '#8b9bb0', fontSize: 12 }}
          iconType="plainline"
        />
        <Line
          type="monotone"
          dataKey="price"
          name="Price"
          stroke="#5b9cff"
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
        {strategyMode === 'value_area' && (
          <>
            <Line
              type="monotone"
              dataKey="poc"
              name="POC"
              stroke="#f0b429"
              strokeWidth={1.5}
              strokeDasharray="4 3"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="vah"
              name="VAH"
              stroke="#3dd68c"
              strokeWidth={1.5}
              strokeDasharray="2 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="val"
              name="VAL"
              stroke="#ff6b7a"
              strokeWidth={1.5}
              strokeDasharray="2 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          </>
        )}
        {strategyMode === 'combine_vwap' && (
          <>
            <Line
              type="monotone"
              dataKey="vwap"
              name="VWAP"
              stroke="#f0b429"
              strokeWidth={1.5}
              strokeDasharray="4 3"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="vwapUpper"
              name="+1.5σ"
              stroke="#3dd68c"
              strokeWidth={1.5}
              strokeDasharray="2 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="vwapLower"
              name="−1.5σ"
              stroke="#ff6b7a"
              strokeWidth={1.5}
              strokeDasharray="2 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          </>
        )}
        {strategyMode === 'xfa_breakout' && (
          <>
            <Line
              type="monotone"
              dataKey="vwap"
              name="VWAP Trail"
              stroke="#a371f7"
              strokeWidth={1.7}
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="tpoPoc"
              name="TPO POC"
              stroke="#f0b429"
              strokeWidth={1.4}
              strokeDasharray="4 3"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="tpoVah"
              name="TPO VAH"
              stroke="#3dd68c"
              strokeWidth={1.5}
              strokeDasharray="2 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="tpoVal"
              name="TPO VAL"
              stroke="#ff6b7a"
              strokeWidth={1.5}
              strokeDasharray="2 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          </>
        )}
        {visibleClouds.map((row) => {
          const stroke = CLOUD_TONE_STROKE[row.tone] || CLOUD_TONE_STROKE.neutral;
          const label =
            row.keys && row.keys.length > 1
              ? `${row.key}+`
              : row.key;
          return (
            <ReferenceLine
              key={`cloud-${row.price}-${row.key}`}
              y={row.price}
              stroke={stroke}
              strokeWidth={row.primary ? 1.25 : 1}
              strokeDasharray={row.primary ? '6 3' : '2 5'}
              strokeOpacity={row.primary ? 0.9 : 0.55}
              label={
                row.primary
                  ? { value: label, fill: stroke, fontSize: 10, position: 'insideTopRight' }
                  : undefined
              }
            />
          );
        })}
        {levels?.entry != null && (
          <ReferenceLine
            y={levels.entry}
            stroke="#8b9bb0"
            strokeDasharray="3 3"
            label={{ value: 'Entry', fill: '#8b9bb0', fontSize: 11 }}
          />
        )}
        {levels?.tp1 != null && levels.tp1_open && (
          <ReferenceLine
            y={levels.tp1}
            stroke="#3dd68c"
            strokeWidth={1.5}
            label={{
              value: strategyMode === 'combine_vwap' ? 'TP 1.5R' : 'TP1',
              fill: '#3dd68c',
              fontSize: 11,
            }}
          />
        )}
        {levels?.runner != null && levels.runner_open && (
          <ReferenceLine
            y={levels.runner}
            stroke="#5b9cff"
            strokeWidth={2}
            label={{ value: 'Runner TP', fill: '#5b9cff', fontSize: 11 }}
          />
        )}
        {levels?.pyramid_trigger != null && !levels.pyramid_done && (
          <ReferenceLine
            y={levels.pyramid_trigger}
            stroke="#a371f7"
            strokeDasharray="4 3"
            label={{ value: 'Pyramid +1.5R', fill: '#a371f7', fontSize: 11 }}
          />
        )}
        {levels?.pyramid_entry != null && levels.pyramid_open && (
          <ReferenceLine
            y={levels.pyramid_entry}
            stroke="#a371f7"
            strokeWidth={1.5}
            label={{
              value: `Pyr +${levels.pyramid_lots}`,
              fill: '#a371f7',
              fontSize: 11,
            }}
          />
        )}
        {levels?.stop != null && levels.stop_open && (
          <ReferenceLine
            y={levels.stop}
            stroke="#ff6b7a"
            strokeWidth={1.5}
            label={{
              value: levels.vwap_trail_armed ? 'VWAP Stop' : 'Stop',
              fill: '#ff6b7a',
              fontSize: 11,
            }}
          />
        )}
      </LineChart>
    </ResponsiveContainer>
  );
}

function chartDomain(ticks, levels, strategyMode = 'value_area') {
  const vals = [];
  for (const t of ticks || []) {
    if (t.price != null) vals.push(t.price);
    if (strategyMode === 'combine_vwap') {
      if (t.vwap != null) vals.push(t.vwap);
      if (t.vwapUpper != null) vals.push(t.vwapUpper);
      if (t.vwapLower != null) vals.push(t.vwapLower);
    } else if (strategyMode === 'xfa_breakout') {
      if (t.vwap != null) vals.push(t.vwap);
      if (t.tpoPoc != null) vals.push(t.tpoPoc);
      if (t.tpoVah != null) vals.push(t.tpoVah);
      if (t.tpoVal != null) vals.push(t.tpoVal);
    } else {
      if (t.poc != null) vals.push(t.poc);
      if (t.vah != null) vals.push(t.vah);
      if (t.val != null) vals.push(t.val);
    }
  }
  if (levels) {
    for (const key of ['entry', 'tp1', 'runner', 'stop', 'pyramid_trigger', 'pyramid_entry']) {
      if (levels[key] != null) vals.push(levels[key]);
    }
  }
  if (!vals.length) return ['auto', 'auto'];
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.08, 4);
  return [lo - pad, hi + pad];
}

function CloudLevelsPanel({ info, lastPrice }) {
  if (!info) {
    return (
      <div className="cloud-panel">
        <div className="cloud-meta">Cloud levels · loading…</div>
      </div>
    );
  }
  if (!info.success && !(info.levels || []).length) {
    return (
      <div className="cloud-panel">
        <div className="cloud-meta cloud-meta-warn">
          Cloud levels unavailable{info.error ? `: ${info.error}` : ''}
        </div>
      </div>
    );
  }
  const rows = [...(info.levels || [])].sort(
    (a, b) => Number(b.price) - Number(a.price)
  );
  const near =
    lastPrice != null && Number.isFinite(Number(lastPrice))
      ? Number(lastPrice)
      : null;
  return (
    <div className="cloud-panel">
      <div className="cloud-meta">
        <span>
          Cloud levels · {(info.family || 'nq').toUpperCase()} · visual only
        </span>
        <span>
          {info.data_date ? `date ${info.data_date}` : ''}
          {info.last_update ? ` · updated ${info.last_update}` : ''}
        </span>
        {info.warning ? (
          <span className="cloud-meta-warn"> · stale: {info.warning}</span>
        ) : null}
      </div>
      <div className="cloud-chips">
        {rows.map((row) => {
          const dist =
            near != null
              ? Math.abs(Number(row.price) - near)
              : null;
          const far = dist != null && dist > 200;
          return (
            <div
              key={`${row.key}-${row.price}`}
              className={`cloud-chip tone-${row.tone || 'neutral'}${
                far ? ' cloud-chip-far' : ''
              }`}
              title={row.label}
            >
              <em>{row.key}</em>
              <strong>{Number(row.price).toFixed(2)}</strong>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function RunnerTpControl({ levels, lastPrice, onCommit }) {
  const [draft, setDraft] = useState(levels.runner);
  const dragging = useRef(false);

  useEffect(() => {
    if (!dragging.current && levels.runner != null) {
      setDraft(levels.runner);
    }
  }, [levels.runner]);

  const entry = levels.entry;
  const isLong = levels.direction === 'long';
  // Allow runner from just beyond entry out to a wide favorable band
  const min = isLong ? entry + 0.25 : (lastPrice != null ? Math.min(lastPrice, entry) - 80 : entry - 80);
  const max = isLong
    ? (lastPrice != null ? Math.max(lastPrice, entry) + 80 : entry + 80)
    : entry - 0.25;

  const commit = (raw) => {
    const price = snapTick(raw);
    setDraft(price);
    onCommit(price);
  };

  return (
    <div className="runner-tp">
      <div className="runner-tp-head">
        <span>Runner TP (drag to amend limit)</span>
        <strong>{Number(draft).toFixed(2)}</strong>
      </div>
      <input
        type="range"
        className="runner-slider"
        min={Math.min(min, max)}
        max={Math.max(min, max)}
        step={0.25}
        value={draft}
        onMouseDown={() => {
          dragging.current = true;
        }}
        onTouchStart={() => {
          dragging.current = true;
        }}
        onChange={(e) => setDraft(Number(e.target.value))}
        onMouseUp={(e) => {
          dragging.current = false;
          commit(e.target.value);
        }}
        onTouchEnd={(e) => {
          dragging.current = false;
          commit(e.target.value);
        }}
      />
      <div className="runner-tp-meta">
        <span>Entry {entry?.toFixed(2)}</span>
        {levels.tp1_open && levels.tp1 != null && (
          <span>TP1 {levels.tp1.toFixed(2)}</span>
        )}
        {levels.stop != null && <span>Stop {levels.stop.toFixed(2)}</span>}
      </div>
    </div>
  );
}

function RuleIndicators({ status }) {
  const smode = status.strategy_mode || 'value_area';
  const inPosition = status.in_position;
  const armed = !!status.armed;
  const triggerSide = status.trigger_side;
  const triggerPrice = status.trigger_price;
  const lastPrice = status.last_price;
  const canEnter = !!status.can_enter;
  const atr = status.atr || {};
  const vwap = status.vwap || {};
  const maxTrades = Number(status.max_daily_trades || 5);
  const tradesUsed = Number(status.daily_trades || 0);

  let armDetail = 'Waiting for POC cross to arm';
  if (inPosition) {
    const pyrText =
      smode === 'xfa_breakout'
        ? status.trade_levels?.pyramid_done
          ? ' · pyramid active (0R floor)'
          : status.trade_levels?.vwap_trail_armed
            ? ' · BE + VWAP trail active'
            : ' · trailing stop arms at +1R'
        : '';
    armDetail = `In ${status.direction} (${status.trade_levels?.lots || 0} lots)${pyrText}`;
  } else if (smode === 'combine_vwap') {
    if (status.daily_profit_cap_hit) {
      armDetail = 'Daily profit cap ($1,450) reached — done for today';
    } else if (armed && vwap.upper != null && vwap.lower != null) {
      armDetail = `Inside VWAP ±1.5σ — breakout LONG > ${Number(vwap.upper).toFixed(2)} or SHORT < ${Number(vwap.lower).toFixed(2)}`;
    } else {
      armDetail = 'Waiting for price inside VWAP ±1.5σ before next breakout';
    }
  } else if (smode === 'xfa_breakout') {
    if (armed && triggerSide === 'long' && triggerPrice != null) {
      armDetail = `Armed LONG — breaks above TPO VAH ${triggerPrice.toFixed(2)} (needs VWAP & 15m slope ▲)`;
    } else if (armed && triggerSide === 'short' && triggerPrice != null) {
      armDetail = `Armed SHORT — breaks below TPO VAL ${triggerPrice.toFixed(2)} (needs VWAP & 15m slope ▼)`;
    } else {
      armDetail = 'Waiting for 30m TPO POC cross to arm breakout';
    }
  } else if (armed && triggerSide === 'short' && triggerPrice != null) {
    armDetail = `Armed SHORT — fires on cross up through VAH ${triggerPrice.toFixed(2)}`;
  } else if (armed && triggerSide === 'long' && triggerPrice != null) {
    armDetail = `Armed LONG — fires on cross down through VAL ${triggerPrice.toFixed(2)}`;
  } else if (status.state === 'flat' && status.origin === 0) {
    armDetail = 'Flat — establishing origin vs POC';
  }

  const lastVsTrigger =
    armed && lastPrice != null && triggerPrice != null && smode !== 'combine_vwap'
      ? `Last ${lastPrice.toFixed(2)} · trigger ${triggerPrice.toFixed(2)}`
      : null;

  const tp1Label =
    smode === 'combine_vwap'
      ? atr.lookback_pts != null
        ? `ATR5 ${Number(atr.lookback_pts).toFixed(1)} pt`
        : 'ATR5 —'
      : smode === 'xfa_breakout'
        ? atr.lookback_pts != null
          ? `ATR5 ${Number(atr.lookback_pts).toFixed(1)} pt`
          : 'ATR5 —'
        : atr.tp1_pts != null
          ? `TP1 ${Number(atr.tp1_pts).toFixed(1)} pt`
          : 'TP1 —';
  const atrSource =
    atr.source === 'manual'
      ? 'manual'
      : atr.source === 'history'
        ? 'auto history'
        : atr.source === 'static'
          ? 'static'
          : 'need ATR';

  return (
    <section className="panel rules-panel">
      <div className="rules-header">
        <h3 className="section-title">
          Rules · {status.strategy_mode_label || 'Value Area'}
        </h3>
        <span
          className={`rules-ready ${
            status.entries_paused || status.daily_profit_cap_hit
              ? 'paused'
              : canEnter
                ? 'on'
                : ''
          }`}
        >
          {status.daily_profit_cap_hit
            ? 'Profit cap hit'
            : status.entries_paused
              ? 'Entries paused'
              : canEnter
                ? 'Ready to fire'
                : inPosition
                  ? 'In trade'
                  : 'Not ready'}
        </span>
      </div>
      <div className="rules-grid">
        <RulePill
          label={smode === 'value_area' ? 'VA seeded' : 'Session seeded'}
          on={!!status.entries_enabled}
          hint="Entries unlock after intraday profile / VWAP seeding completes"
        />
        <RulePill
          label={status.entries_paused ? 'Entries paused' : 'Entries live'}
          on={!status.entries_paused}
          warn={!!status.entries_paused}
          hint={
            status.entries_paused
              ? 'No new orders. Arming, price, and exits still run.'
              : 'New entries allowed when the other checks pass'
          }
        />
        <RulePill
          label="Entry window"
          on={!!status.entry_window_open}
          hint={
            status.friday_blocked
              ? 'Blocked: no Friday entries'
              : smode === 'xfa_breakout'
                ? '10:15–14:00 ET (Fridays allowed)'
                : smode === 'combine_vwap'
                  ? '10:15–15:00 ET (Fridays allowed)'
                  : '10:15–15:00 ET'
          }
          warn={!!status.friday_blocked}
        />
        <RulePill
          label="RTH"
          on={!!status.rth_active}
          hint="09:30–16:00 ET"
        />
        {smode === 'combine_vwap' ? (
          <>
            <RulePill
              label={armed ? 'Inside ±1.5σ' : 'Outside ±1.5σ'}
              on={armed && !inPosition}
              warn={inPosition}
              hint={armDetail}
            />
            <RulePill
              label="Band width"
              on={status.poc_distance_ok === true}
              muted={status.poc_distance_ok == null}
              hint="1.5σ band distance must be ≥ 0.4× ATR5"
            />
            <RulePill
              label={status.daily_profit_cap_hit ? 'Cap hit' : 'Cap <$1,450'}
              on={!status.daily_profit_cap_hit}
              warn={!!status.daily_profit_cap_hit}
              hint="Auto-flattens & halts entries at +$1,450 to protect Topstep 50% consistency rule"
            />
            <RulePill
              label={`Trades ${tradesUsed}/${maxTrades}`}
              on={tradesUsed < maxTrades}
              warn={tradesUsed >= maxTrades}
              hint="Combine VWAP caps at 2 trades per day"
            />
          </>
        ) : smode === 'xfa_breakout' ? (
          <>
            <RulePill
              label={
                armed
                  ? triggerSide === 'long'
                    ? 'Armed LONG @ TPO VAH'
                    : 'Armed SHORT @ TPO VAL'
                  : 'TPO Armed'
              }
              on={armed && !inPosition}
              warn={inPosition}
              hint={armDetail}
            />
            <RulePill
              label="TPO distance"
              on={status.poc_distance_ok === true}
              muted={status.poc_distance_ok == null}
              hint="TPO edge must be ≥ 0.5× ATR5 from TPO POC"
            />
            <RulePill
              label={
                vwap.slope > 0
                  ? 'VWAP slope ▲'
                  : vwap.slope < 0
                    ? 'VWAP slope ▼'
                    : 'VWAP slope —'
              }
              on={
                (triggerSide === 'long' && vwap.slope > 0) ||
                (triggerSide === 'short' && vwap.slope < 0) ||
                (!armed && vwap.slope !== 0)
              }
              muted={vwap.slope === 0}
              warn={
                (triggerSide === 'long' && vwap.slope <= 0) ||
                (triggerSide === 'short' && vwap.slope >= 0)
              }
              hint="15-minute RTH VWAP slope must align with breakout direction"
            />
            <RulePill
              label={`Trades ${tradesUsed}/${maxTrades}`}
              on={tradesUsed < maxTrades}
              warn={tradesUsed >= maxTrades}
              hint="XFA Breakout caps at 2 trades per day (adds before 14:00 ET)"
            />
          </>
        ) : (
          <>
            <RulePill
              label={
                armed
                  ? triggerSide === 'short'
                    ? 'Armed SHORT @ VAH'
                    : 'Armed LONG @ VAL'
                  : 'Armed'
              }
              on={armed && !inPosition}
              warn={inPosition}
              hint={armDetail}
            />
            <RulePill
              label="POC distance"
              on={status.poc_distance_ok === true}
              muted={status.poc_distance_ok == null}
              hint="VA line must be ≥30 pts from POC"
            />
          </>
        )}
        <RulePill
          label={tp1Label}
          on={!!atr.warm}
          muted={!atr.warm}
          hint={
            smode === 'value_area'
              ? `ATR(14) on 15m RTH · mean prior 5 days × 0.75 · ${atrSource}`
              : `ATR(14) on 15m RTH · min ${Number(atr.min_atr5_pts || 12).toFixed(0)} pt · ${atrSource}`
          }
        />
        {smode === 'value_area' && (
          <RulePill
            label={
              status.cvd?.slope_filter || status.cvd?.div_filter
                ? `CVD ${[
                    status.cvd.slope_filter ? 'slope' : null,
                    status.cvd.div_filter ? 'div' : null,
                  ]
                    .filter(Boolean)
                    .join('+')}`
                : 'CVD'
            }
            on={
              !(status.cvd?.slope_filter || status.cvd?.div_filter) ||
              status.cvd?.ok === true
            }
            muted={!(status.cvd?.slope_filter || status.cvd?.div_filter)}
            warn={
              (status.cvd?.slope_filter || status.cvd?.div_filter) &&
              status.cvd?.ok === false
            }
            hint={
              status.cvd?.slope_filter || status.cvd?.div_filter
                ? `${status.cvd.reason || ''} · samples ${status.cvd.samples || 0}`
                : 'Optional 5m CVD slope / divergence entry filter'
            }
          />
        )}
        <RulePill
          label={priorGapLabel(status.prior_day)}
          on={status.prior_day?.gap === 'outside_value'}
          warn={status.prior_day?.gap === 'outside_range'}
          muted={
            !status.prior_day ||
            status.prior_day.gap === 'unset' ||
            status.prior_day.gap === 'waiting_open' ||
            status.prior_day.gap === 'saved_for_next'
          }
          hint={priorHint(status.prior_day)}
        />
        <RulePill
          label={brokerLabel(status.broker)}
          on={Boolean(status.broker?.synced_at) && !status.broker?.desync}
          warn={Boolean(status.broker?.desync)}
          muted={!status.broker?.synced_at}
          hint="Topstep open size vs local engine"
        />
      </div>
      <p className="rules-detail">
        {armDetail}
        {status.entries_paused
          ? ' · paused: a cross while paused is not filled'
          : ''}
        {lastVsTrigger ? ` · ${lastVsTrigger}` : ''}
        {status.broker?.note
          ? ` · broker ${String(status.broker.note).replaceAll('_', ' ')}`
          : ''}
      </p>
    </section>
  );
}

function priorGapLabel(prior) {
  const gap = prior?.gap;
  if (gap === 'outside_value') return 'Outside value';
  if (gap === 'outside_range') return 'Outside range';
  if (gap === 'inside') return 'Inside value';
  if (gap === 'saved_for_next') return 'Prior saved';
  if (gap === 'waiting_open') return 'Prior day';
  return 'Prior day';
}

function priorHint(prior) {
  if (!prior || prior.gap === 'unset' || prior.vah == null) {
    return 'Yesterday’s VAH, VAL, high, and low. Saved automatically at 16:00 ET if the bot is running.';
  }
  const levels = `VAH ${Number(prior.vah).toFixed(2)} · VAL ${Number(prior.val).toFixed(2)} · H ${Number(prior.high).toFixed(2)} · L ${Number(prior.low).toFixed(2)}`;
  const from =
    prior.source === 'close'
      ? `Saved at the close of ${prior.session_date}`
      : `Manual for ${prior.session_date}`;
  if (prior.gap === 'saved_for_next') {
    return `${from}. Used on the next session. ${levels}`;
  }
  if (prior.gap === 'waiting_open') {
    return `${from}. Waiting for the 9:30 ET open. ${levels}`;
  }
  const open = prior.open != null ? `Open ${Number(prior.open).toFixed(2)}. ` : '';
  if (prior.gap === 'outside_value') {
    return `${open}Outside yesterday’s value, inside yesterday’s range. ${from}. ${levels}`;
  }
  if (prior.gap === 'outside_range') {
    return `${open}Open is outside yesterday’s high/low. Not the day to size up. ${from}. ${levels}`;
  }
  return `${open}Open is inside yesterday’s value. ${from}. ${levels}`;
}

function brokerLabel(broker) {
  if (!broker?.synced_at) return 'Broker';
  const signed = Number(broker.signed_size || 0);
  if (signed === 0) return 'Broker flat';
  return `Broker ${signed > 0 ? 'LONG' : 'SHORT'} ${Math.abs(signed)}`;
}

function resolveTopstepSession(session, status) {
  const fromStatus = status?.topstep_session;
  if (fromStatus?.state && fromStatus.state !== 'unknown') {
    return fromStatus;
  }
  if (session?.state && session.state !== 'unknown') {
    return session;
  }
  // Broker sync succeeding is a strong signal auth is fine even if the
  // explicit session event was missed (e.g. page loaded mid-run).
  if (status?.broker?.synced_at && !status?.broker?.desync) {
    return { state: 'ok', message: 'Topstep session ok' };
  }
  return session || fromStatus || { state: 'unknown' };
}

function topstepSessionLabel(session) {
  if (!session?.state || session.state === 'unknown') return 'Topstep connecting';
  if (session.state === 'ok') return 'Topstep OK';
  if (session.state === 'reclaiming') return 'Topstep reclaiming';
  if (session.state === 'lost') return 'Topstep LOST';
  return `Topstep ${session.state}`;
}

function topstepPillClass(session) {
  const state = session?.state;
  if (state === 'ok') return 'online';
  if (state === 'reclaiming' || state === 'unknown' || !state) return 'warn';
  if (state === 'lost') return 'offline';
  return 'warn';
}

function RulePill({ label, on, warn = false, muted = false, hint }) {
  const tone = muted ? 'muted' : warn ? 'warn' : on ? 'on' : 'off';
  return (
    <div className={`rule-pill ${tone}`} title={hint}>
      <span className="rule-dot" aria-hidden />
      <span className="rule-label">{label}</span>
    </div>
  );
}

export default App;
