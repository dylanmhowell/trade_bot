import React, { useEffect, useState } from 'react';

const STRATEGIES = [
  { id: 'value_area', label: 'Value Area' },
  { id: 'combine_vwap', label: 'Combine VWAP' },
  { id: 'xfa_breakout', label: 'XFA Breakout' },
];

function money(value) {
  const n = Number(value) || 0;
  const abs = Math.abs(n).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (n > 0) return `+$${abs}`;
  if (n < 0) return `−$${abs}`;
  return `$${abs}`;
}

function pnlClass(value) {
  if (value > 0) return 'pnl-pos';
  if (value < 0) return 'pnl-neg';
  return '';
}

function timeEt(value) {
  if (!value) return '';
  return new Date(value).toLocaleTimeString('en-US', {
    timeZone: 'America/New_York',
    hour: 'numeric',
    minute: '2-digit',
  });
}

function dayLabel(value) {
  if (!value) return '';
  const [y, m, d] = value.split('-').map(Number);
  return new Date(y, m - 1, d).toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
  });
}

export default function ShadowStrategies({ activeStrategy, mode, instrument, running, ready }) {
  const [data, setData] = useState(null);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    setData(null);
  }, [mode, instrument]);

  useEffect(() => {
    let cancelled = false;
    let timer;
    const controller = new AbortController();

    const poll = async () => {
      try {
        const res = await fetch(
          `/api/strategy/shadow?view=${encodeURIComponent(mode || '')}`,
          { signal: controller.signal }
        );
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const next = await res.json();
        if (!cancelled) setData(next);
      } catch (err) {
        if (!cancelled) {
          setData({ success: false, state: 'error', error: String(err.message || err) });
        }
      } finally {
        if (!cancelled) timer = setTimeout(poll, 2000);
      }
    };

    if (ready) poll();
    return () => {
      cancelled = true;
      controller.abort();
      clearTimeout(timer);
    };
  }, [activeStrategy, mode, instrument, running, ready]);

  const state = data?.state || 'loading';
  const byMode = Object.fromEntries(
    (data?.strategies || []).map((s) => [s.strategy_mode, s])
  );
  const others = STRATEGIES.filter((s) => s.id !== activeStrategy).map((s) => ({
    ...s,
    ...(byMode[s.id] || {}),
  }));

  let statusText = '';
  if (state === 'error') statusText = 'Unavailable';
  else if (state === 'loading') statusText = 'Loading…';
  else if (state === 'catching_up') statusText = 'Calculating…';
  else if (state === 'waiting') statusText = 'Waiting for ticks';
  else if (state === 'closed') statusText = 'Session closed';
  else if (data?.last_tick) statusText = `As of ${timeEt(data.last_tick)} ET`;

  const available = (s) =>
    state !== 'error' &&
    (s.state === 'running' || s.state === 'closed') &&
    s.daily_pnl != null;

  return (
    <footer className="shadow-bar" aria-label="Shadow strategy daily results">
      {expanded && (
        <div className="shadow-details" id="shadow-details">
          <p className="shadow-note">
            Simulated trades at each strategy&apos;s default risk. Daily P&amp;L includes
            commissions on closed trades and the current value of open positions.
            {data?.partial_day && data?.first_tick
              ? ` Recorded data for this day starts at ${timeEt(data.first_tick)} ET.`
              : ''}
          </p>
          {state === 'error' && (
            <p className="shadow-note pnl-neg">{data?.error || 'Shadow results are unavailable.'}</p>
          )}
          <div className="shadow-detail-grid">
            {others.map((s) => (
              <div key={s.id}>
                <h4>{s.label}</h4>
                {available(s) ? (
                  <>
                    <div className="shadow-detail-summary">
                      Realized {money(s.realized_pnl)} · Open {money(s.unrealized_pnl)}
                      {' · '}${Number(s.risk_dollars || 0).toFixed(0)} risk
                    </div>
                    {s.trade_history?.length ? (
                      <ul>
                        {s.trade_history.map((t, i) => (
                          <li key={`${t.exit_time}-${i}`}>
                            <span>{timeEt(t.entry_time)}–{timeEt(t.exit_time)} ET</span>
                            <span>{t.direction}</span>
                            <span className={pnlClass(t.net_pnl)}>{money(t.net_pnl)}</span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <div className="shadow-detail-summary">No closed trades.</div>
                    )}
                  </>
                ) : (
                  <div className="shadow-detail-summary">{statusText || 'Loading…'}</div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
      <div className="shadow-inner">
        <div className="shadow-title">
          <strong>Shadow</strong>
          {data?.date && (
            <span>
              {data.source === 'replay' ? 'Replay · ' : ''}
              {String(data.instrument || '').toUpperCase()} · {dayLabel(data.date)}
            </span>
          )}
        </div>
        <div className="shadow-results">
          {others.map((s) => (
            <div className="shadow-result" key={s.id}>
              <span className="shadow-name">{s.label}</span>
              {available(s) ? (
                <>
                  <strong className={`shadow-pnl ${pnlClass(s.daily_pnl)}`}>
                    {money(s.daily_pnl)}
                  </strong>
                  <span className="shadow-trades">
                    {s.trades} {s.trades === 1 ? 'trade' : 'trades'}
                    {s.position && s.position !== 'flat' ? ` · ${s.position} open` : ''}
                  </span>
                </>
              ) : (
                <span className="shadow-pnl">—</span>
              )}
            </div>
          ))}
        </div>
        <div className="shadow-meta">
          {data?.partial_day && (
            <span
              className="shadow-partial"
              title={`Recorded data starts at ${timeEt(data.first_tick)} ET`}
            >
              Partial data
            </span>
          )}
          <span title={data?.error || undefined}>{statusText}</span>
          <button
            type="button"
            className="shadow-toggle"
            aria-expanded={expanded}
            aria-controls={expanded ? 'shadow-details' : undefined}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? 'Hide' : 'Details'}
          </button>
        </div>
      </div>
    </footer>
  );
}
