import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceArea,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./trade-days.css";

function money(n) {
  const sign = n < 0 ? "-" : "+";
  return `${sign}$${Math.abs(n).toFixed(0)}`;
}

function DayChart({ day, activeTradeIds }) {
  const bars = day.bars || [];
  const trades = (day.trades || []).filter((t) => activeTradeIds.has(t.id));

  const yPad = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const b of bars) {
      lo = Math.min(lo, b.l, b.val);
      hi = Math.max(hi, b.h, b.vah);
    }
    for (const t of trades) {
      lo = Math.min(lo, t.stop0, t.entry, t.tp1, t.opp);
      hi = Math.max(hi, t.stop0, t.entry, t.tp1, t.opp);
    }
    if (!Number.isFinite(lo)) return [0, 1];
    const pad = Math.max(8, (hi - lo) * 0.06);
    return [lo - pad, hi + pad];
  }, [bars, trades]);

  const xTicks = useMemo(() => {
    const want = ["09:30", "10:15", "11:00", "12:00", "13:00", "14:00", "15:00", "15:55"];
    const have = new Set(bars.map((b) => b.t));
    return want.filter((t) => have.has(t));
  }, [bars]);

  return (
    <ResponsiveContainer width="100%" height={460}>
      <ComposedChart data={bars} margin={{ top: 20, right: 16, left: 8, bottom: 8 }}>
        <CartesianGrid stroke="rgba(255,255,255,0.08)" vertical={false} />
        <XAxis
          dataKey="t"
          ticks={xTicks}
          tick={{ fill: "#9aa3b2", fontSize: 11 }}
          stroke="rgba(255,255,255,0.2)"
        />
        <YAxis
          domain={yPad}
          tick={{ fill: "#9aa3b2", fontSize: 11 }}
          stroke="rgba(255,255,255,0.2)"
          width={58}
          tickFormatter={(v) => Number(v).toFixed(0)}
        />
        <Tooltip
          contentStyle={{
            background: "#141820",
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: 8,
          }}
          labelStyle={{ color: "#c8d0dc" }}
          formatter={(value, name) => [Number(value).toFixed(2), name]}
        />
        <Legend />

        {trades.map((tr) => {
          const riskLo = Math.min(tr.entry, tr.stop0);
          const riskHi = Math.max(tr.entry, tr.stop0);
          const rewLo = Math.min(tr.entry, tr.tp1);
          const rewHi = Math.max(tr.entry, tr.tp1);
          const x1 = tr.entry_t;
          const x2 = tr.exit_t || tr.entry_t;
          return (
            <React.Fragment key={`box-${tr.id}`}>
              <ReferenceArea
                x1={x1}
                x2={x2}
                y1={riskLo}
                y2={riskHi}
                fill="rgba(248, 113, 113, 0.22)"
                stroke="rgba(248, 113, 113, 0.55)"
                strokeOpacity={0.8}
                ifOverflow="extendDomain"
              />
              <ReferenceArea
                x1={x1}
                x2={x2}
                y1={rewLo}
                y2={rewHi}
                fill="rgba(61, 214, 140, 0.18)"
                stroke="rgba(61, 214, 140, 0.5)"
                strokeOpacity={0.8}
                ifOverflow="extendDomain"
              />
              <ReferenceLine
                y={tr.opp}
                stroke="rgba(61, 214, 140, 0.55)"
                strokeDasharray="4 4"
                label={{
                  value: `T${tr.id + 1} opp`,
                  fill: "#9aa3b2",
                  fontSize: 10,
                  position: "insideTopRight",
                }}
              />
            </React.Fragment>
          );
        })}

        <Line
          type="stepAfter"
          dataKey="vah"
          name="VAH"
          stroke="#f0b429"
          strokeDasharray="5 4"
          dot={false}
          strokeWidth={1.25}
          isAnimationActive={false}
          legendType="plainline"
        />
        <Line
          type="stepAfter"
          dataKey="val"
          name="VAL"
          stroke="#5b8def"
          strokeDasharray="5 4"
          dot={false}
          strokeWidth={1.25}
          isAnimationActive={false}
          legendType="plainline"
        />
        <Line
          type="stepAfter"
          dataKey="poc"
          name="POC"
          stroke="#c4b5fd"
          strokeDasharray="2 4"
          dot={false}
          strokeWidth={1}
          isAnimationActive={false}
          legendType="plainline"
        />
        <Line
          type="monotone"
          dataKey="c"
          name="1m close"
          stroke="#8b95a8"
          dot={false}
          strokeWidth={1.6}
          isAnimationActive={false}
        />

        {trades.map((tr) => (
          <React.Fragment key={`marks-${tr.id}`}>
            <ReferenceDot
              x={tr.entry_t}
              y={tr.entry}
              r={7}
              fill={tr.dir === "long" ? "#3dd68c" : "#f87171"}
              stroke="#0c0f14"
              strokeWidth={2}
              label={{
                value: `${tr.dir === "long" ? "L" : "S"} ${money(tr.net)}`,
                position: tr.dir === "long" ? "bottom" : "top",
                fill: tr.dir === "long" ? "#3dd68c" : "#f87171",
                fontSize: 11,
              }}
            />
            {tr.legs.map((leg, i) => (
              <ReferenceDot
                key={`${tr.id}-leg-${i}`}
                x={leg.exit_t}
                y={leg.exit_px}
                r={5}
                fill={
                  leg.reason === "stop"
                    ? "#f87171"
                    : leg.reason === "tp1"
                      ? "#3dd68c"
                      : "#e8edf5"
                }
                stroke="#0c0f14"
                strokeWidth={1.5}
                label={{
                  value: leg.reason,
                  position: "top",
                  fill: "#9aa3b2",
                  fontSize: 10,
                }}
              />
            ))}
          </React.Fragment>
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function App() {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const [tab, setTab] = useState("best");
  const [dayIdx, setDayIdx] = useState(0);
  const [activeTradeIds, setActiveTradeIds] = useState(() => new Set());

  useEffect(() => {
    let cancelled = false;
    let previous = null;
    async function load() {
      try {
        const res = await fetch("/extreme-trade-days.json", { cache: "no-store" });
        if (!res.ok) {
          throw new Error(
            res.status === 404
              ? "extreme-trade-days.json not found; run export_extreme_trade_days.py"
              : `HTTP ${res.status}`
          );
        }
        const text = await res.text();
        if (!cancelled) {
          if (text !== previous) {
            setData(JSON.parse(text));
            previous = text;
          }
          setErr(null);
        }
      } catch (e) {
        if (!cancelled) setErr(String(e.message || e));
      }
    }
    load();
    const id = setInterval(load, 20000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  const days = data ? data[tab] || [] : [];
  const day = days[dayIdx] || days[0] || null;

  useEffect(() => {
    setDayIdx(0);
  }, [tab]);

  useEffect(() => {
    if (!day) return;
    setActiveTradeIds(new Set((day.trades || []).map((t) => t.id)));
  }, [day]);

  if (err && !data) {
    return (
      <div className="page">
        <p className="eyebrow">Research · localhost</p>
        <h1>MNQ trade days</h1>
        <p className="loading">{err}. This page auto-retries.</p>
      </div>
    );
  }
  if (!data) {
    return (
      <div className="page">
        <p className="loading">Loading extreme-trade-days.json…</p>
      </div>
    );
  }

  const sweep = data.sweep || {};

  return (
    <div className="page">
      <header>
        <p className="eyebrow">Research · localhost</p>
        <h1>Best / worst days — TradingView-style trades</h1>
        <p className="lede">
          {data.variant}. Red box = initial stop risk, green box = TP1 reward over the
          trade window. Dots mark entry and each leg exit (tp1 / stop / opp). VA lines
          are developing RTH profile.
        </p>
        <div className="summary">
          <div className="pill">
            Net <strong>{money(sweep.net || 0)}</strong>
          </div>
          <div className="pill">
            Trades <strong>{sweep.trades ?? "—"}</strong>
          </div>
          <div className="pill">
            Max DD <strong>{sweep.max_dd != null ? money(-Math.abs(sweep.max_dd)) : "—"}</strong>
          </div>
          <div className="pill">
            Days <strong>{sweep.days ?? "—"}</strong>
          </div>
        </div>
      </header>

      <div className="tabs">
        <button className={tab === "best" ? "active" : ""} onClick={() => setTab("best")}>
          Best 3
        </button>
        <button className={tab === "worst" ? "active" : ""} onClick={() => setTab("worst")}>
          Worst 3
        </button>
      </div>

      <div className="day-row">
        {days.map((d, i) => (
          <button
            key={d.date}
            className={i === dayIdx ? "active" : ""}
            onClick={() => setDayIdx(i)}
          >
            #{d.rank} {d.date}
            <span className={`net ${d.net >= 0 ? "good" : "bad"}`}>{money(d.net)}</span>
          </button>
        ))}
      </div>

      {day && (
        <>
          <section className="panel">
            <h2>
              {day.date} · {day.trades.length} trade{day.trades.length === 1 ? "" : "s"} ·{" "}
              TP1={day.tp1_ticks != null ? `${(day.tp1_ticks / 4).toFixed(1)}pt` : "—"} ATR
            </h2>
            <div className="legend">
              <span className="risk">Stop risk</span>
              <span className="reward">TP1 target</span>
              <span className="vah">VAH</span>
              <span className="val">VAL</span>
            </div>
            <div className="trade-toggles">
              {(day.trades || []).map((tr) => (
                <label key={tr.id}>
                  <input
                    type="checkbox"
                    checked={activeTradeIds.has(tr.id)}
                    onChange={() => {
                      setActiveTradeIds((prev) => {
                        const next = new Set(prev);
                        if (next.has(tr.id)) next.delete(tr.id);
                        else next.add(tr.id);
                        return next;
                      });
                    }}
                  />
                  {tr.dir} {tr.entry_et} {money(tr.net)}
                </label>
              ))}
            </div>
            <DayChart day={day} activeTradeIds={activeTradeIds} />
            <p className="caption">
              Green/red entry marker = side. Exit dots labeled by fill reason. Opp-VA
              runner target shown as dashed green line at entry-time level.
            </p>
          </section>

          <section className="panel">
            <h2>Legs</h2>
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Side</th>
                  <th>Entry</th>
                  <th>Entry px</th>
                  <th>Stop</th>
                  <th>TP1</th>
                  <th>Opp</th>
                  <th>Exits</th>
                  <th>Net</th>
                </tr>
              </thead>
              <tbody>
                {day.trades.map((tr) => (
                  <tr key={tr.id}>
                    <td>{tr.id + 1}</td>
                    <td className={tr.dir === "long" ? "good" : "bad"}>{tr.dir}</td>
                    <td>{tr.entry_et}</td>
                    <td className="num">{tr.entry.toFixed(2)}</td>
                    <td className="num">
                      {tr.stop0.toFixed(2)}
                      {tr.tp1_hit ? ` → BE ${tr.stop_final.toFixed(2)}` : ""}
                    </td>
                    <td className="num">{tr.tp1.toFixed(2)}</td>
                    <td className="num">{tr.opp.toFixed(2)}</td>
                    <td>
                      {tr.legs
                        .map((l) => `${l.reason}@${l.exit_et}(${l.exit_px.toFixed(2)})`)
                        .join(" · ")}
                    </td>
                    <td className={`num ${tr.net >= 0 ? "good" : "bad"}`}>{money(tr.net)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
