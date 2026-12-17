"""Join SwingArm backtest index with existing champion sweep summaries.

Example:
  python compare_swingarm.py --swingarm output/swingarm_bt --out output/swingarm_bt/COMPARE.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional


# Best-effort map: SwingArm dataset name → known champion sweep folders
CHAMPION_HINTS = [
    (
        "tick_2026-06-15_to_2026-09-10",
        [
            "output/sweep_champion_nofri_tick_2026-06-15_to_2026-09-10",
            "output/sweep_atr5_tick_2026-06-15_to_2026-09-10",
        ],
    ),
    (
        "tick_2026-10-26_to_2026-11-13",
        [
            "output/sweep_champion_nofri_tick_2026-10-26_to_2026-11-13",
            "output/sweep_atr5_tick_2026-10-26_to_2026-11-13",
            "output/sweep_champion_oos_oct26",
        ],
    ),
    (
        "ohlcv1s_fromticks_2026-06-15_to_2026-09-10",
        ["output/sweep_champion_2026_1s_downsample"],
    ),
    (
        "ohlcv1s_fromticks_2026-10-26_to_2026-11-13",
        ["output/sweep_champion_2026oct_1s_downsample"],
    ),
    (
        "ohlcv1s_2025-01-01_to_2025-12-31",
        [
            "output/sweep_champion_2025_ohlcv1s",
            "output/sweep_champion_2025_xfa",
        ],
    ),
]


def _load_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_sweep_summary(folder: Path) -> list[dict]:
    """Return rows from sweep_summary.csv if present."""
    csv_path = folder / "sweep_summary.csv"
    if not csv_path.exists():
        # some sweeps nest differently
        matches = list(folder.glob("**/sweep_summary.csv"))
        if not matches:
            return []
        csv_path = matches[0]
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _fmt_money(v: Any) -> str:
    try:
        return f"${float(v):,.2f}"
    except Exception:
        return str(v)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swingarm", type=Path, default=Path("output/swingarm_bt"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out = args.out or (args.swingarm / "COMPARE.md")

    index_path = args.swingarm / "index.json"
    index = _load_json(index_path) or []
    if not index:
        print(f"No index at {index_path}; run backtest_swingarm.py first")
        return 1

    lines = [
        "# SwingArm vs our champions",
        "",
        "SwingArm is a multi-lot averaging grid on a 15s bias/arm clock. "
        "1s paths are screens only; tick paths are claim-grade (Decision #2).",
        "",
        "## SwingArm results",
        "",
        "| profile | dataset | net | campaigns | WR | PF | dayDD | closeDD | XFA |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in index:
        lines.append(
            "| {profile} | `{dataset}` | {net} | {camp} | {wr:.1%} | {pf} | {dd} | {cdd} | {xfa} pass={pr} |".format(
                profile=row.get("profile"),
                dataset=row.get("dataset"),
                net=_fmt_money(row.get("net_dollars")),
                camp=row.get("campaigns"),
                wr=float(row.get("win_rate") or 0),
                pf=row.get("profit_factor"),
                dd=_fmt_money(row.get("max_day_start_dd")),
                cdd=_fmt_money(row.get("max_close_dd")),
                xfa=row.get("xfa_eval_d1"),
                pr=row.get("xfa_pass_rate"),
            )
        )

    lines += ["", "## Overlapping champion sweeps", ""]

    by_ds = {r["dataset"]: r for r in index}
    for ds_name, hints in CHAMPION_HINTS:
        sa = by_ds.get(ds_name)
        lines.append(f"### `{ds_name}`")
        lines.append("")
        if sa:
            lines.append(
                f"- SwingArm best shown above for this dataset "
                f"(see profile rows)."
            )
        else:
            lines.append("- No SwingArm run for this dataset in index.")
        found = False
        for hint in hints:
            folder = Path(hint)
            rows = _load_sweep_summary(folder)
            if not rows:
                continue
            found = True
            lines.append(f"- Champion sweep `{hint}`:")
            lines.append("")
            lines.append("| variant | fill | net | trades | WR | dayDD | closeDD | pass |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
            for r in rows[:12]:
                lines.append(
                    "| {v} | {f} | {n} | {t} | {w} | {dd} | {cd} | {pr} |".format(
                        v=r.get("variant", ""),
                        f=r.get("fill", ""),
                        n=_fmt_money(r.get("net_dollars")),
                        t=r.get("trades", ""),
                        w=r.get("win_rate", ""),
                        dd=_fmt_money(r.get("max_day_start_dd", r.get("max_daily_dd", ""))),
                        cd=_fmt_money(r.get("max_close_dd", "")),
                        pr=r.get("pass_rate", r.get("eval_d1", "")),
                    )
                )
            lines.append("")
        if not found:
            lines.append("- No matching sweep_summary.csv found on disk.")
            lines.append("")

    lines += [
        "## Verdict notes",
        "",
        "- Compare **tick** SwingArm `live_dash` vs champion nofri/atr5 on the same date span.",
        "- Prefer XFA `pass_rate` / day-start DD over raw net when choosing a Combine/XFA profile.",
        "- Cloud Levels were not part of this backtest (SwingArm does not use them).",
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
