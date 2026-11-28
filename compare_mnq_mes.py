"""Compare MNQ vs MES live_champion on overlapping tick calendar days."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PY = ROOT / "venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)


def load_days(sessions_dir: Path) -> set[str]:
    man = json.loads((sessions_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        r["date_eastern"]
        for r in man.get("sessions", [])
        if r.get("include_in_primary")
    }


def run_sweep(sessions: Path, out: Path, instrument: str) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY),
        str(ROOT / "sweep.py"),
        "--family", "live_champion",
        "--fill", "touch",
        "--prop", "xfa",
        "--instrument", instrument,
        "--sessions", str(sessions),
        "--out", str(out),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def day_nets_from_equity(sweep_out: Path) -> dict[str, float]:
    path = sweep_out / "daily_equity.csv"
    if not path.exists():
        return {}
    nets: dict[str, float] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = row.get("date") or row.get("day")
            if not day:
                continue
            nets[day] = float(row.get("day_pnl") or 0)
    return nets


def summarize(nets: dict[str, float]) -> dict:
    if not nets:
        return {
            "days": 0, "net": 0.0, "avg_day": 0.0,
            "win_days": 0, "loss_days": 0, "max_dd": 0.0,
        }
    vals = np.array([nets[d] for d in sorted(nets)], dtype=float)
    eq = np.cumsum(vals)
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    return {
        "days": int(len(vals)),
        "net": float(vals.sum()),
        "avg_day": float(vals.mean()),
        "win_days": int((vals > 0).sum()),
        "loss_days": int((vals <= 0).sum()),
        "max_dd": float(dd.max()) if len(dd) else 0.0,
    }


def build_overlap_dataset(
    src_dirs: list[Path],
    dst: Path,
    keep_days: set[str],
) -> int:
    """Merge session files for keep_days; later dirs win on date conflicts."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    by_day: dict[str, tuple[Path, dict, dict]] = {}
    meta: dict = {}
    for src in sorted(src_dirs, key=lambda p: p.name):
        man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        meta = {k: v for k, v in man.items() if k != "sessions"}
        for row in man.get("sessions", []):
            day = row.get("date_eastern")
            if not day or day not in keep_days:
                continue
            if not row.get("include_in_primary", True):
                continue
            by_day[day] = (src, row, man)

    sessions = []
    bases = []
    sizes = []
    for day in sorted(by_day):
        src, row, man = by_day[day]
        src_file = src / row["file"]
        dst_file = dst / row["file"]
        if not dst_file.exists():
            try:
                dst_file.hardlink_to(src_file)
            except OSError:
                shutil.copy2(src_file, dst_file)
        sessions.append({**row, "file": row["file"]})
        if man.get("base") is not None:
            bases.append(int(man["base"]))
            sizes.append(int(man["base"]) + int(man["size"]))

    if bases:
        base = min(bases)
        top = max(sizes)
        meta["base"] = base
        meta["size"] = top - base
    meta["sessions"] = sessions
    (dst / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return len(sessions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mnq",
        nargs="+",
        type=Path,
        default=[
            Path("output/datasets/tick_2026-01-23_to_2026-03-11"),
            Path("output/datasets/tick_2026-06-15_to_2026-09-10"),
            Path("output/datasets/tick_2026-10-01_to_2026-10-26"),
            Path("output/datasets/tick_2026-10-26_to_2026-11-13"),
        ],
    )
    ap.add_argument(
        "--mes",
        nargs="+",
        type=Path,
        default=[
            Path("output/datasets/tick_mes_2025-12-11_to_2026-03-12"),
            Path("output/datasets/tick_mes_2026-03-12_to_2026-06-11"),
            Path("output/datasets/tick_mes_2026-06-11_to_2026-09-10"),
            Path("output/datasets/tick_mes_2026-09-10_to_2026-10-30"),
        ],
    )
    ap.add_argument("--out", type=Path, default=Path("output/compare_mnq_mes"))
    args = ap.parse_args()

    mnq_dirs = [p for p in args.mnq if (p / "manifest.json").exists()]
    mes_dirs = [p for p in args.mes if (p / "manifest.json").exists()]
    if not mnq_dirs or not mes_dirs:
        raise SystemExit(
            f"Need both MNQ and MES datasets. mnq={len(mnq_dirs)} mes={len(mes_dirs)}"
        )

    mnq_days: set[str] = set()
    for d in mnq_dirs:
        mnq_days |= load_days(d)
    mes_days: set[str] = set()
    for d in mes_dirs:
        mes_days |= load_days(d)
    overlap = set(sorted(mnq_days & mes_days))
    print(
        f"MNQ days={len(mnq_days)} MES days={len(mes_days)} "
        f"overlap={len(overlap)}",
        flush=True,
    )
    if not overlap:
        raise SystemExit("No overlapping calendar days")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overlap_days.json").write_text(
        json.dumps(sorted(overlap), indent=2), encoding="utf-8"
    )

    mnq_combo = args.out / "mnq_overlap"
    mes_combo = args.out / "mes_overlap"
    n_mnq = build_overlap_dataset(mnq_dirs, mnq_combo, overlap)
    n_mes = build_overlap_dataset(mes_dirs, mes_combo, overlap)
    print(f"overlap datasets: MNQ={n_mnq} MES={n_mes}", flush=True)

    run_sweep(mnq_combo, args.out / "sweep_mnq", "mnq")
    run_sweep(mes_combo, args.out / "sweep_mes", "mes")

    mnq_nets = day_nets_from_equity(args.out / "sweep_mnq")
    mes_nets = day_nets_from_equity(args.out / "sweep_mes")
    shared = sorted(set(mnq_nets) & set(mes_nets))
    mnq_shared = {d: mnq_nets[d] for d in shared}
    mes_shared = {d: mes_nets[d] for d in shared}
    mnq_s = summarize(mnq_shared)
    mes_s = summarize(mes_shared)

    report = {
        "overlap_days": len(overlap),
        "compared_days": len(shared),
        "mnq": mnq_s,
        "mes": mes_s,
        "delta_mes_minus_mnq_net": mes_s["net"] - mnq_s["net"],
    }
    (args.out / "comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    with (args.out / "day_compare.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["day", "mnq_net", "mes_net", "delta_mes_mnq"])
        for d in shared:
            a = mnq_shared[d]
            b = mes_shared[d]
            w.writerow([d, f"{a:.2f}", f"{b:.2f}", f"{b - a:.2f}"])

    print("\n=== MNQ vs MES live_champion (overlap $) ===")
    print(f"{'':12}{'days':>8}{'net':>12}{'avg/day':>10}{'maxDD':>10}")
    for label, s in (("MNQ", mnq_s), ("MES", mes_s)):
        print(
            f"{label:12}{s['days']:>8}"
            f"{s['net']:>12,.2f}{s['avg_day']:>10,.2f}{s['max_dd']:>10,.2f}"
        )
    print(f"\nMES − MNQ net: ${report['delta_mes_minus_mnq_net']:,.2f}")
    print(f"Wrote {args.out / 'comparison.json'}")
    print(f"Wrote {args.out / 'day_compare.csv'}")


if __name__ == "__main__":
    main()
