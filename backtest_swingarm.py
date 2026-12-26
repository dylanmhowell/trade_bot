"""Run SwingArm Grid offline on MNQ 1s/tick session datasets.

Examples:
  python backtest_swingarm.py --sessions output/datasets/ohlcv1s_fromticks_2026-10-26_to_2026-11-13
  python backtest_swingarm.py --sessions output/datasets/tick_2026-06-15_to_2026-09-10 --profile live_dash
  python backtest_swingarm.py --all-default --out output/swingarm_bt
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from typing import Iterable, List, Optional

from day_features import iter_manifest_sessions, load_session_npz
from swingarm_sim import PROFILES, SwingArmEngine, SwingArmParams, summarize_run


DEFAULT_DATASETS = [
    Path("output/datasets/ohlcv1s_2025-01-01_to_2025-12-31"),
    Path("output/datasets/ohlcv1s_fromticks_2026-06-15_to_2026-09-10"),
    Path("output/datasets/ohlcv1s_fromticks_2026-10-26_to_2026-11-13"),
    Path("output/datasets/tick_2026-06-15_to_2026-09-10"),
    Path("output/datasets/tick_2026-10-26_to_2026-11-13"),
]


def run_dataset(
    sessions_dir: Path,
    params: SwingArmParams,
    *,
    profile: str,
    limit: Optional[int] = None,
    use_numba: bool = True,
) -> tuple[SwingArmEngine, dict]:
    engine = SwingArmEngine(params, use_numba=use_numba)
    n = 0
    last_price = None
    last_ts = 0
    for day, path, _src in iter_manifest_sessions(sessions_dir):
        if limit is not None and n >= limit:
            break
        stamps, last, _vol = load_session_npz(path)
        if last.size == 0:
            continue
        engine.feed_session(day, stamps, last)
        last_price = float(last[-1]) * 0.25
        last_ts = int(stamps[-1])
        n += 1
        if n % 20 == 0:
            print(f"  … {n} sessions ({day})", flush=True)
    engine.finalize(last_price, last_ts)
    summary = summarize_run(engine, profile=profile, dataset=sessions_dir.name)
    summary["sessions_run"] = n
    return engine, summary


def _run_job_worker(job: tuple[Path, str, Path, Optional[int], bool]) -> dict:
    sessions_dir, profile, out_root, limit, use_numba = job
    params = PROFILES[profile]
    engine, summary = run_dataset(
        sessions_dir, params, profile=profile, limit=limit, use_numba=use_numba
    )
    out_dir = out_root / profile / sessions_dir.name
    write_outputs(out_dir, engine, summary)
    return summary


def write_outputs(out_dir: Path, engine: SwingArmEngine, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "params.json").write_text(
        json.dumps(summary.get("params", {}), indent=2), encoding="utf-8"
    )

    with (out_dir / "daily_equity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "day",
                "net_dollars",
                "commission",
                "campaigns",
                "lots_traded",
                "wins",
                "losses",
                "max_intraday_dd",
                "max_day_start_dd",
                "min_equity",
            ],
        )
        w.writeheader()
        cum = 0.0
        for day in sorted(engine.day_stats):
            d = engine.day_stats[day]
            cum += d.net_dollars
            row = {
                "day": d.day,
                "net_dollars": round(d.net_dollars, 2),
                "commission": round(d.commission, 2),
                "campaigns": d.campaigns,
                "lots_traded": d.lots_traded,
                "wins": d.wins,
                "losses": d.losses,
                "max_intraday_dd": round(d.max_intraday_dd, 2),
                "max_day_start_dd": round(d.max_day_start_dd, 2),
                "min_equity": round(d.min_equity, 2),
            }
            w.writerow(row)

    with (out_dir / "campaigns.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [
            "day",
            "campaign_id",
            "direction",
            "bias_at_seed",
            "seed_ts",
            "end_ts",
            "end_reason",
            "lots_max",
            "net_dollars",
            "commission",
            "n_tp",
            "n_park",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in engine.campaigns:
            w.writerow({k: getattr(c, k) for k in fields})

    with (out_dir / "fills.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [
            "day",
            "ts_100ns",
            "kind",
            "side",
            "price",
            "lots_after",
            "campaign_id",
            "pnl_dollars",
            "commission",
            "reason",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in engine.fills:
            w.writerow({k: getattr(row, k) for k in fields})


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Backtest SwingArm Grid on MNQ sessions")
    ap.add_argument(
        "--sessions",
        type=Path,
        action="append",
        default=None,
        help="dataset folder (repeatable)",
    )
    ap.add_argument(
        "--profile",
        action="append",
        choices=sorted(PROFILES.keys()),
        default=None,
        help="param profile (repeatable; default: both)",
    )
    ap.add_argument("--all-default", action="store_true", help="run default 1s+tick dataset list")
    ap.add_argument("--limit", type=int, default=None, help="max sessions per dataset")
    parallel = ap.add_mutually_exclusive_group()
    parallel.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=None,
        help="parallel worker processes across dataset/profile runs (0 = auto; default: auto)",
    )
    ap.add_argument("--out", type=Path, default=Path("output/swingarm_bt"))
    parallel.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel worker processes across (dataset, profile) jobs (1 = serial; default: auto)",
    )
    ap.add_argument(
        "--no-numba",
        action="store_true",
        help="disable Numba JIT acceleration and use the pure-Python reference loop",
    )
    args = ap.parse_args(argv)

    datasets: List[Path] = []
    if args.all_default:
        datasets.extend(DEFAULT_DATASETS)
    if args.sessions:
        datasets.extend(args.sessions)
    if not datasets:
        raise SystemExit("pass --sessions DIR and/or --all-default")

    profiles = args.profile or list(PROFILES.keys())
    use_numba = not args.no_numba
    jobs: List[tuple[Path, str, Path, Optional[int], bool]] = []
    for sessions_dir in datasets:
        if not sessions_dir.exists():
            print(f"SKIP missing {sessions_dir}", flush=True)
            continue
        for profile in profiles:
            jobs.append((sessions_dir, profile, args.out, args.limit, use_numba))

    index = []
    if args.workers is not None:
        workers = max(1, min(int(args.workers), len(jobs) or 1))
    elif args.jobs is not None and args.jobs > 0:
        workers = args.jobs
    else:
        workers = min(len(jobs), max(1, (os.cpu_count() or 1) // 2))
    if workers > 1 and len(jobs) > 1:
        print(f"Running {len(jobs)} backtest jobs across {workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for summary in pool.map(_run_job_worker, jobs):
                index.append(summary)
                print(
                    f"=== {summary['profile']} @ {summary['dataset']} === "
                    f"net=${summary['net_dollars']:,.2f}  campaigns={summary['campaigns']}  "
                    f"WR={summary['win_rate']:.1%}  PF={summary['profit_factor']}  "
                    f"dayDD=${summary['max_day_start_dd']}  xfa={summary['xfa_eval_d1']} "
                    f"pass={summary['xfa_pass_rate']}",
                    flush=True,
                )
    else:
        for sessions_dir, profile, out_root, limit, nb in jobs:
            params = PROFILES[profile]
            print(f"\n=== {profile} @ {sessions_dir.name} ===", flush=True)
            engine, summary = run_dataset(
                sessions_dir, params, profile=profile, limit=limit, use_numba=nb
            )
            out_dir = out_root / profile / sessions_dir.name
            write_outputs(out_dir, engine, summary)
            index.append(summary)
            print(
                f"net=${summary['net_dollars']:,.2f}  campaigns={summary['campaigns']}  "
                f"WR={summary['win_rate']:.1%}  PF={summary['profit_factor']}  "
                f"dayDD=${summary['max_day_start_dd']}  xfa={summary['xfa_eval_d1']} "
                f"pass={summary['xfa_pass_rate']}",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    # Merge with any prior index so incremental runs don't wipe history
    prior = []
    prior_path = args.out / "index.json"
    if prior_path.exists():
        try:
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
        except Exception:
            prior = []
    merged = {(r.get("profile"), r.get("dataset")): r for r in prior if isinstance(r, dict)}
    for row in index:
        merged[(row.get("profile"), row.get("dataset"))] = row
    index = sorted(merged.values(), key=lambda r: (str(r.get("profile")), str(r.get("dataset"))))
    prior_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    with (args.out / "index.csv").open("w", newline="", encoding="utf-8") as f:
        if index:
            fields = [
                "profile",
                "dataset",
                "sessions",
                "net_dollars",
                "campaigns",
                "lots_closed",
                "win_rate",
                "profit_factor",
                "avg_campaign",
                "max_close_dd",
                "max_day_start_dd",
                "worst_day",
                "xfa_eval_d1",
                "xfa_pass_rate",
                "combine_eval_d1",
                "combine_pass_rate",
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in index:
                w.writerow(row)
    print(f"\nWrote {args.out / 'index.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
