"""Convert a NinjaTrader tick export to one .npz per session.

Format: yyyyMMdd HHmmss ffffff;bid;last;ask;volume
Timestamps are Chicago time by default. Output is split by Eastern trading date.

Use --instrument mnq|mes so the manifest carries tick value + champion metadata
and the price histogram window is sized automatically (no more BASE/SIZE skips).
"""

from __future__ import annotations

import argparse
from array import array
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from instruments import champion_params, get_instrument, price_window

EASTERN = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
UTC = ZoneInfo("UTC")
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ZONES = {"ct": CT, "et": EASTERN, "utc": UTC}

TICK_SIZE = 0.25


def to_100ns(dt):
    e = dt.astimezone(UTC) - EPOCH
    return (e.days * 86_400 * 10_000_000
            + e.seconds * 10_000_000
            + e.microseconds * 10)


def parse_line(line, tz, last_field, vol_field, keep_bbo: bool = False):
    parts = line.split(";")
    if len(parts) < max(last_field, vol_field):
        return None
    head = parts[0].split()
    if len(head) != 3:
        return None
    try:
        dt = datetime.strptime(head[0] + " " + head[1], "%Y%m%d %H%M%S")
    except ValueError:
        return None
    frac = head[2]
    micro = int(frac) // 10 if len(frac) == 7 else (
        int(frac) if len(frac) == 6 else 0)
    try:
        px = float(parts[last_field - 1])
        sz = int(float(parts[vol_field - 1]))
    except (ValueError, IndexError):
        return None
    if sz <= 0 or px <= 0:
        return None
    dt = dt.replace(microsecond=micro, tzinfo=tz)
    if not keep_bbo:
        return dt, px, sz
    try:
        bid = float(parts[1])
        ask = float(parts[3])
    except (ValueError, IndexError):
        return None
    return dt, px, sz, bid, ask


def default_out_dir(instrument: str, days: list[str]) -> Path:
    start = days[0]
    end = days[-1]
    return Path("output/datasets") / f"tick_{instrument}_{start}_to_{end}"


def main():
    ap = argparse.ArgumentParser(
        description="Convert NT .Last.txt ticks → session .npz dataset",
    )
    ap.add_argument("src", type=Path, nargs="+",
                    help="one or more NinjaTrader Last.txt exports")
    ap.add_argument("--out", type=Path, default=None,
                    help="dataset folder (default: output/datasets/tick_<inst>_<start>_to_<end>)")
    ap.add_argument("--instrument", choices=("mnq", "mes"), default="mnq")
    ap.add_argument("--tz", choices=list(ZONES), default="ct")
    # 1-based index into semicolon fields AFTER the timestamp:
    #   parts[0]=timestamp, [1]=bid, [2]=last, [3]=ask, [4]=volume
    # so last=3, volume=5 (matches check_tz.py). Old defaults 2/4 wrongly
    # stored bid as price and ask as size.
    ap.add_argument("--last-field", type=int, default=3,
                    help="1-based semicolon field for last trade (default 3)")
    ap.add_argument("--vol-field", type=int, default=5,
                    help="1-based semicolon field for trade size (default 5)")
    ap.add_argument("--keep-bbo", action="store_true",
                    help="also store bid/ask arrays for CVD / Lee-Ready")
    ap.add_argument("--pad-ticks", type=int, default=2000,
                    help="histogram pad beyond observed min/max (quarter-ticks)")
    args = ap.parse_args()

    inst = get_instrument(args.instrument)
    champ = champion_params(args.instrument)
    tz = ZONES[args.tz]

    # day -> compact C-typed arrays (stamps int64, last int32, volume int64[, bid int32, ask int32])
    # Using array.array cuts RAM by ~4-7x compared to boxed Python lists on multi-million tick exports.
    def _new_bucket():
        if args.keep_bbo:
            return (array("q"), array("i"), array("q"), array("i"), array("i"))
        return (array("q"), array("i"), array("q"))

    by_day = defaultdict(_new_bucket)
    # Cache (yyyymmdd, hhmmss) -> (base_100ns, eastern_day_iso) so strptime/ZoneInfo run once per second.
    sec_cache: dict[tuple[str, str], tuple[int, str]] = {}
    skipped = 0
    sources = []

    last_idx = args.last_field - 1
    vol_idx = args.vol_field - 1
    min_parts = max(args.last_field, args.vol_field)
    keep_bbo = args.keep_bbo

    for src in args.src:
        if not src.exists():
            raise SystemExit(f"missing source: {src}")
        sources.append(str(src))
        print(f"reading {src} ...", flush=True)
        with src.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line[0].isalpha():
                    continue
                parts = line.split(";")
                if len(parts) < min_parts:
                    skipped += 1
                    continue
                head = parts[0].split()
                if len(head) != 3:
                    skipped += 1
                    continue
                d_str, t_str, frac = head
                sec_key = (d_str, t_str)
                cached = sec_cache.get(sec_key)
                if cached is None:
                    try:
                        dt = datetime(
                            int(d_str[0:4]),
                            int(d_str[4:6]),
                            int(d_str[6:8]),
                            int(t_str[0:2]),
                            int(t_str[2:4]),
                            int(t_str[4:6]),
                            tzinfo=tz,
                        )
                    except (ValueError, IndexError):
                        skipped += 1
                        continue
                    base_100ns = to_100ns(dt)
                    et_day = dt.astimezone(EASTERN).date().isoformat()
                    cached = (base_100ns, et_day)
                    sec_cache[sec_key] = cached
                else:
                    base_100ns, et_day = cached

                flen = len(frac)
                micro = int(frac) // 10 if flen == 7 else (int(frac) if flen == 6 else 0)
                try:
                    px = float(parts[last_idx])
                    sz = int(float(parts[vol_idx]))
                except (ValueError, IndexError):
                    skipped += 1
                    continue
                if sz <= 0 or px <= 0:
                    skipped += 1
                    continue
                if keep_bbo:
                    try:
                        bid = float(parts[1])
                        ask = float(parts[3])
                    except (ValueError, IndexError):
                        skipped += 1
                        continue
                bucket = by_day[et_day]
                bucket[0].append(base_100ns + micro * 10)
                bucket[1].append(int(round(px / TICK_SIZE)))
                bucket[2].append(sz)
                if keep_bbo:
                    bucket[3].append(int(round(bid / TICK_SIZE)))
                    bucket[4].append(int(round(ask / TICK_SIZE)))

    if not by_day:
        raise SystemExit(f"no usable rows (skipped {skipped})")

    days = sorted(by_day)
    out = args.out or default_out_dir(args.instrument, days)
    out.mkdir(parents=True, exist_ok=True)

    global_lo = min(int(np.frombuffer(by_day[d][1], dtype=np.int32).min()) for d in days)
    global_hi = max(int(np.frombuffer(by_day[d][1], dtype=np.int32).max()) for d in days)
    base, size = price_window(global_lo, global_hi, pad_ticks=args.pad_ticks)

    manifest = {
        "instrument": args.instrument,
        "tick_cents": champ["tick_cents"],
        "point_value_cents": champ["point_value_cents"],
        "tick_size": inst["tick_size"],
        "base": base,
        "size": size,
        "champion": {
            "stop_ticks": champ["stop_ticks"],
            "opp_pull_ticks": champ["opp_pull_ticks"],
            "min_poc_dist": champ["min_poc_dist"],
            "atr_mult": champ["atr_mult"],
            "atr_lookback_days": champ["atr_lookback_days"],
            "tp1_min_ticks": champ["tp1_min_ticks"],
            "tp1_max_ticks": champ["tp1_max_ticks"],
            "move_be": champ["move_be"],
            "no_friday": champ["no_friday"],
        },
        "sources": sources,
        "sessions": [],
    }

    for day in days:
        bucket = by_day[day]
        stamps, prices, sizes = bucket[0], bucket[1], bucket[2]
        last = np.asarray(prices, dtype=np.int32)
        lo, hi = int(last.min()), int(last.max())
        if lo < base or hi >= base + size:
            print(f"{day}: SKIP - ticks {lo}..{hi} outside "
                  f"{base}..{base + size}")
            continue
        dst = out / f"{day}.npz"
        arrays = dict(
            last=last,
            volume=np.asarray(sizes, dtype=np.int64),
            ts_100ns=np.asarray(stamps, dtype=np.int64),
        )
        if args.keep_bbo:
            arrays["bid"] = np.asarray(bucket[3], dtype=np.int32)
            arrays["ask"] = np.asarray(bucket[4], dtype=np.int32)
        np.savez_compressed(dst, **arrays)
        manifest["sessions"].append({
            "date_eastern": day,
            "file": dst.name,
            "include_in_primary": True,
            "px_lo": lo / 4.0,
            "px_hi": hi / 4.0,
            "ticks": len(stamps),
        })
        first = datetime.fromtimestamp(
            stamps[0] / 10_000_000, UTC
        ).astimezone(EASTERN)
        end = datetime.fromtimestamp(
            stamps[-1] / 10_000_000, UTC
        ).astimezone(EASTERN)
        print(
            f"{day}.npz  {len(stamps):>9,} ticks  "
            f"{first:%H:%M}..{end:%H:%M} ET  px {lo/4:.2f}..{hi/4:.2f}",
            flush=True,
        )

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"\n{len(manifest['sessions'])} sessions -> {out / 'manifest.json'}"
        f"  instrument={args.instrument} base={base} size={size}"
        f"  (skipped {skipped} rows)",
        flush=True,
    )


if __name__ == "__main__":
    main()
