"""Convert Databento MNQ OHLCV-1s DBN into per-session .npz for sweep.py.

Uses bar close as last and bar volume as size. Front month = instrument_id
with the most volume that Eastern calendar day.

Note: this is coarser than tick sessions — fill/VA paths approximate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc
PRICE_SCALE = 1_000_000_000  # Databento fixed price → dollars


def to_ticks(fixed_px: int) -> int | None:
    """Map Databento fixed price → quarter-point ticks. None = skip."""
    dollars = fixed_px / PRICE_SCALE
    # MNQ sanity: reject bad prints / other instruments that sneak in.
    if dollars < 5_000.0 or dollars > 100_000.0:
        return None
    return int(round(dollars * 4.0))


def eastern_day(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC).astimezone(EASTERN).date().isoformat()


def flush_day(day: str, by_inst: dict, out_dir: Path, manifest: list) -> None:
    if not by_inst:
        return
    # Front month = highest total volume that day.
    best_id, best = max(
        by_inst.items(),
        key=lambda kv: (sum(v for _, _, v in kv[1]), len(kv[1])),
    )
    if not best:
        return
    best.sort(key=lambda r: r[0])
    ts = np.asarray([r[0] for r in best], dtype=np.int64)
    last = np.asarray([r[1] for r in best], dtype=np.int32)
    vol = np.asarray([r[2] for r in best], dtype=np.int64)
    path = out_dir / f"{day}.npz"
    np.savez_compressed(path, ts_100ns=ts, last=last, volume=vol)
    manifest.append({
        "date_eastern": day,
        "file": path.name,
        "include_in_primary": True,
        "instrument_id": int(best_id),
        "records": int(len(best)),
        "volume": int(vol.sum()),
        "low": int(last.min()),
        "high": int(last.max()),
        "note": "ohlcv-1s close-as-last; front month by daily volume",
    })
    print(
        f"  {day}  bars={len(best):,}  inst={best_id}  "
        f"px={last.min()/4:.2f}-{last.max()/4:.2f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "src",
        type=Path,
        help="path to .ohlcv-1s.dbn.zst",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("output/datasets/ohlcv1s_databento"),
    )
    args = ap.parse_args()
    try:
        import databento as db
    except ImportError:
        ap.error("convert_databento_ohlcv.py requires the databento package: pip install databento")
    args.out.mkdir(parents=True, exist_ok=True)

    store = db.DBNStore.from_file(args.src)
    manifest: list[dict] = []
    cur_day: str | None = None
    by_inst: dict[int, list] = defaultdict(list)
    n_in = 0

    print(f"reading {args.src} → {args.out}", flush=True)
    for rec in store:
        n_in += 1
        if rec.volume <= 0:
            continue
        day = eastern_day(int(rec.ts_event))
        if cur_day is None:
            cur_day = day
        if day != cur_day:
            flush_day(cur_day, by_inst, args.out, manifest)
            by_inst = defaultdict(list)
            cur_day = day
        px = to_ticks(int(rec.close))
        if px is None:
            continue
        by_inst[int(rec.instrument_id)].append((
            int(rec.ts_event) // 100,  # ns → 100ns
            px,
            int(rec.volume),
        ))
        if n_in % 5_000_000 == 0:
            print(f"  … scanned {n_in:,} records", flush=True)

    if cur_day is not None:
        flush_day(cur_day, by_inst, args.out, manifest)

    man_path = args.out / "manifest.json"
    man_path.write_text(
        json.dumps({"summary": {"sessions": len(manifest), "records_scanned": n_in},
                    "sessions": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"done: {len(manifest)} sessions, scanned {n_in:,}", flush=True)
    print(f"written: {man_path}", flush=True)


if __name__ == "__main__":
    main()
