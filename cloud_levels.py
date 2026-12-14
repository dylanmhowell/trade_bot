"""Fetch and parse DroidSpy Cloud Levels (visual overlay only).

Source: https://droidspydata.com/data/cloud_levels.html
Payload format matches their TradingView indicator string — not used for entries.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

CLOUD_LEVELS_URL = "https://droidspydata.com/data/cloud_levels.html"
CACHE_TTL_SECS = 300.0

# label, tone (call | put | neutral | amber | flip)
LEVEL_META: dict[str, tuple[str, str]] = {
    "CW1": ("Call wall 1", "call"),
    "CW2": ("Call wall 2", "call"),
    "PW1": ("Put wall 1", "put"),
    "PW2": ("Put wall 2", "put"),
    "COI1": ("Call OI 1", "call"),
    "COI2": ("Call OI 2", "call"),
    "POI1": ("Put OI 1", "put"),
    "POI2": ("Put OI 2", "put"),
    "HVN": ("HVN", "neutral"),
    "HVN+": ("HVN+", "amber"),
    "HVN-": ("HVN-", "amber"),
    "C1": ("Call 1", "call"),
    "C2": ("Call 2", "call"),
    "P1": ("Put 1", "put"),
    "P2": ("Put 2", "put"),
    "ESCW": ("ES call wall", "call"),
    "ESPW": ("ES put wall", "put"),
    "NQCW": ("NQ call wall", "call"),
    "NQPW": ("NQ put wall", "put"),
    "FLIP": ("Flip", "flip"),
}

# Prefer drawing order: walls / flip / HVN before secondary strikes / far OI.
PRIMARY_KEYS = (
    "CW1",
    "PW1",
    "CW2",
    "PW2",
    "NQCW",
    "NQPW",
    "ESCW",
    "ESPW",
    "FLIP",
    "HVN",
    "HVN+",
    "HVN-",
)

_INSTRUMENT_FAMILY = {
    "mnq": "nq",
    "nq": "nq",
    "mes": "es",
    "es": "es",
}

_cache: dict[str, Any] = {
    "fetched_at": 0.0,
    "raw_html": "",
    "payload": "",
    "parsed": None,
    "error": None,
}


def family_for_instrument(instrument: str) -> str:
    key = (instrument or "mnq").strip().lower()
    return _INSTRUMENT_FAMILY.get(key, "nq")


def extract_payload_from_html(html: str) -> str:
    """Pull the indicator payload from the page textarea (preferred) or body text."""
    m = re.search(
        r'<textarea[^>]*id=["\']textbox["\'][^>]*>(.*?)</textarea>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group(1).strip()
    # Fallback: first ES/NQ block ending at datadate line
    m2 = re.search(
        r"(ES1!,MES1!:.*?(?:datadate:[^\n]+))",
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m2:
        return re.sub(r"<[^>]+>", "", m2.group(1)).strip()
    raise ValueError("cloud levels payload not found in HTML")


def parse_payload(raw: str) -> dict[str, Any]:
    """Parse the TradingView-style multi-line payload into structured levels."""
    lines = [ln.strip() for ln in str(raw or "").splitlines() if ln.strip()]
    instruments: list[dict[str, Any]] = []
    date_line = ""
    data_date: Optional[str] = None
    last_update: Optional[str] = None

    for line in lines:
        if re.match(r"^datadate:", line, flags=re.IGNORECASE):
            date_line = line
            dm = re.search(r"datadate:(\d{1,2}/\d{1,2}/\d{2,4})", line, flags=re.I)
            um = re.search(r"lastupdate-([^)]+)", line, flags=re.I)
            if dm:
                data_date = dm.group(1)
            if um:
                last_update = um.group(1).strip()
            continue

        idx = line.find(":")
        if idx < 0:
            continue
        symbols = line[:idx].strip()
        parts = [p.strip() for p in line[idx + 1 :].split(",") if p.strip()]
        levels: dict[str, float] = {}
        for part in parts:
            m = re.match(r"^(-?\d+(?:\.\d+)?)(.+)$", part)
            if not m:
                continue
            key = m.group(2).strip()
            try:
                levels[key] = float(m.group(1))
            except ValueError:
                continue
        if not levels:
            continue
        family = _guess_family(symbols)
        instruments.append(
            {
                "symbols": symbols,
                "family": family,
                "levels": levels,
            }
        )

    return {
        "instruments": instruments,
        "date_line": date_line,
        "data_date": data_date,
        "last_update": last_update,
        "payload": "\n".join(lines),
    }


def _guess_family(symbols: str) -> str:
    s = symbols.upper()
    if "NQ" in s or "MNQ" in s:
        return "nq"
    if "ES" in s or "MES" in s:
        return "es"
    return "unknown"


def levels_for_family(parsed: dict[str, Any], family: str) -> list[dict[str, Any]]:
    """Flatten one family's price → meta rows for the UI."""
    fam = (family or "nq").lower()
    rows: list[dict[str, Any]] = []
    for inst in parsed.get("instruments") or []:
        if inst.get("family") != fam:
            continue
        for key, price in (inst.get("levels") or {}).items():
            label, tone = LEVEL_META.get(key, (key, "neutral"))
            rows.append(
                {
                    "key": key,
                    "label": label,
                    "tone": tone,
                    "price": float(price),
                    "primary": key in PRIMARY_KEYS,
                }
            )
    # Stable order: primary walls first, then by absolute price
    rows.sort(key=lambda r: (0 if r["primary"] else 1, -r["price"], r["key"]))
    return rows


def select_for_instrument(parsed: dict[str, Any], instrument: str) -> dict[str, Any]:
    family = family_for_instrument(instrument)
    rows = levels_for_family(parsed, family)
    return {
        "success": True,
        "instrument": (instrument or "mnq").strip().lower(),
        "family": family,
        "data_date": parsed.get("data_date"),
        "last_update": parsed.get("last_update"),
        "source": CLOUD_LEVELS_URL,
        "levels": rows,
        "visual_only": True,
    }


async def fetch_cloud_levels(
    instrument: str = "mnq",
    *,
    force: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Fetch (cached) HTML, parse, and return levels for the active instrument."""
    import httpx

    now = time.monotonic()
    stale = (now - float(_cache["fetched_at"])) >= CACHE_TTL_SECS
    if force or stale or _cache["parsed"] is None:
        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
        try:
            resp = await http.get(CLOUD_LEVELS_URL)
            resp.raise_for_status()
            html = resp.text
            payload = extract_payload_from_html(html)
            parsed = parse_payload(payload)
            _cache.update(
                {
                    "fetched_at": now,
                    "raw_html": html,
                    "payload": payload,
                    "parsed": parsed,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001 — surface to API
            _cache["error"] = str(exc)
            if _cache["parsed"] is None:
                return {
                    "success": False,
                    "error": str(exc),
                    "source": CLOUD_LEVELS_URL,
                    "visual_only": True,
                }
        finally:
            if owns_client:
                await http.aclose()

    parsed = _cache["parsed"]
    assert parsed is not None
    out = select_for_instrument(parsed, instrument)
    if _cache.get("error"):
        out["warning"] = _cache["error"]
    out["cached"] = not force and not stale
    return out


def clear_cache() -> None:
    _cache.update(
        {
            "fetched_at": 0.0,
            "raw_html": "",
            "payload": "",
            "parsed": None,
            "error": None,
        }
    )
