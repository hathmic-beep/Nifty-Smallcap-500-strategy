import gzip
import io
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_START_DATE = "2026-04-01"

NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"

LOCAL_CONSTITUENT_CANDIDATES = [
    "ind_niftysmallcap500list.csv",
    "data/ind_niftysmallcap500list.csv",
    "ind_nifty500list.csv",
    "data/ind_nifty500list.csv",
    "ind_niftysmallcap250list.csv",
    "data/ind_niftysmallcap250list.csv",
]

NSE_FALLBACK_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
]


def _safe_str(val) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"", "nan", "none", "null"} else s


def get_headers() -> dict:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN environment variable.")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def _parse_symbol_df(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [_safe_str(c) for c in df.columns]
    sym_col = next(
        (
            c
            for c in df.columns
            if c.lower() in {"symbol", "ticker", "tradingsymbol", "trading_symbol"}
        ),
        None,
    )
    if not sym_col:
        raise RuntimeError(f"Could not find Symbol column. Columns: {list(df.columns)}")

    isin_col = next((c for c in df.columns if "isin" in c.lower()), None)

    rows = []
    seen = set()
    for _, r in df.iterrows():
        sym = _safe_str(r.get(sym_col)).upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        isin = _safe_str(r.get(isin_col)).upper() if isin_col else ""
        rows.append({"symbol": sym, "isin": isin})

    if not rows:
        raise RuntimeError("Constituent DataFrame contained zero valid symbols.")
    return pd.DataFrame(rows)


def load_smallcap500_constituents(
    csv_path: str = "ind_niftysmallcap500list.csv",
    master_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    candidates = [csv_path] + [p for p in LOCAL_CONSTITUENT_CANDIDATES if p != csv_path]
    for p in candidates:
        path = Path(p)
        if path.exists() and path.stat().st_size > 0:
            print(f"Loaded constituent list from local file: {p}")
            return _parse_symbol_df(pd.read_csv(path, encoding="utf-8-sig"))

    nse_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.nseindia.com/",
    }
    for url in NSE_FALLBACK_URLS:
        try:
            resp = requests.get(url, headers=nse_headers, timeout=25)
            if resp.status_code == 200 and resp.text.strip():
                parsed = _parse_symbol_df(pd.read_csv(io.StringIO(resp.text), encoding="utf-8-sig"))
                if not parsed.empty:
                    print(f"Loaded constituent list from NSE fallback URL: {url}")
                    return parsed
        except Exception:
            continue

    if master_df is not None and not master_df.empty:
        print("No constituent CSV found; falling back to NSE equity symbols from Upstox master.")
        sym_col = next(
            (c for c in master_df.columns if c.lower() in {"trading_symbol", "tradingsymbol", "symbol"}),
            None,
        )
        rows = []
        seen = set()
        if sym_col:
            for _, r in master_df.iterrows():
                sym = _safe_str(r.get(sym_col)).upper()
                if not sym or sym in seen:
                    continue
                seen.add(sym)
                rows.append({
                    "symbol": sym,
                    "isin": _safe_str(r.get("isin")).upper() if "isin" in master_df.columns else "",
                })
        if rows:
            return pd.DataFrame(rows[:500])

    raise RuntimeError(
        "Unable to load constituent list. Place ind_niftysmallcap500list.csv in the repo root "
        "or ensure Upstox NSE master provides EQ symbols."
    )


def fetch_upstox_nse_master() -> pd.DataFrame:
    resp = requests.get(NSE_MASTER_URL, timeout=60)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
        master = pd.read_csv(gz, low_memory=False)

    master.columns = [_safe_str(c) for c in master.columns]
    eq = master.copy()

    if "segment" in eq.columns:
        seg_eq = eq[eq["segment"].astype(str).str.strip().str.upper().isin({"NSE_EQ", "EQ"})]
        if not seg_eq.empty:
            eq = seg_eq
    elif "exchange" in eq.columns:
        ex_nse = eq[eq["exchange"].astype(str).str.strip().str.upper().isin({"NSE", "NSE_EQ"})]
        if not ex_nse.empty:
            eq = ex_nse

    return eq.reset_index(drop=True)


def resolve_instrument_keys(constituents: pd.DataFrame, master: pd.DataFrame) -> dict[str, str]:
    if master.empty:
        return {}

    sym_cols = [
        c for c in master.columns
        if c.lower() in {"trading_symbol", "tradingsymbol", "symbol", "underlying_symbol"}
    ]
    key_col = next((c for c in master.columns if c.lower() == "instrument_key"), None)
    isin_col = next((c for c in master.columns if c.lower() == "isin"), None)

    by_symbol: dict[str, str] = {}
    by_isin: dict[str, str] = {}

    for _, row in master.iterrows():
        key = _safe_str(row.get(key_col)) if key_col else ""
        isin = _safe_str(row.get(isin_col)).upper() if isin_col else ""

        if not key and isin:
            key = f"NSE_EQ|{isin}"
        if not key:
            continue

        for sc in sym_cols:
            s_val = _safe_str(row.get(sc)).upper()
            if s_val and s_val not in by_symbol:
                by_symbol[s_val] = key

        if isin and isin not in by_isin:
            by_isin[isin] = key

    mapping: dict[str, str] = {}
    for _, row in constituents.iterrows():
        sym = _safe_str(row.get("symbol")).upper()
        isin = _safe_str(row.get("isin")).upper()
        if sym in by_symbol:
            mapping[sym] = by_symbol[sym]
        elif isin and isin in by_isin:
            mapping[sym] = by_isin[isin]
        elif isin:
            mapping[sym] = f"NSE_EQ|{isin}"

    if not mapping:
        print(f"Master columns: {list(master.columns)}")
        print(f"Sample constituent symbols: {constituents['symbol'].head(5).tolist()}")
        print(f"Sample by_symbol keys: {list(by_symbol.items())[:5]}")

    return mapping


def fetch_daily_candles(
    instrument_key: str,
    from_date: str,
    to_date: str,
    headers: dict,
) -> pd.DataFrame:
    encoded_key = requests.utils.quote(instrument_key, safe="")
    url = f"https://api.upstox.com/v3/historical-candle/{encoded_key}/days/1/{to_date}/{from_date}"

    resp = requests.get(url, headers=headers, timeout=25)
    if resp.status_code == 429:
        time.sleep(1.5)
        resp = requests.get(url, headers=headers, timeout=25)
    if resp.status_code != 200:
        return pd.DataFrame()

    candles = resp.json().get("data", {}).get("candles", [])
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
    df["date"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.tz_localize(None).dt.normalize()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df[["date", "open", "high", "low", "close", "volume"]]


def enrich_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema_20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["sma_50"] = out["close"].rolling(50).mean()
    out["high_20d_prev"] = out["high"].rolling(20).max().shift(1)
    out["roc_20"] = out["close"].pct_change(20) * 100.0
    out["traded_val_cr"] = (out["close"] * out["volume"]) / 1e7
    out["turnover_20d_cr"] = out["traded_val_cr"].rolling(20).median()
    out["locked_circuit"] = (out["high"] == out["low"]) & (out["low"] == out["close"])
    return out


def build_universe_dataset(
    start_date: str = DATA_START_DATE,
    end_date: str | None = None,
    cache_file: str = "data/smallcap500_daily.parquet",
) -> dict[str, pd.DataFrame]:
    if end_date is None:
        end_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

    headers = get_headers()
    master = fetch_upstox_nse_master()
    constituents = load_smallcap500_constituents(master_df=master)
    key_map = resolve_instrument_keys(constituents, master)

    print(
        f"Constituents: {len(constituents)} | Mapped Upstox keys: {len(key_map)} | "
        f"Window: {start_date} to {end_date}"
    )

    if not key_map:
        raise RuntimeError("Resolved 0 Upstox instrument keys from constituent list and NSE master.")

    histories: dict[str, pd.DataFrame] = {}
    total = len(key_map)
    for idx, (sym, inst_key) in enumerate(key_map.items(), start=1):
        try:
            raw = fetch_daily_candles(inst_key, start_date, end_date, headers)
            if len(raw) >= 55:
                histories[sym] = enrich_indicators(raw)
        except Exception as exc:
            print(f"Skipping {sym} due to fetch error: {exc}")

        if idx % 50 == 0 or idx == total:
            print(f"Processed {idx}/{total} symbols ({len(histories)} valid histories).")
        time.sleep(0.08)

    if not histories:
        raise RuntimeError("No candle DataFrames returned from Upstox.")

    Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(
        [df.assign(symbol=sym) for sym, df in histories.items()],
        ignore_index=True,
    )
    combined.to_parquet(cache_file, index=False)
    print(f"Saved {len(histories)} symbol histories to {cache_file}.")
    return histories


if __name__ == "__main__":
    build_universe_dataset()
