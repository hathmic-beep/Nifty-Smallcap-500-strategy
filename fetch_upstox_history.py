import gzip
import io
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_START_DATE = "2026-04-01"
NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
NSE_SMALLCAP500_CSV_URL = "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap500list.csv"


def get_headers() -> dict:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN environment variable.")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def load_smallcap500_constituents(csv_path: str = "ind_niftysmallcap500list.csv") -> pd.DataFrame:
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        resp = requests.get(
            NSE_SMALLCAP500_CSV_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), encoding="utf-8-sig")

    df.columns = [str(c).strip() for c in df.columns]
    sym_col = next((c for c in df.columns if c.lower() in {"symbol", "ticker"}), None)
    if not sym_col:
        raise RuntimeError(f"Could not find Symbol column in {csv_path}. Columns: {list(df.columns)}")

    isin_col = next((c for c in df.columns if "isin" in c.lower()), None)
    out = pd.DataFrame()
    out["symbol"] = df[sym_col].astype(str).str.strip().str.upper()
    out["isin"] = df[isin_col].astype(str).str.strip() if isin_col else ""
    out = out[out["symbol"] != ""].drop_duplicates(subset=["symbol"]).reset_index(drop=True)
    return out


def fetch_upstox_nse_master() -> pd.DataFrame:
    resp = requests.get(NSE_MASTER_URL, timeout=60)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
        master = pd.read_csv(gz, low_memory=False)

    master.columns = [str(c).strip() for c in master.columns]
    if "exchange" in master.columns and "segment" in master.columns:
        eq = master[(master["exchange"] == "NSE") & (master["segment"] == "NSE_EQ")].copy()
    else:
        eq = master.copy()

    eq["tradingsymbol"] = eq["tradingsymbol"].astype(str).str.strip().str.upper()
    return eq


def resolve_instrument_keys(constituents: pd.DataFrame, master: pd.DataFrame) -> dict[str, str]:
    by_symbol = {}
    for _, row in master.iterrows():
        sym = str(row.get("tradingsymbol", "")).strip().upper()
        key = str(row.get("instrument_key", "")).strip()
        if sym and key and sym not in by_symbol:
            by_symbol[sym] = key

    by_isin = {}
    if "isin" in master.columns:
        for _, row in master.iterrows():
            isin = str(row.get("isin", "")).strip()
            key = str(row.get("instrument_key", "")).strip()
            if isin and isin != "nan" and key and isin not in by_isin:
                by_isin[isin] = key

    mapping = {}
    for _, row in constituents.iterrows():
        sym = row["symbol"]
        isin = row.get("isin", "")
        if sym in by_symbol:
            mapping[sym] = by_symbol[sym]
        elif isin and isin in by_isin:
            mapping[sym] = by_isin[isin]
    return mapping


def fetch_daily_candles(instrument_key: str, from_date: str, to_date: str, headers: dict) -> pd.DataFrame:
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
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).dt.normalize()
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
    constituents = load_smallcap500_constituents()
    master = fetch_upstox_nse_master()
    key_map = resolve_instrument_keys(constituents, master)

    print(f"Loaded {len(constituents)} Nifty Smallcap 500 symbols; mapped {len(key_map)} Upstox keys.")

    histories: dict[str, pd.DataFrame] = {}
    for idx, (sym, inst_key) in enumerate(key_map.items(), start=1):
        raw = fetch_daily_candles(inst_key, start_date, end_date, headers)
        if len(raw) >= 55:
            histories[sym] = enrich_indicators(raw)
        if idx % 50 == 0:
            print(f"Fetched {idx}/{len(key_map)} symbols ({len(histories)} valid)...")
        time.sleep(0.08)

    if not histories:
        raise RuntimeError("No historical candle DataFrames returned from Upstox.")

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
