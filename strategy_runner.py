import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from allocation_engine import compute_regime_allocation
from fetch_upstox_history import DATA_START_DATE, build_universe_dataset

SIM_START_DATE = "2026-09-01"
INITIAL_CAPITAL = 10_000_000.0  # ₹1,00,00,000 (₹1 Cr) — adjust to your target capital
STOP_LOSS_PCT = 0.08
TRAIL_STOP_PCT = 0.12
COST_RATE = 0.0015  # ~0.15% round-trip slippage + brokerage + STT allowance


def run_simulation(
    initial_capital: float = INITIAL_CAPITAL,
    sim_start: str = SIM_START_DATE,
) -> dict:
    histories = build_universe_dataset(start_date=DATA_START_DATE)

    all_dates = sorted(
        {
            d
            for df in histories.values()
            for d in df.loc[df["date"] >= pd.Timestamp(sim_start), "date"].unique()
        }
    )
    if not all_dates:
        raise RuntimeError(f"No trading dates found on or after {sim_start}.")

    cash = float(initial_capital)
    # positions[sym] = {"shares": int, "entry_price": float, "high_since_entry": float, "entry_date": str}
    positions: dict[str, dict] = {}
    closed_trades: list[dict] = []
    nav_rows: list[dict] = []

    for dt in all_dates:
        day_rows = []
        price_lookup: dict[str, float] = {}

        for sym, df in histories.items():
            sub = df[df["date"] <= dt]
            if sub.empty or sub.iloc[-1]["date"] != dt:
                continue
            row = sub.iloc[-1]
            price_lookup[sym] = float(row["close"])
            day_rows.append(
                {
                    "symbol": sym,
                    "close": float(row["close"]),
                    "ema_20": float(row["ema_20"]) if pd.notna(row["ema_20"]) else np.nan,
                    "sma_50": float(row["sma_50"]) if pd.notna(row["sma_50"]) else np.nan,
                    "high_20d_prev": float(row["high_20d_prev"]) if pd.notna(row["high_20d_prev"]) else np.nan,
                    "roc_20": float(row["roc_20"]) if pd.notna(row["roc_20"]) else np.nan,
                    "turnover_20d_cr": float(row["turnover_20d_cr"]) if pd.notna(row["turnover_20d_cr"]) else 0.0,
                    "locked_circuit": bool(row["locked_circuit"]),
                }
            )

        day_df = pd.DataFrame(day_rows)
        mkt_val_before = sum(
            pos["shares"] * price_lookup.get(sym, pos["entry_price"])
            for sym, pos in positions.items()
        )
        total_equity_before = cash + mkt_val_before

        regime_info = compute_regime_allocation(day_df, total_equity_before)

        # 1. Exit checks on open positions
        for sym in list(positions.keys()):
            if sym not in price_lookup:
                continue
            px = price_lookup[sym]
            pos = positions[sym]
            pos["high_since_entry"] = max(pos["high_since_entry"], px)

            hit_hard_stop = px <= pos["entry_price"] * (1.0 - STOP_LOSS_PCT)
            hit_trail_stop = px <= pos["high_since_entry"] * (1.0 - TRAIL_STOP_PCT)
            regime_exit = regime_info["regime"] == "RISK_OFF"

            if hit_hard_stop or hit_trail_stop or regime_exit:
                proceeds = pos["shares"] * px * (1.0 - COST_RATE)
                pnl = proceeds - (pos["shares"] * pos["entry_price"])
                cash += proceeds
                reason = (
                    "RISK_OFF"
                    if regime_exit
                    else ("TRAIL_STOP" if hit_trail_stop else "HARD_STOP")
                )
                closed_trades.append(
                    {
                        "symbol": sym,
                        "entry_date": pos["entry_date"],
                        "exit_date": dt.strftime("%Y-%m-%d"),
                        "entry_price": round(pos["entry_price"], 2),
                        "exit_price": round(px, 2),
                        "shares": pos["shares"],
                        "pnl": round(pnl, 2),
                        "reason": reason,
                    }
                )
                del positions[sym]

        # 2. Recompute equity & scale deployment up to regime target (up to 100% net buffer)
        mkt_val = sum(
            pos["shares"] * price_lookup.get(sym, pos["entry_price"])
            for sym, pos in positions.items()
        )
        total_equity = cash + mkt_val
        regime_info = compute_regime_allocation(day_df, total_equity)

        target_invested = total_equity * regime_info["exposure"]
        room_to_deploy = max(0.0, target_invested - mkt_val)
        open_slots_remaining = max(0, regime_info["max_positions"] - len(positions))

        if room_to_deploy > 0 and open_slots_remaining > 0 and not day_df.empty:
            candidates = day_df[
                (~day_df["symbol"].isin(positions.keys()))
                & (~day_df["locked_circuit"])
                & (day_df["close"] >= 20.0)
                & (day_df["turnover_20d_cr"] >= 5.0)
                & (day_df["close"] > day_df["ema_20"])
                & (day_df["close"] > day_df["sma_50"])
                & (day_df["close"] > day_df["high_20d_prev"])
            ].sort_values("roc_20", ascending=False)

            per_slot_cap = min(
                regime_info["slot_capital"],
                total_equity * 0.08,  # Max 8% per single small-cap stock
            )

            for _, cand in candidates.iterrows():
                if open_slots_remaining <= 0 or room_to_deploy <= 0 or cash <= 0:
                    break
                px = float(cand["close"])
                alloc = min(per_slot_cap, room_to_deploy, cash * 0.998)
                shares = int(alloc // px)
                if shares <= 0:
                    continue
                cost = shares * px * (1.0 + COST_RATE)
                if cost > cash:
                    continue

                cash -= cost
                room_to_deploy -= shares * px
                open_slots_remaining -= 1
                positions[cand["symbol"]] = {
                    "shares": shares,
                    "entry_price": round(px, 2),
                    "high_since_entry": px,
                    "entry_date": dt.strftime("%Y-%m-%d"),
                }

        mkt_val_end = sum(
            pos["shares"] * price_lookup.get(sym, pos["entry_price"])
            for sym, pos in positions.items()
        )
        nav_end = cash + mkt_val_end
        deployment_pct = round((mkt_val_end / nav_end) * 100.0, 2) if nav_end > 0 else 0.0

        nav_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "nav": round(nav_end, 2),
                "cash": round(cash, 2),
                "invested": round(mkt_val_end, 2),
                "deployment_pct": deployment_pct,
                "regime": regime_info["regime"],
                "breadth_50sma": regime_info["breadth_above_50sma"],
                "open_positions": len(positions),
            }
        )

    nav_df = pd.DataFrame(nav_rows)
    Path("data").mkdir(parents=True, exist_ok=True)
    nav_df.to_csv("data/smallcap500_nav.csv", index=False)

    latest_nav = nav_rows[-1]
    total_return_pct = round(((latest_nav["nav"] - initial_capital) / initial_capital) * 100.0, 2)

    holdings_snapshot = [
        {
            "symbol": sym,
            "shares": pos["shares"],
            "entry_price": pos["entry_price"],
            "entry_date": pos["entry_date"],
        }
        for sym, pos in sorted(positions.items())
    ]

    payload = {
        "updated_at_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe": "NIFTY SMALLCAP 500",
        "sim_start_date": sim_start,
        "initial_capital": initial_capital,
        "latest_nav": latest_nav["nav"],
        "total_return_pct": total_return_pct,
        "deployment_pct": latest_nav["deployment_pct"],
        "regime": latest_nav["regime"],
        "breadth_50sma": latest_nav["breadth_50sma"],
        "open_positions_count": len(holdings_snapshot),
        "open_positions": holdings_snapshot,
        "closed_trades_count": len(closed_trades),
        "recent_trades": closed_trades[-25:],
        "nav_series": nav_rows,
    }

    with open("data/smallcap500_ledger.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    render_dashboard(payload)
    return payload


def render_dashboard(payload: dict) -> None:
    Path("docs").mkdir(parents=True, exist_ok=True)
    pos_rows_html = "".join(
        f"<tr><td>{p['symbol']}</td><td>{p['shares']}</td><td>₹{p['entry_price']:,.2f}</td><td>{p['entry_date']}</td></tr>"
        for p in payload["open_positions"]
    ) or "<tr><td colspan='4'>No open positions</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nifty Smallcap 500 Tracker (From 01 Sep 2026)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #1e293b; padding: 14px; border-radius: 10px; }}
    .label {{ font-size: 12px; color: #94a3b8; }}
    .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; font-size: 14px; }}
    th {{ background: #0f172a; color: #94a3b8; }}
  </style>
</head>
<body>
  <h2>Nifty Smallcap 500 — Simulation from {payload['sim_start_date']}</h2>
  <p style="color:#94a3b8;">Last updated: {payload['updated_at_ist']} | Regime: <strong>{payload['regime']}</strong></p>
  <div class="cards">
    <div class="card"><div class="label">Latest NAV</div><div class="val">₹{payload['latest_nav']:,.2f}</div></div>
    <div class="card"><div class="label">Total Return</div><div class="val">{payload['total_return_pct']}%</div></div>
    <div class="card"><div class="label">Capital Deployed</div><div class="val">{payload['deployment_pct']}%</div></div>
    <div class="card"><div class="label">Breadth (&gt;50-SMA)</div><div class="val">{payload['breadth_50sma']}%</div></div>
    <div class="card"><div class="label">Open Positions</div><div class="val">{payload['open_positions_count']}</div></div>
  </div>
  <h3>Active Holdings</h3>
  <table>
    <thead><tr><th>Symbol</th><th>Shares</th><th>Entry Price</th><th>Entry Date</th></tr></thead>
    <tbody>{pos_rows_html}</tbody>
  </table>
</body>
</html>
"""
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    run_simulation()
