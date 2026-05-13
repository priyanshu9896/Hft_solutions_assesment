"""Additional edge-case tests for optimizer.py.

Run with: pytest test_edge_cases.py -v
These cover cases the public tests don't hit explicitly.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from optimizer import optimize


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_trade(trade_id, pnl, mae, mfe,
               entry="2024-01-01", exit_="2024-01-02"):
    return {
        "trade_id": trade_id,
        "entry_time": entry,
        "exit_time": exit_,
        "pnl": pnl,
        "mae": mae,
        "mfe": mfe,
    }


# ---------------------------------------------------------------------------
# Empty / degenerate inputs
# ---------------------------------------------------------------------------

def test_empty_dataframe_returns_empty():
    df = pd.DataFrame(columns=["trade_id","entry_time","exit_time","pnl","mae","mfe"])
    assert optimize(df, [5.0], [10.0], top_n=5) == []


def test_empty_stop_losses_returns_empty():
    df = pd.DataFrame([make_trade(1, 1.0, 0.5, 1.5)])
    assert optimize(df, [], [10.0]) == []


def test_empty_take_profits_returns_empty():
    df = pd.DataFrame([make_trade(1, 1.0, 0.5, 1.5)])
    assert optimize(df, [5.0], []) == []


def test_all_nan_rows_returns_empty():
    """If all rows have NaN in pnl/mae/mfe the cleaned df is empty → []."""
    df = pd.DataFrame([
        make_trade(1, float("nan"), 1.0, 2.0),
        make_trade(2, 1.0, float("nan"), 2.0),
        make_trade(3, 1.0, 1.0, float("nan")),
    ])
    # After dropping NaN rows there are no clean rows left.
    result = optimize(df, [5.0], [10.0])
    assert result == []


def test_nan_rows_are_dropped_not_all():
    """Rows with NaN are dropped; clean rows still produce a result."""
    df = pd.DataFrame([
        make_trade(1, float("nan"), 1.0, 2.0),  # dropped
        make_trade(2, 10.0, 2.0, 15.0),         # kept
        make_trade(3, -8.0, 10.0, 1.0),          # kept
    ])
    result = optimize(df, [5.0], [12.0], top_n=1)
    assert len(result) == 1
    # Kept trades: trade 2 → TP fires (+12), trade 3 → SL fires (-5) → total=7
    assert math.isclose(result[0]["total_pnl"], 7.0)


# ---------------------------------------------------------------------------
# Single-trade: Sharpe must be 0.0 (std is undefined / zero)
# ---------------------------------------------------------------------------

def test_single_trade_sharpe_is_zero():
    df = pd.DataFrame([make_trade(1, 5.0, 2.0, 8.0)])
    result = optimize(df, [10.0], [20.0], top_n=1)
    assert len(result) == 1
    assert result[0]["sharpe"] == 0.0
    assert not math.isnan(result[0]["sharpe"])
    assert not math.isinf(result[0]["sharpe"])


# ---------------------------------------------------------------------------
# All-identical adjusted PnL → std=0 → Sharpe=0.0 (no div-by-zero crash)
# ---------------------------------------------------------------------------

def test_zero_std_sharpe_is_zero():
    """All trades hit the SL → all adjusted PnL = -SL → std=0 → sharpe=0."""
    df = pd.DataFrame([
        make_trade(i, -100.0, 20.0, 0.0)  # mae=20 always fires SL=5
        for i in range(10)
    ])
    result = optimize(df, [5.0], [100.0], top_n=1)
    assert result[0]["sharpe"] == 0.0
    assert not math.isnan(result[0]["sharpe"])


# ---------------------------------------------------------------------------
# SL priority over TP
# ---------------------------------------------------------------------------

def test_sl_priority_over_tp():
    """When both SL and TP would fire, SL wins — counted as stopped_out, not took_profit."""
    df = pd.DataFrame([
        make_trade(1, 3.0, mae=6.0, mfe=20.0),  # both fire: SL wins
    ])
    result = optimize(df, [5.0], [12.0], top_n=1)
    row = result[0]
    assert row["stopped_out"] == 1
    assert row["took_profit"] == 0
    assert math.isclose(row["total_pnl"], -5.0)


# ---------------------------------------------------------------------------
# Boundary: mae == stop_loss exactly (>= means it fires)
# ---------------------------------------------------------------------------

def test_sl_fires_on_exact_equality():
    df = pd.DataFrame([make_trade(1, -3.0, mae=5.0, mfe=2.0)])
    result = optimize(df, [5.0], [10.0], top_n=1)
    assert result[0]["stopped_out"] == 1
    assert math.isclose(result[0]["total_pnl"], -5.0)


def test_tp_fires_on_exact_equality():
    df = pd.DataFrame([make_trade(1, 8.0, mae=1.0, mfe=10.0)])
    result = optimize(df, [5.0], [10.0], top_n=1)
    assert result[0]["took_profit"] == 1
    assert math.isclose(result[0]["total_pnl"], 10.0)


# ---------------------------------------------------------------------------
# Grid smaller than top_n → return all combos without padding
# ---------------------------------------------------------------------------

def test_grid_smaller_than_top_n():
    df = pd.DataFrame([make_trade(1, 5.0, 2.0, 10.0)])
    # 2 SLs × 1 TP = 2 combos, top_n=5
    result = optimize(df, [5.0, 10.0], [20.0], top_n=5)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# Tie-breaking: same sharpe/total_pnl → ascending (sl, tp)
# ---------------------------------------------------------------------------

def test_tiebreak_by_sl_tp_ascending():
    """Three combos with identical Sharpe and total_pnl should be ordered
    by (stop_loss ASC, take_profit ASC)."""
    # A single trade where no SL or TP fires → adjusted=pnl for all combos
    df = pd.DataFrame([make_trade(1, 3.0, mae=0.5, mfe=0.5)])
    # SL values all >> mae, TP values all >> mfe → nothing fires
    result = optimize(df, [10.0, 20.0, 30.0], [50.0], top_n=5)
    sls = [r["stop_loss"] for r in result]
    assert sls == sorted(sls), f"Expected ascending SL order, got {sls}"


# ---------------------------------------------------------------------------
# All-loss trades: negative Sharpe is returned (no crash)
# ---------------------------------------------------------------------------

def test_all_losses_negative_sharpe():
    df = pd.DataFrame([make_trade(i, -float(i+1), mae=float(i+1)+1, mfe=0.0)
                       for i in range(5)])
    result = optimize(df, [100.0], [100.0], top_n=1)
    # total_pnl is negative; sharpe may be negative — just don't crash
    assert isinstance(result[0]["sharpe"], float)
    assert not math.isnan(result[0]["sharpe"])
    assert result[0]["total_pnl"] < 0


# ---------------------------------------------------------------------------
# Result contains only Python scalars (not numpy types)
# ---------------------------------------------------------------------------

def test_result_scalar_types():
    df = pd.DataFrame([make_trade(1, 5.0, 2.0, 10.0),
                       make_trade(2, -3.0, 4.0, 1.0)])
    result = optimize(df, [3.0], [8.0], top_n=1)
    row = result[0]
    assert type(row["stop_loss"])   is float
    assert type(row["take_profit"]) is float
    assert type(row["sharpe"])      is float
    assert type(row["total_pnl"])   is float
    assert type(row["stopped_out"]) is int
    assert type(row["took_profit"]) is int


# ---------------------------------------------------------------------------
# Ordering is strictly descending by Sharpe
# ---------------------------------------------------------------------------

def test_results_sorted_descending_by_sharpe():
    df = pd.DataFrame([
        make_trade(i, (-1.0)**i * (i+1) * 0.5, mae=2.0+i*0.1, mfe=2.0+i*0.1)
        for i in range(30)
    ])
    result = optimize(df, [1,2,3,4,5], [1,2,3,4,5], top_n=10)
    sharpes = [r["sharpe"] for r in result]
    assert sharpes == sorted(sharpes, reverse=True)
