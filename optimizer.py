"""Mini Optimizer — implementation.

Public entry point: optimize(trades_df, stop_losses, take_profits, top_n=5)

Strategy: fully-vectorised numpy broadcasting over the (SL × TP × trades)
space so the 32×32×5000 sweep completes in well under 1 second.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def optimize(
    trades_df: pd.DataFrame,
    stop_losses: list[float],
    take_profits: list[float],
    top_n: int = 5,
) -> list[dict]:
    """Return the top-N (stop_loss, take_profit) combinations by Sharpe ratio.

    Parameters
    ----------
    trades_df   : DataFrame with columns trade_id, entry_time, exit_time,
                  pnl, mae, mfe.  Rows with NaN in pnl/mae/mfe are dropped.
    stop_losses : Candidate stop-loss values (positive floats).
    take_profits: Candidate take-profit values (positive floats).
    top_n       : Number of results to return.

    Returns
    -------
    List of dicts, each with keys:
        stop_loss, take_profit, sharpe, total_pnl, stopped_out, took_profit
    Sorted by sharpe DESC, then total_pnl DESC, then (stop_loss, take_profit) ASC.
    """
    # ------------------------------------------------------------------ #
    # 0. Edge cases: empty inputs                                         #
    # ------------------------------------------------------------------ #
    if trades_df.empty or not stop_losses or not take_profits:
        return []

    # ------------------------------------------------------------------ #
    # 1. Clean: drop rows with NaN in the three numeric columns           #
    # ------------------------------------------------------------------ #
    df = trades_df.dropna(subset=["pnl", "mae", "mfe"])
    if df.empty:
        return []

    # ------------------------------------------------------------------ #
    # 2. Extract numpy arrays (1-D, shape: [T])                           #
    # ------------------------------------------------------------------ #
    pnl = df["pnl"].to_numpy(dtype=np.float64)   # shape (T,)
    mae = df["mae"].to_numpy(dtype=np.float64)
    mfe = df["mfe"].to_numpy(dtype=np.float64)
    T = len(pnl)

    sl_arr = np.asarray(stop_losses,  dtype=np.float64)  # shape (S,)
    tp_arr = np.asarray(take_profits, dtype=np.float64)  # shape (P,)
    S, P = len(sl_arr), len(tp_arr)

    # ------------------------------------------------------------------ #
    # 3. Broadcast to shape (S, P, T) and compute adjusted PnL           #
    #                                                                     #
    # sl3[s, p, t] = sl_arr[s]   (broadcast over p and t)                #
    # tp3[s, p, t] = tp_arr[p]   (broadcast over s and t)                #
    # mae3[s,p,t]  = mae[t]      (broadcast over s and p)                #
    # mfe3[s,p,t]  = mfe[t]      (broadcast over s and p)                #
    #                                                                     #
    # Rule (SL has priority):                                             #
    #   if mae >= sl  → adjusted = -sl                                    #
    #   elif mfe >= tp → adjusted = +tp                                   #
    #   else           → adjusted = pnl                                   #
    # ------------------------------------------------------------------ #
    sl3  = sl_arr[:, np.newaxis, np.newaxis]   # (S, 1, 1)
    tp3  = tp_arr[np.newaxis, :, np.newaxis]   # (1, P, 1)
    mae3 = mae[np.newaxis, np.newaxis, :]      # (1, 1, T)
    mfe3 = mfe[np.newaxis, np.newaxis, :]
    pnl3 = pnl[np.newaxis, np.newaxis, :]

    # sl_fired only depends on SL and trades → shape (S, 1, T)
    # tp_fired depends on all three      → shape (S, P, T) after broadcast
    sl_fired = mae3 >= sl3                          # bool (S, 1, T)
    tp_fired = (~sl_fired) & (mfe3 >= tp3)          # bool (S, P, T)

    # Build adjusted PnL array — np.where broadcasts all three correctly
    adjusted = np.where(sl_fired, -sl3,
               np.where(tp_fired,  tp3,
                                   pnl3))           # (S, P, T)

    # ------------------------------------------------------------------ #
    # 4. Per-combo statistics                                             #
    # ------------------------------------------------------------------ #
    total_pnl   = adjusted.sum(axis=2)                   # (S, P)
    # sl_fired is (S, 1, T) — broadcast to (S, P, T) before summing so
    # result has the expected (S, P) shape (stopped_out is TP-independent).
    stopped_out = np.broadcast_to(sl_fired, (S, P, T)).sum(axis=2).astype(np.int64)  # (S, P)
    took_profit = tp_fired.sum(axis=2).astype(np.int64)  # (S, P)

    # Sharpe: mean / std  (ddof=0; return 0.0 when std==0 or T==1)
    mean_pnl = adjusted.mean(axis=2)                    # (S, P)
    std_pnl  = adjusted.std(axis=2, ddof=0)             # (S, P)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(std_pnl == 0.0, 0.0, mean_pnl / std_pnl)  # (S, P)

    # ------------------------------------------------------------------ #
    # 5. Flatten and sort                                                 #
    # ------------------------------------------------------------------ #
    # Build index arrays for every (s, p) pair
    s_idx, p_idx = np.meshgrid(np.arange(S), np.arange(P), indexing="ij")
    s_flat = s_idx.ravel()          # length S*P
    p_flat = p_idx.ravel()

    sl_flat  = sl_arr[s_flat]
    tp_flat  = tp_arr[p_flat]
    sh_flat  = sharpe[s_flat, p_flat]
    tot_flat = total_pnl[s_flat, p_flat]
    so_flat  = stopped_out[s_flat, p_flat]
    tkp_flat = took_profit[s_flat, p_flat]

    # Deterministic sort: sharpe DESC, total_pnl DESC, sl ASC, tp ASC
    # numpy lexsort sorts by last key first → supply in reverse priority
    order = np.lexsort((tp_flat, sl_flat, -tot_flat, -sh_flat))

    n = min(top_n, len(order))
    top_idx = order[:n]

    # ------------------------------------------------------------------ #
    # 6. Build result list with plain Python scalars                      #
    # ------------------------------------------------------------------ #
    results = [
        {
            "stop_loss":   float(sl_flat[i]),
            "take_profit": float(tp_flat[i]),
            "sharpe":      float(sh_flat[i]),
            "total_pnl":   float(tot_flat[i]),
            "stopped_out": int(so_flat[i]),
            "took_profit": int(tkp_flat[i]),
        }
        for i in top_idx
    ]
    return results
