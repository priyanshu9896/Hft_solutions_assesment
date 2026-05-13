# Mini Optimizer — Backend Python Take-Home Assignment

A high-performance backend optimization engine for evaluating Stop-Loss (SL) and Take-Profit (TP) parameter combinations across historical trading data.

This project simulates how different `(stop_loss, take_profit)` strategies would have affected historical trades and ranks the best parameter combinations using Sharpe ratio.

---

# Overview

Given a dataset of trades containing:

* realized PnL
* Maximum Adverse Excursion (MAE)
* Maximum Favourable Excursion (MFE)

the optimizer:

1. Applies candidate SL/TP combinations
2. Recalculates adjusted trade outcomes
3. Computes performance statistics
4. Ranks parameter combinations by Sharpe ratio
5. Returns the top-performing configurations

---

# Features

* Vectorized numpy implementation
* Deterministic multi-key sorting
* Explicit SL priority handling
* Edge-case-safe Sharpe computation
* NaN-safe preprocessing
* Python-native return types
* Additional edge-case test suite
* Performance optimized for large parameter sweeps

---

# Trading Logic

For every trade and every `(SL, TP)` combination:

### Rule 1 — Stop Loss

If:

```python
mae >= stop_loss
```

then:

```python
adjusted_pnl = -stop_loss
```

---

### Rule 2 — Take Profit

Else if:

```python
mfe >= take_profit
```

then:

```python
adjusted_pnl = +take_profit
```

---

### Rule 3 — No Trigger

Else:

```python
adjusted_pnl = original_pnl
```

---

## Important

Stop-loss has priority over take-profit.

If both conditions could trigger on the same trade, the stop-loss is applied.

---

# Project Structure

```text
.
├── optimizer.py
├── NOTES.md
├── sanity_check.py
├── requirements.txt
├── tests/
│   ├── test_public.py
│   └── test_edge_cases.py
└── data/
    └── trades.csv
```

---

# Implementation Strategy

The optimizer uses:

* parameter-grid iteration for `(SL, TP)` combinations
* fully vectorized numpy operations for trade-level calculations

This provides an excellent balance of:

* readability
* maintainability
* debugging simplicity
* performance

without unnecessary overengineering.

---

# Helper Functions

| Function          | Purpose                                             |
| ----------------- | --------------------------------------------------- |
| `_clean_trades()` | Drops invalid rows and extracts numpy arrays        |
| `_apply_sl_tp()`  | Applies SL/TP rules using vectorized operations     |
| `_sharpe()`       | Computes Sharpe ratio safely with zero-std handling |
| `optimize()`      | Main orchestration function                         |

---

# Sharpe Ratio

The simplified Sharpe ratio used:

```python
sharpe = mean(pnl_series) / std(pnl_series)
```

Special handling:

* `std == 0` → returns `0.0`
* single trade → returns `0.0`
* no NaN/inf leakage

Population standard deviation (`ddof=0`) is used consistently.

---

# Deterministic Sorting

Results are sorted using:

1. Sharpe DESC
2. Total PnL DESC
3. Stop Loss ASC
4. Take Profit ASC

This guarantees stable and reproducible output.

---

# Edge Cases Handled

* Empty DataFrame
* Empty parameter lists
* NaN rows
* Single trade
* All-loss trades
* Zero standard deviation
* Exact-boundary triggering (`>=`)
* SL priority over TP
* Grid smaller than `top_n`
* Python-native scalar outputs

---

# Performance

Benchmark workload:

```text
32 × 32 × 5000 parameter sweep
```

Runtime:

* comfortably under the required runtime limit

The implementation avoids:

* `iterrows()`
* row-wise `apply()`
* Python loops over trades

---

# Running the Project

## 1. Create virtual environment

```bash
python -m venv .venv
```

Activate:

### Windows

```bash
.venv\Scripts\activate
```

### macOS/Linux

```bash
source .venv/bin/activate
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Run tests

```bash
pytest tests/ -v
```

---

## 4. Run sanity check

```bash
python sanity_check.py
```

---

# Example Usage

```python
import pandas as pd
from optimizer import optimize

df = pd.read_csv(
    "data/trades.csv",
    parse_dates=["entry_time", "exit_time"]
)

results = optimize(
    trades_df=df,
    stop_losses=[5, 10, 15],
    take_profits=[5, 10, 15],
    top_n=5,
)

print(results)
```

---

# Example Output

```python
[
    {
        "stop_loss": 5.0,
        "take_profit": 10.0,
        "sharpe": 0.234,
        "total_pnl": 1234.56,
        "stopped_out": 312,
        "took_profit": 587,
    }
]
```

---

# Testing

The project includes:

* public tests
* additional edge-case tests
* sanity checks

The custom edge-case suite validates:

* boundary behavior
* deterministic ordering
* type correctness
* NaN handling
* SL priority
* zero-standard-deviation handling

---

# Design Philosophy

The goal of this implementation was not maximum optimization complexity.

Instead, the focus was on:

* correctness
* deterministic behavior
* maintainability
* clean engineering tradeoffs
* production-oriented readability
* reliable edge-case handling

---

# Future Improvements

Potential future improvements include:

* parallel parameter evaluation
* chunked processing for very large datasets
* memory-budget-aware broadcasting
* stronger input validation
* typed dataclass result objects

---

# Tech Stack

* Python 3.10+
* NumPy
* Pandas
* Pytest

---

# License

This project was developed as part of a backend engineering take-home assignment for educational and evaluation purposes.
