# Efficient Trading with Transient Price Impact

[Research notebook](efficient_trading_price_impact.ipynb) · [Calibration code](impact.py) · [Regression tests](tests/test_impact.py)

How does the decay of price impact affect a trading policy? This study links a one-day empirical calibration, a continuous-time linear policy and three neural controls. The latter two experiments use the paper's calibration and run independently of the market file.

## Run locally

Use Python 3.11–3.13 in the repository root. The full neural training run uses a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyter lab efficient_trading_price_impact.ipynb
```

Select **Run All**. Without a local CSV, the notebook skips the empirical cells and proceeds to the analytical and neural experiments. An explicit but invalid `MARKET_DATA_PATH` raises an error.

## Empirical calibration

Use an authorized file at `data/merged_data.csv` or set `MARKET_DATA_PATH`. The CSV needs the following columns.

| Fields | Assumptions |
|---|---|
| `ts_event` | Unique timestamps on a one-second grid spanning less than 24 hours. Gaps are allowed. |
| `bid_fill`, `ask_fill`, `Signed Volume` | Nonnegative fills. Signed volume equals bid fills minus ask fills. |
| `best_bid`, `best_ask`, `mid_price` | Finite quotes, an uncrossed spread and a positive mid-price. |

The file must contain at least ten observations and positive development volume. Sort by time and use 60% of the rows for fitting, 20% for model selection and 20% for testing. Normalize by gross volume in the first 80% and refit the selected specifications there. The first price has no observed return. Held-out R² uses the same development mean as the constant-return baseline.

The exponential model uses decay $2^{-\Delta t/h}$ for half-life $h$. A 30-second gap at a four-second half-life retains about 0.55% of the previous impact. The power-law comparison uses a causal 300-second kernel. Missing seconds are treated as zero flow.

The original one-day study reported negative held-out R² for all three models. These historical estimates require the private CSV to reproduce. The tests use artificial series to check time alignment, holdout isolation and degenerate cases. Paired signed-rank p-values are descriptive because intraday losses can be serially dependent. Mid-price responses alone cannot establish causal execution costs.

## Analytical and neural results

- **Linear policy.** An independent stationary covariance calculation checks risk and PnL in three regimes. Optimizing both effective parameters recovers the reported Sharpe levels. Evaluating the published coordinates directly gives values about 11–53% lower than the optimized values in this implementation. The notebook shows the sensitivity profile and the unresolved parameter discrepancy.
- **Neural control.** The notebook trains three architectures for 24 epochs. A common frozen initializer and shared validation paths make epoch comparisons consistent. The analytical baseline uses the same discrete state convention. Lower scaled validation loss is better.

| Policy | Selected validation loss | Epoch |
|---|---:|---:|
| NetPower | −1.3721 | 19 |
| NetLinear | −1.3185 | 24 |
| Analytical | −1.2333 | — |
| NetSimple | −1.0035 | 21 |

These values describe one seeded CPU run. NetLinear reaches its best recorded result at the training limit. A second set of paths tests sensitivity to three scoring exponents. A larger multi-seed study is needed to assess generalization.

## Reference

Brokmann, X., Gonon, L., He, G., Itkin, D., and Muhle-Karbe, J. (2024). [*Efficient Trading with Price Impact*](https://doi.org/10.2139/ssrn.5014119).

Leolin Kamto · [MIT license](LICENSE)
