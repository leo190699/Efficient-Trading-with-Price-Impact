# Efficient Trading with Transient Price Impact

Quantitative research notebook on empirical price impact, optimal linear feedback policies, and neural controls under transient nonlinear impact.

## Research questions

- How do linear Obizhaeva-Wang and nonlinear Alfonsi-Fruth-Schied impact maps fit observed signed order flow?
- How sensitive is the Sharpe ratio of the optimal linear policy to its effective impact parameters?
- How do linear, feed-forward, and power-transformed neural policies compare in the discrete model?

## Main results

- The nonlinear AFS specification improves on OW within the one-day sample, although neither model beats a constant-return baseline on the held-out time block.
- The closed-form risk and PnL formulas are independently validated with stationary Gaussian covariance calculations.
- The Section 6.2 linear Sharpe levels are recovered from the paper's stated calibration. A discrepancy in the published effective-parameter coordinates is reported rather than fitted away.
- The three Appendix C.2 network architectures are trained end to end with backpropagation through the impact-state recursion and a moving ergodic initializer.

## Repository

- `efficient_trading_price_impact.ipynb`: executed research notebook with methodology, equations, diagnostics, and figures.
- `requirements.txt`: Python dependencies required to rerun the analysis.

The source paper, task sheet, and market data are not redistributed. To rerun the empirical section with an authorized copy of the data, place `merged_data.csv` in `data/` or set the `MARKET_DATA_PATH` environment variable.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab efficient_trading_price_impact.ipynb
```

## Scope

The empirical analysis uses a single day of processed market data and should not be interpreted as a causal estimate of price impact. The neural experiment uses a reduced CPU budget and is intended to validate the algorithm, not reproduce the paper's GPU results to the reported decimals. Its validation objectives are still improving at the final epoch, so the runs compare performance under a fixed budget rather than establish full convergence.

## Reference

Brokmann, X., Gonon, L., He, G., Itkin, D., and Muhle-Karbe, J. (2024), [*Efficient Trading with Price Impact*](https://doi.org/10.2139/ssrn.5014119).

## Author

Leolin Kamto
