# Efficient Trading with Transient Price Impact

Quantitative research notebook on empirical price impact, optimal linear feedback policies, and neural controls under transient nonlinear impact.

## Research questions

- How do linear Obizhaeva-Wang and nonlinear Alfonsi-Fruth-Schied impact maps fit observed signed order flow?
- How sensitive is the Sharpe ratio of the optimal linear policy to its effective impact parameters?
- How do linear, feed-forward, and power-transformed neural policies compare in the discrete model?

## Main results

- The nonlinear AFS specification and a power-law kernel (PL) both improve modestly on OW within the one-day sample, although none of the three models beat a constant-return baseline on the held-out time block. A paired Wilcoxon test on squared test-set residuals is reported alongside every RMSE comparison, since a percentage RMSE gain on one held-out block is not by itself evidence of a real effect.
- The closed-form risk and PnL formulas are independently validated with stationary Gaussian covariance calculations at machine precision.
- The Section 6.2 linear Sharpe levels are recovered from the paper's stated calibration, but by optimizing two free parameters per regime rather than by evaluating the formula at the published Figure 1 coordinates. A beta_bar sensitivity profile shows the Sharpe objective is nearly flat in that parameter (its optimum sits close to the true decay in every regime), and plugging the published coordinates directly into the formula yields Sharpe ratios 11-53% below the formula's own optimum.
- The three Appendix C.2 network architectures are trained end to end with backpropagation through the impact-state recursion and a moving ergodic initializer, now seeded from a warm-up rollout under the simulator's own dynamics rather than a covariance built for a different state convention. NetPower achieves the best validation objective, followed by NetLinear, a closed-form analytical baseline, and NetSimple; a misspecification check confirms NetPower keeps its edge over NetSimple even when the scoring exponent differs from the one baked into its architecture.

## Implementation notes

- **Irregular-time recursion.** The impact state recursion `J_t = exp(-beta * dt_t) * J_{t-1} + q_t` uses the exact observed gap between timestamps, not a fixed one-step decay. At a half-life of around 4 seconds, a 30-second gap decays to `exp(-30/4) * J approx 0.0006 * J`, while an equal-interval approximation would give `exp(-1) * J approx 0.37 * J` — an order-of-magnitude difference that matters whenever the data has gaps.
- **Chronological holdout.** The empirical section uses a strict chronological split: 60% training, 20% validation (for hyperparameter selection: decay/kernel shape and exponent), and 20% test, evaluated once after every modeling choice is frozen. The normalization volume used to scale signed order flow is computed from the training+validation (development) rows only, so no information from the test block leaks into the feature scale before the test set is ever touched.

## Limitations

- The impact parameter lambda is estimated from mid-price returns, not from realized execution costs. Mid-price impact and execution cost diverge because the latter also includes bid-ask spread crossing and adverse selection on partial fills. Lambda estimated this way therefore understates the true cost of the optimal policy, and the Task 2 Sharpe ratios should be read as upper bounds. A stronger calibration would require signed transaction data with fill prices.
- The Task 2 impact-cost formula follows a Stratonovich convention (execution at the interval's time-average price); the Itô correction is on the order of a few percent of PnL — small, but not negligible next to the roughly 3% linear-vs-neural Sharpe gap reported in Section 6.2.

## Repository

- `efficient_trading_price_impact.ipynb`: research notebook with methodology, equations, diagnostics, and figures. Task 2 and Task 3 are self-contained (no external data) and their outputs in the committed notebook reflect a real, verified end-to-end run; Task 1 requires the private market data described below and its cells must be re-run locally to populate real numbers.
- `requirements.txt`: Python dependencies required to rerun the analysis.

The source paper, task sheet, and market data are not redistributed. To rerun the empirical section with an authorized copy of the data, place `merged_data.csv` in `data/` or set the `MARKET_DATA_PATH` environment variable.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab efficient_trading_price_impact.ipynb
```

## Scope

The empirical analysis uses a single day of processed market data and should not be interpreted as a causal estimate of price impact. The neural experiment uses a reduced CPU budget and is intended to validate the algorithm, not reproduce the paper's GPU results to the reported decimals. NetLinear's best validation epoch lands at the final epoch of the fixed 24-epoch budget, so it may not yet be fully converged; NetSimple and NetPower peak a few epochs earlier. An analytical closed-form baseline is included specifically so this is a measurable statement rather than a qualitative one.

## Reference

Brokmann, X., Gonon, L., He, G., Itkin, D., and Muhle-Karbe, J. (2024), [*Efficient Trading with Price Impact*](https://doi.org/10.2139/ssrn.5014119).

## Author

Leolin Kamto
