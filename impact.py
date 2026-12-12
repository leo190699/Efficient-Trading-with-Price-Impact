"""Chronological calibration of transient impact models on one trading day."""

import math

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def prepare_market(frame):
    """Validate the one-second clock and normalize using development rows only."""
    fields = ["bid_fill", "ask_fill", "Signed Volume", "best_bid", "best_ask", "mid_price"]
    missing = set(["ts_event", *fields]).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len(frame) < 10:
        raise ValueError("At least ten rows are needed for the chronological split.")
    market = frame.copy()
    market["ts_event"] = pd.to_datetime(market["ts_event"], utc=True, format="mixed")
    if market["ts_event"].isna().any() or market["ts_event"].duplicated().any():
        raise ValueError("Timestamps must be present and unique.")
    market = market.sort_values("ts_event").reset_index(drop=True)
    offsets = (market["ts_event"] - market["ts_event"].iloc[0]).dt.total_seconds()
    if offsets.iloc[-1] >= 86400 or (offsets % 1 != 0).any():
        raise ValueError("Expected one trading day on a one-second grid.")
    market[fields] = market[fields].astype(float)
    if not np.isfinite(market[fields].to_numpy()).all():
        raise ValueError("Market observations must be finite.")
    if (market["mid_price"] <= 0).any() or (market["best_bid"] > market["best_ask"]).any():
        raise ValueError("Expected positive mid-prices and uncrossed quotes.")
    if (market[["bid_fill", "ask_fill"]] < 0).any().any():
        raise ValueError("Fill volumes must be nonnegative.")
    signed = market["bid_fill"] - market["ask_fill"]
    if not np.allclose(market["Signed Volume"], signed, atol=1e-9, rtol=0):
        raise ValueError("Signed Volume must equal bid_fill - ask_fill.")

    train_end, validation_end = int(0.6 * len(market)), int(0.8 * len(market))
    gross = float((market["bid_fill"] + market["ask_fill"]).iloc[:validation_end].sum())
    if not np.isfinite(gross) or gross <= 0:
        raise ValueError("Development volume must be positive and finite.")
    market["gap_seconds"] = offsets.diff().fillna(1.0)
    market["spread"] = market["best_ask"] - market["best_bid"]
    market["log_mid_return"] = np.log(market["mid_price"]).diff().fillna(0.0)
    market["normalized_flow"] = signed / gross
    return market, train_end, validation_end, gross


def build_impact_state(flow, gaps, beta):
    """Decay the previous state over each observed gap, then add the new fill."""
    state = np.empty_like(flow, dtype=float)
    state[0] = flow[0]
    for i in range(1, len(flow)):
        state[i] = math.exp(-beta * gaps[i]) * state[i - 1] + flow[i]
    return state


def powerlaw_state(flow, seconds, t0, exponent, cutoff=300):
    """Causal power-law convolution with zero fills between observed times."""
    grid = np.zeros(seconds[-1] + 1)
    grid[seconds] = flow
    kernel = (1 + np.arange(cutoff + 1) / t0) ** (-exponent)
    return np.convolve(grid, kernel)[seconds]


def power_map(values, power):
    return np.sign(values) * np.abs(values) ** power


def _fit(feature, response, rows):
    design = np.column_stack([np.ones(len(rows)), feature[rows]])
    return np.linalg.lstsq(design, response[rows], rcond=None)[0]


def calibrate(market, train_end, validation_end):
    """Select on validation loss, refit on development and score once on test."""
    flow = market["normalized_flow"].to_numpy(float)
    gaps = market["gap_seconds"].to_numpy(float)
    seconds = (market["ts_event"] - market["ts_event"].iloc[0]).dt.total_seconds().to_numpy(int)
    response = market["log_mid_return"].to_numpy(float)
    train = np.arange(1, train_end)  # The first price has no observed return.
    validation = np.arange(train_end, validation_end)
    development = np.arange(1, validation_end)
    test = np.arange(validation_end, len(market))
    baseline = np.mean((response[test] - response[development].mean()) ** 2)
    best = {}

    def consider(key, state, p, half_life=np.nan, beta=np.nan, **params):
        level = power_map(state, p)
        change = np.diff(level, prepend=level[0])
        a, b = _fit(change, response, train)
        loss = np.mean((response[validation] - (a + b * change[validation])) ** 2)
        if key not in best or loss < best[key]["validation_mse"]:
            best[key] = dict(
                state=state,
                delta_feature=change,
                validation_mse=loss,
                p=p,
                half_life=half_life,
                beta=beta,
                **params,
            )

    for half_life in np.geomspace(1.0, 300.0, 36):
        beta = math.log(2) / half_life
        state = build_impact_state(flow, gaps, beta)
        consider("OW", state, 1.0, half_life, beta)
        for power in np.linspace(0.25, 1.0, 31):
            consider("AFS", state, power, half_life, beta)
    for t0 in [0.5, 1.0, 2.0, 4.0, 8.0]:
        for exponent in np.linspace(0.4, 1.8, 8):
            state = powerlaw_state(flow, seconds, t0, exponent)
            consider("PL", state, 1.0, t0=t0, gamma_exp=exponent)

    labels = {"OW": "OW (linear)", "AFS": "AFS (power map)", "PL": "PL (power-law kernel)"}
    for key, result in best.items():
        feature = result["delta_feature"]
        intercept, slope = _fit(feature, response, development)
        prediction = intercept + slope * feature
        losses = (response - prediction) ** 2
        mse = losses[test].mean()
        result.update(
            model=labels[key],
            intercept=intercept,
            impact_lambda=slope,
            development_mse=losses[development].mean(),
            test_mse=mse,
            baseline_mse=baseline,
            test_r2=1 - mse / baseline if baseline > 0 else np.nan,
            prediction=prediction,
            impact_level=slope * power_map(result["state"], result["p"]),
        )
    return best


def compare_losses(reference, challenger):
    """Return relative RMSE reduction and a descriptive one-sided signed-rank p-value."""
    reference, challenger = np.asarray(reference), np.asarray(challenger)
    difference = reference - challenger
    gain = 1 - math.sqrt(challenger.mean() / reference.mean()) if reference.mean() > 0 else np.nan
    pvalue = wilcoxon(difference, alternative="greater").pvalue if np.any(difference) else 1.0
    return gain, pvalue
