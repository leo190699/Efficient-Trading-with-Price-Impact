"""Small synthetic markets exercise the empirical path without private data."""

import math

import numpy as np
import pandas as pd
import pytest

from impact import build_impact_state, calibrate, compare_losses, powerlaw_state, prepare_market


def sample_market():
    rng = np.random.default_rng(42)
    signed = rng.integers(-20, 20, 60)
    price = 100 + 0.001 * signed.cumsum() + rng.normal(0, 0.02, len(signed))
    offsets = np.cumsum(rng.integers(1, 4, len(price)))
    return pd.DataFrame(
        {
            "ts_event": pd.Timestamp("2024-01-02") + pd.to_timedelta(offsets, unit="s"),
            "bid_fill": np.maximum(signed, 0),
            "ask_fill": np.maximum(-signed, 0),
            "Signed Volume": signed,
            "best_bid": price - 0.01,
            "best_ask": price + 0.01,
            "mid_price": price,
        }
    )


def test_irregular_gap_decay():
    got = build_impact_state(np.array([1.0, 0.0, 1.0]), [1, 4, 8], math.log(2) / 4)
    np.testing.assert_allclose(got, [1.0, 0.5, 1.125])


def test_power_law_respects_gaps_and_cutoff():
    result = powerlaw_state([2, 1, 4], np.array([0, 2, 6]), 1.0, 1.0, cutoff=3)
    np.testing.assert_allclose(result, [2, 1 + 2 / 3, 4])


def test_test_block_cannot_change_selection_or_development_fit():
    frame = sample_market()
    market, train, end, gross = prepare_market(frame.iloc[::-1])
    models = calibrate(market, train, end)
    frame.loc[end:, "bid_fill"] += 5000
    frame.loc[end:, "Signed Volume"] += 5000
    frame.loc[end:, "mid_price"] += 15
    changed, _, _, new_gross = prepare_market(frame)
    refitted = calibrate(changed, train, end)
    assert gross == new_gross
    assert set(models) == {"OW", "AFS", "PL"}
    for key, result in models.items():
        updated = refitted[key]
        for field in (
            "impact_lambda",
            "intercept",
            "validation_mse",
            "p",
            "half_life",
            "t0",
            "gamma_exp",
        ):
            if field in result:
                np.testing.assert_allclose(result[field], updated[field], equal_nan=True)
        assert not np.isclose(result["test_mse"], updated["test_mse"])
        assert result["test_r2"] == pytest.approx(1 - result["test_mse"] / result["baseline_mse"])


def test_constant_prices_do_not_cause_division_by_zero():
    df = sample_market()
    df["mid_price"] = 100
    market, train, end, _ = prepare_market(df)
    for result in calibrate(market, train, end).values():
        assert np.isnan(result["test_r2"])
    gain, pvalue = compare_losses([0, 0], [0, 0])
    assert np.isnan(gain) and pvalue == 1


@pytest.mark.parametrize(
    "column,value",
    [
        ("bid_fill", -1),
        ("mid_price", 0),
        ("Signed Volume", np.inf),
        ("ts_event", pd.NaT),
        ("best_bid", 101.0),
        ("ts_event", pd.Timestamp("2024-01-02 00:00:02.500")),
    ],
)
def test_bad_market_rows_are_rejected(column, value):
    df = sample_market()
    if column == "Signed Volume":
        df[column] = df[column].astype(float)
    df.loc[5, column] = value
    with pytest.raises(ValueError):
        prepare_market(df)


def test_empty_development_volume():
    df = sample_market()
    df.loc[:47, ["bid_fill", "ask_fill", "Signed Volume"]] = 0
    with pytest.raises(ValueError, match="volume"):
        prepare_market(df)


def test_empirical_notebook_cells(tmp_path, monkeypatch):
    from pathlib import Path
    import matplotlib
    import nbformat

    monkeypatch.setenv("MPLBACKEND", "Agg")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: plt.gcf().canvas.draw())
    path = tmp_path / "market.csv"
    sample_market().to_csv(path, index=False)
    monkeypatch.setenv("MARKET_DATA_PATH", str(path))
    book = Path(__file__).resolve().parents[1] / "efficient_trading_price_impact.ipynb"
    notebook = nbformat.read(book, as_version=4)
    scope = {}
    for cell in notebook.cells:
        if cell.cell_type == "markdown" and cell.source.startswith("# Task 2"):
            break
        if cell.cell_type == "code":
            exec(compile(cell.source, book.name, "exec"), scope)
    assert scope["run_empirical"]
    assert len(scope["impact_summary"]) == 3
    assert len(scope["fig"].axes) == 4
    scope["plt"].close("all")
