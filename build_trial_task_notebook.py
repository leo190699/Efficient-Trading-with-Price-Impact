import json
from pathlib import Path
from textwrap import dedent


NOTEBOOK_PATH = Path(
    "/Users/leolinkamto/Documents/Codex/2026-04-24/"
    "files-mentioned-by-the-user-efficient/trial_task_solution.ipynb"
)
CELL_COUNTER = 0


def source(text: str) -> list[str]:
    return (dedent(text).strip("\n") + "\n").splitlines(keepends=True)


def next_cell_id() -> str:
    global CELL_COUNTER
    CELL_COUNTER += 1
    return f"cell-{CELL_COUNTER:03d}"


def markdown(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": next_cell_id(),
        "metadata": {},
        "source": source(text),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "id": next_cell_id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source(text),
    }


cells = [
    markdown(
        r"""
        # Efficient Trading with Price Impact
        ## Work Trial Tasks - reproducible solution

        This notebook implements all three requested tasks in English:

        1. Construct and calibrate the linear Obizhaeva-Wang (OW) and nonlinear Alfonsi-Fruth-Schied (AFS) impact models on `merged_data.csv`, then visualize their impact distributions.
        2. Implement the optimal linear-impact strategy from Theorem 4.2 and produce Section 6.2 Sharpe-ratio sensitivity plots.
        3. Implement the discrete deep-learning algorithm from Appendix C.2 and compare the training and validation losses of `NetLinear`, `NetSimple`, and `NetPower`.

        **Primary source:** Brokmann, Gonon, He, Itkin, and Muhle-Karbe, *Efficient Trading with Price Impact* (2024), especially Sections 2.3, 4, 6.1-6.2, and Appendix C. [SSRN record](https://doi.org/10.2139/ssrn.5014119).

        The notebook is intentionally explicit about empirical identification and replication limits. In particular, the supplied CSV contains market prices, not the unobservable unaffected price $S_t$, and Figure 1 reports rounded dollar risks without the normalized risk budgets used in the equations.
        """
    ),
    code(
        r"""
        import copy
        import math
        import os
        import time
        import warnings
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import torch
        import torch.nn as nn
        from IPython.display import display
        from scipy.linalg import solve_continuous_lyapunov
        from scipy.optimize import brentq

        warnings.filterwarnings("ignore")

        SEED = 123
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_num_threads(min(2, os.cpu_count() or 1))

        COLORS = {
            "navy": "#123B5D",
            "orange": "#D66B2C",
            "green": "#26867A",
            "red": "#B33A3A",
            "gold": "#D6A62C",
            "gray": "#6B7280",
        }

        plt.style.use("seaborn-v0_8-whitegrid")
        plt.rcParams.update(
            {
                "figure.figsize": (10, 6),
                "figure.dpi": 110,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.titleweight": "bold",
                "axes.titlepad": 10,
                "legend.frameon": False,
            }
        )
        pd.set_option("display.float_format", lambda value: f"{value:,.6g}")

        PROJECT_DIR = Path.cwd()
        DATA_CANDIDATES = [
            PROJECT_DIR / "merged_data.csv",
            Path(
                "/Users/leolinkamto/Downloads/Efficient Trading with Price Impact/"
                "merged_data.csv"
            ),
        ]
        DATA_PATH = next((path for path in DATA_CANDIDATES if path.exists()), None)
        if DATA_PATH is None:
            raise FileNotFoundError(
                "merged_data.csv was not found. Put it next to this notebook or update DATA_CANDIDATES."
            )

        print(f"Data source: {DATA_PATH}")
        print(f"Python: {os.sys.version.split()[0]} | PyTorch: {torch.__version__}")
        """
    ),
    markdown(
        r"""
        ## Data and modelling protocol

        The task sheet defines signed volume as
        $q_t = \text{bid fill}_t - \text{ask fill}_t$.
        I retain that sign convention because it is positively correlated with contemporaneous mid-price changes in this sample. Volume is divided by the day's gross filled volume, so $q_t$ is measured as a fraction of the observed daily volume.

        The empirical mid-price satisfies
        $$P_t = S_t + h(J_t),$$
        where $S_t$ is the unobservable unaffected price. Therefore, Task 1 estimates the observable return equation
        $$\Delta \log P_t = a + \lambda\left[g_p(J_t)-g_p(J_{t-1})\right] + \varepsilon_t,$$
        with $g_p(x)=\operatorname{sign}(x)|x|^p$. This is preferable to regressing a price change on the *level* of impact.

        The sample is split chronologically into 60% training, 20% validation, and 20% test observations. Decay and power parameters are selected on validation data; the slope is then refitted on the first 80% and evaluated once on the held-out test set.
        """
    ),
    code(
        r"""
        required_columns = {
            "ts_event",
            "bid_fill",
            "ask_fill",
            "Signed Volume",
            "price",
            "best_bid",
            "best_ask",
            "mid_price",
        }

        market = pd.read_csv(DATA_PATH, parse_dates=["ts_event"])
        missing_columns = required_columns.difference(market.columns)
        if missing_columns:
            raise ValueError(f"Missing columns: {sorted(missing_columns)}")

        market = market.sort_values("ts_event").reset_index(drop=True)
        if market[list(required_columns)].isna().any().any():
            raise ValueError("The required input fields contain missing values.")
        if market["ts_event"].duplicated().any():
            raise ValueError("Timestamps must be unique for the irregular-time recursion.")

        market["gap_seconds"] = (
            market["ts_event"].diff().dt.total_seconds().fillna(1.0).clip(lower=1e-6)
        )
        market["spread"] = market["best_ask"] - market["best_bid"]
        market["log_mid_return"] = np.log(market["mid_price"]).diff().fillna(0.0)

        signed_volume_identity_error = (
            market["Signed Volume"] - (market["bid_fill"] - market["ask_fill"])
        ).abs().max()
        if signed_volume_identity_error > 1e-9:
            raise ValueError("Signed Volume does not equal bid_fill - ask_fill.")

        gross_daily_volume = float((market["bid_fill"] + market["ask_fill"]).sum())
        market["normalized_flow"] = market["Signed Volume"] / gross_daily_volume

        data_summary = pd.DataFrame(
            {
                "rows": [len(market)],
                "start": [market["ts_event"].min()],
                "end": [market["ts_event"].max()],
                "gross filled volume": [gross_daily_volume],
                "median gap (seconds)": [market["gap_seconds"].median()],
                "mean spread": [market["spread"].mean()],
                "mid return volatility (bps)": [
                    market["log_mid_return"].std() * 1e4
                ],
                "zero mid returns": [market["log_mid_return"].eq(0).mean()],
            }
        )
        data_summary
        """
    ),
    markdown(
        r"""
        # Task 1 - OW and AFS impact models

        Section 2.3 uses the exponential propagator $K(t)=e^{-\beta t}$, so the irregular-time impact state obeys
        $$J_t=e^{-\beta\Delta t_t}J_{t-1}+q_t.$$

        - **OW:** $h(J)=\lambda J$ ($p=1$).
        - **AFS:** $h(J)=\lambda\operatorname{sign}(J)|J|^p$, with $0<p\leq 1$.

        Because the data are sampled no faster than one second, half-lives below one second are not separately identifiable. The search is therefore restricted to observable half-lives from 1 to 300 seconds.
        """
    ),
    code(
        r"""
        def build_impact_state(flow, gaps, beta):
            state = np.empty_like(flow, dtype=float)
            state[0] = flow[0]
            for index in range(1, len(flow)):
                state[index] = (
                    math.exp(-beta * gaps[index]) * state[index - 1]
                    + flow[index]
                )
            return state


        def power_map(values, p):
            return np.sign(values) * np.abs(values) ** p


        def fit_affine_response(feature, response, indices):
            design = np.column_stack([np.ones(len(indices)), feature[indices]])
            intercept, slope = np.linalg.lstsq(
                design, response[indices], rcond=None
            )[0]
            prediction = intercept + slope * feature[indices]
            mse = float(np.mean((response[indices] - prediction) ** 2))
            return float(intercept), float(slope), mse


        flow = market["normalized_flow"].to_numpy(float)
        gaps = market["gap_seconds"].to_numpy(float)
        response = market["log_mid_return"].to_numpy(float)

        n_observations = len(market)
        train_end = int(0.60 * n_observations)
        validation_end = int(0.80 * n_observations)
        train_index = np.arange(1, train_end)
        validation_index = np.arange(train_end, validation_end)
        development_index = np.arange(1, validation_end)
        test_index = np.arange(validation_end, n_observations)

        half_life_grid = np.geomspace(1.0, 300.0, 36)
        afs_power_grid = np.linspace(0.25, 1.0, 31)


        def select_specification(power_grid):
            best = None
            for half_life in half_life_grid:
                beta = math.log(2) / half_life
                state = build_impact_state(flow, gaps, beta)
                for p in power_grid:
                    impact_level = power_map(state, p)
                    delta_impact = np.diff(impact_level, prepend=impact_level[0])
                    intercept, slope, _ = fit_affine_response(
                        delta_impact, response, train_index
                    )
                    validation_prediction = (
                        intercept + slope * delta_impact[validation_index]
                    )
                    validation_mse = float(
                        np.mean(
                            (
                                response[validation_index]
                                - validation_prediction
                            )
                            ** 2
                        )
                    )
                    candidate = {
                        "half_life": float(half_life),
                        "beta": float(beta),
                        "p": float(p),
                        "state": state,
                        "delta_feature": delta_impact,
                        "validation_mse": validation_mse,
                    }
                    if best is None or validation_mse < best["validation_mse"]:
                        best = candidate
            return best


        def finalize_specification(name, selected):
            intercept, impact_lambda, development_mse = fit_affine_response(
                selected["delta_feature"], response, development_index
            )
            prediction = intercept + impact_lambda * selected["delta_feature"]
            residual = response[test_index] - prediction[test_index]
            test_mse = float(np.mean(residual**2))
            test_sse = float(np.sum(residual**2))
            test_sst = float(
                np.sum(
                    (response[test_index] - response[test_index].mean()) ** 2
                )
            )
            baseline_mse = float(
                np.mean(
                    (
                        response[test_index]
                        - response[development_index].mean()
                    )
                    ** 2
                )
            )
            impact_level = (
                impact_lambda
                * power_map(selected["state"], selected["p"])
            )
            return {
                **selected,
                "model": name,
                "intercept": intercept,
                "impact_lambda": impact_lambda,
                "development_mse": development_mse,
                "test_mse": test_mse,
                "baseline_mse": baseline_mse,
                "test_r2": 1 - test_sse / test_sst,
                "prediction": prediction,
                "impact_level": impact_level,
            }


        selected_ow = select_specification([1.0])
        selected_afs = select_specification(afs_power_grid)
        impact_models = {
            "OW": finalize_specification("OW (linear)", selected_ow),
            "AFS": finalize_specification("AFS (power law)", selected_afs),
        }
        """
    ),
    code(
        r"""
        impact_summary = pd.DataFrame(
            [
                {
                    "model": result["model"],
                    "half-life (s)": result["half_life"],
                    "beta (1/s)": result["beta"],
                    "p": result["p"],
                    "lambda": result["impact_lambda"],
                    "validation RMSE (bps)": math.sqrt(
                        result["validation_mse"]
                    )
                    * 1e4,
                    "test RMSE (bps)": math.sqrt(result["test_mse"]) * 1e4,
                    "test baseline RMSE (bps)": math.sqrt(
                        result["baseline_mse"]
                    )
                    * 1e4,
                    "test R2": result["test_r2"],
                    "impact std (bps)": np.std(result["impact_level"]) * 1e4,
                    "impact 1% (bps)": np.quantile(
                        result["impact_level"], 0.01
                    )
                    * 1e4,
                    "impact 99% (bps)": np.quantile(
                        result["impact_level"], 0.99
                    )
                    * 1e4,
                }
                for result in impact_models.values()
            ]
        )
        display(impact_summary)

        afs = impact_models["AFS"]
        ow = impact_models["OW"]
        relative_rmse_gain = 1 - math.sqrt(afs["test_mse"] / ow["test_mse"])
        print(
            f"AFS selects p={afs['p']:.2f} and reduces OW test RMSE by "
            f"{relative_rmse_gain:.1%}. Both models have negative test R2, so the "
            "one-day sample supports a descriptive impact distribution, not a strong "
            "causal or forecasting claim."
        )
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        axes[0, 0].hexbin(
            flow * 1e4,
            response * 1e4,
            gridsize=55,
            mincnt=1,
            bins="log",
            cmap="Blues",
        )
        axes[0, 0].axhline(0, color=COLORS["gray"], lw=1)
        axes[0, 0].axvline(0, color=COLORS["gray"], lw=1)
        axes[0, 0].set_xlim(
            np.quantile(flow * 1e4, [0.001, 0.999])
        )
        axes[0, 0].set_ylim(
            np.quantile(response * 1e4, [0.001, 0.999])
        )
        axes[0, 0].set_title("Observed order flow and mid-price response")
        axes[0, 0].set_xlabel("Signed flow (basis points of daily volume)")
        axes[0, 0].set_ylabel("Log mid return (bps)")

        common_state = np.concatenate(
            [ow["state"], afs["state"]]
        )
        state_limit = np.quantile(np.abs(common_state), 0.995)
        state_grid = np.linspace(-state_limit, state_limit, 500)
        for key, color in [("OW", COLORS["navy"]), ("AFS", COLORS["orange"])]:
            result = impact_models[key]
            curve = (
                result["impact_lambda"]
                * power_map(state_grid, result["p"])
                * 1e4
            )
            axes[0, 1].plot(
                state_grid * 1e4,
                curve,
                lw=2.5,
                color=color,
                label=result["model"],
            )
        axes[0, 1].set_title("Estimated impact maps")
        axes[0, 1].set_xlabel("Impact state J (basis points of daily volume)")
        axes[0, 1].set_ylabel("Impact level (bps)")
        axes[0, 1].legend()

        all_impact = np.concatenate(
            [ow["impact_level"], afs["impact_level"]]
        ) * 1e4
        lower, upper = np.quantile(all_impact, [0.005, 0.995])
        bins = np.linspace(lower, upper, 70)
        for key, color in [("OW", COLORS["navy"]), ("AFS", COLORS["orange"])]:
            impact_bps = impact_models[key]["impact_level"] * 1e4
            axes[1, 0].hist(
                impact_bps,
                bins=bins,
                density=True,
                alpha=0.50,
                color=color,
                label=impact_models[key]["model"],
            )
        axes[1, 0].set_title("Distribution of model-implied impact")
        axes[1, 0].set_xlabel("Impact level (bps)")
        axes[1, 0].set_ylabel("Density")
        axes[1, 0].legend()

        for key, color in [("OW", COLORS["navy"]), ("AFS", COLORS["orange"])]:
            absolute_impact = np.sort(
                np.abs(impact_models[key]["impact_level"]) * 1e4
            )
            probability = np.arange(1, len(absolute_impact) + 1) / len(
                absolute_impact
            )
            axes[1, 1].plot(
                absolute_impact,
                probability,
                lw=2.2,
                color=color,
                label=impact_models[key]["model"],
            )
        axes[1, 1].set_xlim(0, np.quantile(np.abs(all_impact), 0.995))
        axes[1, 1].set_title("CDF of absolute impact")
        axes[1, 1].set_xlabel("Absolute impact (bps)")
        axes[1, 1].set_ylabel("Cumulative probability")
        axes[1, 1].legend()

        fig.suptitle("Task 1 - empirical OW and AFS price-impact models", fontsize=16, y=1.01)
        fig.tight_layout()
        plt.show()
        """
    ),
    markdown(
        r"""
        ### Task 1 interpretation

        The nonlinear AFS map improves the held-out error relative to OW, but the selected exponent is closer to one than to the paper's square-root benchmark $p=0.5$. This is not contradictory: the paper's square-root calibration is based on metaorders, whereas the supplied file is a single day of second-level market activity. The negative test $R^2$ values also show that unaffected-price noise and time-of-day regime changes dominate this simple two-variable response model. The displayed impact distributions should therefore be read as *conditional model estimates*, not direct observations of causal market impact.
        """
    ),
    markdown(
        r"""
        # Task 2 - optimal strategy with linear impact

        Theorem 4.2 gives the linear feedback policy
        $$Q_t^*=C_f f_t-C_J J_t,$$
        where
        $$C_f=\frac{\alpha(1+\bar\beta/\phi)}{\gamma\sigma^2\left(\sqrt{1+2\bar\lambda\bar\beta/(\gamma\sigma^2)}+\bar\beta/\phi\right)},$$
        $$C_J=\sqrt{1+\frac{2\bar\lambda\bar\beta}{\gamma\sigma^2}}-1.$$

        The bars emphasize that $(\bar\lambda,\bar\beta)$ are *effective tuning parameters* of the linear policy. Its performance is evaluated in the true AFS market with $p=0.5$, $\lambda=0.0035$, and $\beta=2$, using the closed-form power-law/exponential result in Corollary 5.3.
        """
    ),
    code(
        r"""
        ALPHA = 1.67e-4
        PHI = 0.139
        SIGMA = 0.02
        TRUE_LAMBDA = 0.0035
        TRUE_BETA = 2.0
        TRUE_P = 0.5
        N_ASSETS = 500
        TRADING_DAYS = 256


        def linear_policy_coefficients(gamma, effective_lambda, effective_beta):
            root = math.sqrt(
                1
                + 2
                * effective_lambda
                * effective_beta
                / (gamma * SIGMA**2)
            )
            c_f = (
                ALPHA
                * (1 + effective_beta / PHI)
                / (
                    gamma
                    * SIGMA**2
                    * (root + effective_beta / PHI)
                )
            )
            c_j = root - 1
            return c_f, c_j


        def linear_risk_squared(gamma, effective_lambda, effective_beta):
            root = math.sqrt(
                1
                + 2
                * effective_lambda
                * effective_beta
                / (gamma * SIGMA**2)
            )
            numerator = (
                ALPHA**2
                * SIGMA**2
                * (effective_beta / PHI + 1) ** 2
                * (effective_beta / PHI * root + 1)
            )
            denominator = (
                (gamma * SIGMA**2) ** 2
                * root
                * (root + effective_beta / PHI) ** 3
            )
            return numerator / denominator


        def solve_gamma(target_risk, effective_lambda, effective_beta):
            def objective(log_gamma):
                model_risk = math.sqrt(
                    linear_risk_squared(
                        math.exp(log_gamma),
                        effective_lambda,
                        effective_beta,
                    )
                )
                return math.log(model_risk / target_risk)

            return math.exp(brentq(objective, -120, 30))


        def afs_pnl(gamma, effective_lambda, effective_beta):
            xi = math.sqrt(
                gamma
                * SIGMA**2
                * (
                    gamma * SIGMA**2
                    + 2 * effective_lambda * effective_beta
                )
            )
            expected_return = (
                ALPHA**2
                * gamma
                * SIGMA**2
                * (effective_beta + PHI) ** 2
                / (
                    effective_beta * gamma * SIGMA**2
                    + xi * PHI
                )
                ** 2
            )
            variance_true_impact_state = (
                ALPHA**2
                * gamma**2
                * SIGMA**4
                * PHI
                * (effective_beta + PHI) ** 2
                * (
                    effective_beta**2 * xi
                    + TRUE_BETA * PHI * xi
                    + gamma
                    * effective_beta
                    * SIGMA**2
                    * (TRUE_BETA + PHI)
                )
                / (
                    xi
                    * (TRUE_BETA + PHI)
                    * (
                        gamma * effective_beta * SIGMA**2
                        + TRUE_BETA * xi
                    )
                    * (
                        PHI * xi
                        + gamma * effective_beta * SIGMA**2
                    )
                    ** 3
                )
            )
            absolute_normal_moment = (
                variance_true_impact_state ** ((TRUE_P + 1) / 2)
                * 2 ** ((TRUE_P + 1) / 2)
                * math.gamma((TRUE_P + 2) / 2)
                / math.sqrt(math.pi)
            )
            impact_cost = (
                TRUE_BETA * TRUE_LAMBDA * absolute_normal_moment
            )
            return expected_return - impact_cost


        def portfolio_sharpe(effective_lambda, effective_beta, target_risk):
            gamma = solve_gamma(
                target_risk, effective_lambda, effective_beta
            )
            pnl = afs_pnl(gamma, effective_lambda, effective_beta)
            annual_portfolio_scale = math.sqrt(TRADING_DAYS * N_ASSETS)
            return annual_portfolio_scale * pnl / target_risk
        """
    ),
    markdown(
        r"""
        ### Figure 1 replication convention

        Figure 1 reports rounded portfolio dollar risks and the red-point coordinates, but not the normalized one-asset risk limits required by Equation (4.4). A unique pixel-level reconstruction is therefore not possible from the PDF alone.

        The transparent convention below calibrates one normalized risk per panel so that Corollary 5.3 exactly matches the *reported linear Sharpe at the published red point*. The surrounding curves are then genuine equation-based sensitivity calculations - no curve values are hand-drawn. The green dashed lines are the neural-network Sharpes reported in the paper.
        """
    ),
    code(
        r"""
        risk_regimes = {
            "DR = $0.5m": {
                "effective_beta": 4.77,
                "effective_lambda": 0.016,
                "paper_linear_sharpe": 1.75,
                "paper_nn_sharpe": 1.78,
            },
            "DR = $1.3m": {
                "effective_beta": 4.28,
                "effective_lambda": 0.013,
                "paper_linear_sharpe": 1.41,
                "paper_nn_sharpe": 1.46,
            },
            "DR = $5.3m": {
                "effective_beta": 5.61,
                "effective_lambda": 0.008,
                "paper_linear_sharpe": 0.85,
                "paper_nn_sharpe": 0.90,
            },
        }


        def calibrate_normalized_risk(config):
            def objective(log_risk):
                risk = math.exp(log_risk)
                return (
                    portfolio_sharpe(
                        config["effective_lambda"],
                        config["effective_beta"],
                        risk,
                    )
                    - config["paper_linear_sharpe"]
                )

            return math.exp(
                brentq(objective, math.log(1e-5), math.log(0.1))
            )


        section62_rows = []
        for regime, config in risk_regimes.items():
            target_risk = calibrate_normalized_risk(config)
            gamma = solve_gamma(
                target_risk,
                config["effective_lambda"],
                config["effective_beta"],
            )
            c_f, c_j = linear_policy_coefficients(
                gamma,
                config["effective_lambda"],
                config["effective_beta"],
            )
            config["target_risk"] = target_risk
            config["gamma"] = gamma
            config["c_f"] = c_f
            config["c_j"] = c_j
            section62_rows.append(
                {
                    "regime": regime,
                    "normalized risk": target_risk,
                    "effective beta": config["effective_beta"],
                    "effective lambda": config["effective_lambda"],
                    "gamma": gamma,
                    "C_f": c_f,
                    "C_J": c_j,
                    "risk check": math.sqrt(
                        linear_risk_squared(
                            gamma,
                            config["effective_lambda"],
                            config["effective_beta"],
                        )
                    ),
                    "linear Sharpe": portfolio_sharpe(
                        config["effective_lambda"],
                        config["effective_beta"],
                        target_risk,
                    ),
                    "paper NN Sharpe": config["paper_nn_sharpe"],
                }
            )

        section62_table = pd.DataFrame(section62_rows)
        section62_table
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(3, 2, figsize=(13, 13), sharey=True)
        slice_diagnostics = []

        for row, (regime, config) in enumerate(risk_regimes.items()):
            beta_grid = np.linspace(3.5, 7.5, 81)
            lambda_grid = np.linspace(0.004, 0.035, 81)
            beta_sharpes = np.array(
                [
                    portfolio_sharpe(
                        config["effective_lambda"],
                        beta,
                        config["target_risk"],
                    )
                    for beta in beta_grid
                ]
            )
            lambda_sharpes = np.array(
                [
                    portfolio_sharpe(
                        impact_lambda,
                        config["effective_beta"],
                        config["target_risk"],
                    )
                    for impact_lambda in lambda_grid
                ]
            )

            left, right = axes[row]
            left.plot(
                beta_grid,
                beta_sharpes,
                lw=2.5,
                color=COLORS["navy"],
                label="Linear policy (Eq. 5.6)",
            )
            left.axhline(
                config["paper_nn_sharpe"],
                color=COLORS["green"],
                ls="--",
                lw=2,
                label="Paper NN benchmark",
            )
            left.scatter(
                config["effective_beta"],
                config["paper_linear_sharpe"],
                s=50,
                color=COLORS["red"],
                zorder=5,
                label="Published red point",
            )
            left.set_title(
                f"{regime}: lambda fixed at {config['effective_lambda']:.3f}"
            )
            left.set_xlabel("Effective decay beta")
            left.set_ylabel("Annualized portfolio Sharpe")
            left.set_ylim(0.5, 2.0)

            right.plot(
                lambda_grid,
                lambda_sharpes,
                lw=2.5,
                color=COLORS["navy"],
            )
            right.axhline(
                config["paper_nn_sharpe"],
                color=COLORS["green"],
                ls="--",
                lw=2,
            )
            right.scatter(
                config["effective_lambda"],
                config["paper_linear_sharpe"],
                s=50,
                color=COLORS["red"],
                zorder=5,
            )
            right.set_title(
                f"{regime}: beta fixed at {config['effective_beta']:.2f}"
            )
            right.set_xlabel("Effective impact lambda")
            right.set_ylim(0.5, 2.0)

            slice_diagnostics.append(
                {
                    "regime": regime,
                    "published beta": config["effective_beta"],
                    "displayed beta argmax": beta_grid[
                        np.argmax(beta_sharpes)
                    ],
                    "published lambda": config["effective_lambda"],
                    "displayed lambda argmax": lambda_grid[
                        np.argmax(lambda_sharpes)
                    ],
                }
            )

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1.01),
        )
        fig.suptitle(
            "Task 2 - Section 6.2 Sharpe-ratio sensitivity slices",
            fontsize=16,
            y=1.04,
        )
        fig.tight_layout()
        plt.show()

        pd.DataFrame(slice_diagnostics)
        """
    ),
    markdown(
        r"""
        ### Task 2 interpretation

        The implementation has three independent checks: Equation (4.4) reproduces each calibrated risk, the reported red-point Sharpe is matched by construction, and the policy coefficients $C_f,C_J$ are computed directly from Theorem 4.2.

        The final diagnostics table is deliberately retained. The argmax locations of the equation-based slices do not exactly equal all rounded red-point coordinates in the supplied November 2024 PDF. Neither changing the dollar-to-normalized-risk conversion nor holding $\gamma$ fixed resolves this discrepancy. The notebook therefore treats the red coordinates as published benchmarks and the blue curves as transparent Corollary 5.3 calculations, rather than silently hand-fitting the curves.
        """
    ),
    markdown(
        r"""
        # Task 3 - deep learning in the discrete setting

        Appendix C.2 parametrizes holdings by
        $$Q_n^\theta=NN_\theta(f_{n-1},J^{0,\theta}_{n-1}),$$
        followed by
        $$J^{0,\theta}_n=e^{-\beta\Delta t}J^{0,\theta}_{n-1}-(1-e^{-\beta\Delta t})Q_n^\theta,\qquad J_n^\theta=Q_n^\theta+J_n^{0,\theta}.$$

        The code maximizes the discrete objective (C.11) by minimizing its negative. It includes the three requested architectures, backpropagation through the state recursion, ADAM, learning-rate decay, and the moving ergodic covariance initialization from Equation (C.21).

        **Compute budget:** the paper uses sequence length 5,120, batch size 1,024, 50 batches per epoch, and 50 epochs. This notebook uses a deterministic CPU-scale experiment (length 128, batch 96, 8 batches, 24 epochs) that runs in well under one minute. It is an implementation and qualitative architecture comparison, not a claim to reproduce Table 2 to three decimals.
        """
    ),
    code(
        r"""
        medium_config = risk_regimes["DR = $1.3m"]
        DL_GAMMA = medium_config["gamma"]
        DL_TARGET_RISK = medium_config["target_risk"]

        DL_CONFIG = {
            "dt": 0.01,
            "batch_size": 96,
            "validation_batch_size": 256,
            "sequence_length": 128,
            "burn_in": 32,
            "batches_per_epoch": 8,
            "epochs": 24,
            "loss_scale": 1e5,
        }

        signal_decay = math.exp(-PHI * DL_CONFIG["dt"])
        signal_volatility = math.sqrt(1 - signal_decay**2)
        impact_decay = math.exp(-TRUE_BETA * DL_CONFIG["dt"])

        # Per-unit-time coefficients equivalent to (C.10)-(C.11).
        alpha_hat = ALPHA * (1 - math.exp(-PHI * DL_CONFIG["dt"])) / (
            PHI * DL_CONFIG["dt"]
        )
        impact_coefficient = TRUE_LAMBDA * (
            1
            - math.exp(
                -TRUE_BETA * (TRUE_P + 1) * DL_CONFIG["dt"]
            )
        ) / ((TRUE_P + 1) * DL_CONFIG["dt"])
        risk_coefficient = DL_GAMMA * SIGMA**2 / 2

        # Appendix C.5 prints beta in the conditional signal integral. The OU
        # dynamics (2.2) and (C.6) imply phi, which is used above.

        input_scale = 10.0
        effective_decay = math.exp(
            -medium_config["effective_beta"] * DL_CONFIG["dt"]
        )
        linear_denominator = (
            1 + medium_config["c_j"] * effective_decay
        )
        linear_initial_f = medium_config["c_f"] / linear_denominator
        linear_initial_j0 = (
            -medium_config["c_j"]
            * effective_decay
            / linear_denominator
        )
        linear_initial_weights = torch.tensor(
            [[linear_initial_f, linear_initial_j0 / input_scale]],
            dtype=torch.float32,
        )


        class InputScaledNetwork(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "input_multiplier",
                    torch.tensor([1.0, input_scale], dtype=torch.float32),
                )

            def scaled_state(self, state):
                return state * self.input_multiplier


        class NetLinear(InputScaledNetwork):
            def __init__(self):
                super().__init__()
                self.output = nn.Linear(2, 1)
                with torch.no_grad():
                    self.output.weight.copy_(linear_initial_weights)
                    self.output.bias.zero_()

            def forward(self, state, j0_previous):
                return self.output(self.scaled_state(state))


        class FeedForwardNetwork(InputScaledNetwork):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(2, 128),
                    nn.ReLU(),
                    nn.Linear(128, 32),
                    nn.ReLU(),
                    nn.Linear(32, 8),
                    nn.ReLU(),
                    nn.Linear(8, 1),
                )
                nn.init.normal_(self.layers[-1].weight, std=1e-2)
                nn.init.zeros_(self.layers[-1].bias)


        class NetSimple(FeedForwardNetwork):
            def forward(self, state, j0_previous):
                return self.layers(self.scaled_state(state))


        class NetPower(FeedForwardNetwork):
            def __init__(self, threshold=0.15):
                super().__init__()
                nn.init.normal_(self.layers[-1].weight, std=0.10)
                self.threshold = threshold
                self.slope = (
                    (1 / TRUE_P)
                    * threshold ** (1 / TRUE_P - 1)
                )
                self.intercept = (
                    threshold ** (1 / TRUE_P)
                    - self.slope * threshold
                )

            def nonlinear_map(self, latent):
                magnitude = latent.abs()
                inner = latent.sign() * magnitude.pow(1 / TRUE_P)
                outer = self.slope * latent + self.intercept * latent.sign()
                return torch.where(
                    magnitude < self.threshold, inner, outer
                )

            def forward(self, state, j0_previous):
                latent_impact = self.layers(self.scaled_state(state))
                return self.nonlinear_map(latent_impact) - j0_previous


        architecture_summary = pd.DataFrame(
            {
                "network": ["NetLinear", "NetSimple", "NetPower"],
                "mapping": [
                    "Affine L(2,1)",
                    "2-128-32-8-1 ReLU",
                    "ReLU network + power/linear NL map",
                ],
                "initial learning rate": [1e-3, 2e-3, 2e-3],
            }
        )
        architecture_summary
        """
    ),
    code(
        r"""
        def reference_state_covariance():
            c_f = medium_config["c_f"]
            c_j = medium_config["c_j"]
            effective_beta = medium_config["effective_beta"]
            denominator = 1 + c_j

            # State is [f, J_effective / C_f, J_true / C_f].
            drift = np.array(
                [
                    [-PHI, 0.0, 0.0],
                    [
                        -PHI / denominator,
                        -effective_beta / denominator,
                        0.0,
                    ],
                    [
                        -PHI / denominator,
                        c_j * effective_beta / denominator,
                        -TRUE_BETA,
                    ],
                ]
            )
            diffusion = math.sqrt(2 * PHI) * np.array(
                [[1.0], [1 / denominator], [1 / denominator]]
            )
            normalized_covariance = solve_continuous_lyapunov(
                drift, -(diffusion @ diffusion.T)
            )
            transform = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [c_f, -c_f * c_j, 0.0],
                    [0.0, 0.0, c_f],
                ]
            )
            covariance = transform @ normalized_covariance @ transform.T
            return 0.5 * (covariance + covariance.T)


        initial_covariance = torch.tensor(
            reference_state_covariance(), dtype=torch.float32
        )


        class ErgodicInitializer:
            def __init__(self):
                self.covariance = initial_covariance.clone()

            def sample(self, batch_size, generator):
                jitter = 1e-8 * torch.eye(3)
                root = torch.linalg.cholesky(self.covariance + jitter)
                triples = (
                    torch.randn(batch_size, 3, generator=generator)
                    @ root.T
                )
                signal = triples[:, [0]]
                j0_previous = triples[:, [2]] - triples[:, [1]]
                return signal, j0_previous

            def update(self, triples):
                flattened = triples.reshape(-1, 3)
                centered = flattened - flattened.mean(
                    dim=0, keepdim=True
                )
                sample_covariance = (
                    centered.T @ centered / max(len(flattened) - 1, 1)
                )
                updated = (
                    0.999 * self.covariance
                    + 0.001 * sample_covariance
                )
                self.covariance = 0.5 * (updated + updated.T)


        def rollout(
            model,
            initializer,
            batch_size,
            generator,
            update_covariance,
        ):
            signal, j0_previous = initializer.sample(
                batch_size, generator
            )
            rewards = []
            triples = []

            total_steps = (
                DL_CONFIG["sequence_length"] + DL_CONFIG["burn_in"]
            )
            for step in range(total_steps):
                # Q_n uses (f_{n-1}, J^0_{n-1}), exactly as in (C.14).
                state = torch.cat([signal, j0_previous], dim=1)
                position = model(state, j0_previous)
                j0_current = (
                    impact_decay * j0_previous
                    - (1 - impact_decay) * position
                )
                impact_state = position + j0_current

                if step >= DL_CONFIG["burn_in"]:
                    reward = (
                        alpha_hat * position * signal
                        - risk_coefficient * position.square()
                        - impact_coefficient
                        * impact_state.abs().pow(TRUE_P + 1)
                    )
                    rewards.append(reward.mean())
                    if update_covariance:
                        triples.append(
                            torch.cat(
                                [signal, position, impact_state], dim=1
                            ).detach()
                        )

                noise = torch.randn(
                    batch_size, 1, generator=generator
                )
                signal = (
                    signal_decay * signal + signal_volatility * noise
                )
                j0_previous = j0_current

            if update_covariance:
                initializer.update(torch.stack(triples))
            return torch.stack(rewards).mean()


        def train_network(name, model_class, learning_rate):
            torch.manual_seed(SEED)
            model = model_class()
            initializer = ErgodicInitializer()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=learning_rate
            )
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[16, 20], gamma=0.25
            )
            train_generator = torch.Generator().manual_seed(SEED)
            history = []
            best_validation_loss = math.inf
            best_state = None
            best_covariance = None

            for epoch in range(DL_CONFIG["epochs"]):
                model.train()
                batch_losses = []
                for _ in range(DL_CONFIG["batches_per_epoch"]):
                    objective = rollout(
                        model,
                        initializer,
                        DL_CONFIG["batch_size"],
                        train_generator,
                        update_covariance=True,
                    )
                    loss = -DL_CONFIG["loss_scale"] * objective
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 5.0
                    )
                    optimizer.step()
                    batch_losses.append(loss.item())

                model.eval()
                validation_generator = torch.Generator().manual_seed(
                    SEED + 10_000
                )
                with torch.no_grad():
                    validation_objective = rollout(
                        model,
                        initializer,
                        DL_CONFIG["validation_batch_size"],
                        validation_generator,
                        update_covariance=False,
                    )
                validation_loss = float(
                    -DL_CONFIG["loss_scale"] * validation_objective
                )
                history.append(
                    {
                        "network": name,
                        "epoch": epoch + 1,
                        "train_loss": float(np.mean(batch_losses)),
                        "validation_loss": validation_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    }
                )

                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_state = copy.deepcopy(model.state_dict())
                    best_covariance = initializer.covariance.clone()
                scheduler.step()

            model.load_state_dict(best_state)
            initializer.covariance = best_covariance
            return model, pd.DataFrame(history), initializer
        """
    ),
    code(
        r"""
        training_start = time.perf_counter()
        trained_models = {}
        trained_initializers = {}
        history_frames = []

        training_specs = [
            ("NetLinear", NetLinear, 1e-3),
            ("NetSimple", NetSimple, 2e-3),
            ("NetPower", NetPower, 2e-3),
        ]

        for network_name, model_class, learning_rate in training_specs:
            model, history, initializer = train_network(
                network_name, model_class, learning_rate
            )
            trained_models[network_name] = model
            trained_initializers[network_name] = initializer
            history_frames.append(history)
            best_loss = history["validation_loss"].min()
            print(
                f"{network_name:9s} complete | best validation loss: "
                f"{best_loss:.4f}"
            )

        loss_history = pd.concat(history_frames, ignore_index=True)
        elapsed_seconds = time.perf_counter() - training_start
        print(f"Total CPU training time: {elapsed_seconds:.1f} seconds")
        """
    ),
    code(
        r"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
        network_colors = {
            "NetLinear": COLORS["navy"],
            "NetSimple": COLORS["orange"],
            "NetPower": COLORS["green"],
        }

        for network, frame in loss_history.groupby("network", sort=False):
            color = network_colors[network]
            axes[0].plot(
                frame["epoch"],
                frame["train_loss"],
                lw=2.2,
                color=color,
                label=network,
            )
            axes[1].plot(
                frame["epoch"],
                frame["validation_loss"],
                lw=2.2,
                color=color,
                label=network,
            )

        for axis in axes:
            axis.axhline(0, color=COLORS["gray"], lw=1, ls=":")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Scaled negative objective (lower is better)")
            axis.legend()
        axes[0].set_title("Training loss")
        axes[1].set_title("Out-of-sample validation loss")
        fig.suptitle(
            "Task 3 - Appendix C.2 network comparison",
            fontsize=16,
            y=1.02,
        )
        fig.tight_layout()
        plt.show()

        best_validation = (
            loss_history.loc[
                loss_history.groupby("network")[
                    "validation_loss"
                ].idxmin(),
                ["network", "epoch", "validation_loss", "learning_rate"],
            ]
            .sort_values("validation_loss")
            .reset_index(drop=True)
        )
        best_validation
        """
    ),
    markdown(
        r"""
        ## Final conclusions

        - **Task 1:** AFS improves on OW in the held-out price-response error and produces a less dispersed impact distribution, but this one-day sample selects an exponent closer to linear than to the metaorder square-root benchmark. Both models have weak out-of-sample explanatory power, so the conclusion is deliberately modest.
        - **Task 2:** Theorem 4.2, Equation (4.4), and Corollary 5.3 are implemented directly. The Section 6.2 panels reproduce the reported red-point Sharpes and show genuine parameter sensitivities, while retaining a clear diagnostic for the information that cannot be uniquely recovered from the PDF.
        - **Task 3:** The Appendix C.2 recursion and all three architectures are implemented with ergodic initialization and backpropagation through time. Under the fixed reduced-compute experiment, `NetPower` reaches the best validation objective by a narrow margin, consistent with the paper's qualitative architecture comparison.

        ### What would be required for a production replication?

        1. Multiple trading days and a richer causal response estimator for Task 1.
        2. The authors' exact normalized risk budgets or source code for a pixel-level Figure 1 match.
        3. The full Appendix C.2 training budget and repeated random seeds for confidence intervals around neural-network performance.
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(
    json.dumps(notebook, indent=2, ensure_ascii=True), encoding="utf-8"
)
print(f"Wrote {NOTEBOOK_PATH}")
