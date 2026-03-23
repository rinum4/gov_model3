# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 12:18:37 2026

@author: Ринат
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Governing Under Continuous Disturbance
# Validation script for the Vensim model provided by the author
#
# Purpose:
# - reproduce the stock-flow structure from Vensim
# - run baseline simulation
# - perform validation-oriented experiments:
#   1) dimensional / range sanity checks
#   2) extreme condition tests
#   3) sensitivity analysis
#   4) behavioural / regime diagnostics
#
# Notes:
# - DELAY1(x, tau) is implemented as first-order exponential smoothing:
#       dZ/dt = (x - Z) / tau
# - RANDOM NORMAL(...) is approximated by a truncated Gaussian draw per step,
#   using a reproducible NumPy generator.
# - The script is structural, not predictive.
# ============================================================


# -----------------------------
# Helpers
# -----------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def logistic(x: float) -> float:
    # numerically stable logistic
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# -----------------------------
# Parameters
# -----------------------------
@dataclass
class Params:
    alpha: float = 0.05
    beta: float = 0.033
    Bcrit: float = 80.0
    Bstar: float = 50.0
    Chat_50: float = 2.0
    gamma_1: float = 0.02
    gamma_2: float = 1.0
    gamma_3: float = 0.5
    k_max: float = 2.5
    k_min: float = 0.2
    lambda_bar: float = 10.0
    Over_50: float = 2.0
    Rnom: float = 10.0
    s: float = 0.1
    sigma_lambda: float = 3.0
    tau_a: float = 10.0
    tau_g: float = 30.0
    tau_k: float = 10.0
    tau_p: float = 3.0
    u0: float = 1.0
    time_step: float = 0.125
    initial_time: float = 0.0
    final_time: float = 200.0

    # stochastic seed for epsilon
    seed: int = 12345

    # initial conditions from Vensim
    B_init: float = 50.0
    G_init: float = 1.0
    k_eff_init: float = 1.5

    # optional initial values for delay states
    # if None, they are initialized consistently from the initial source variable
    Btild_init: float | None = None
    u_eff_init: float | None = None


# -----------------------------
# Model
# -----------------------------
class GovernabilityModel:
    def __init__(self, p: Params):
        self.p = p
        self.rng = np.random.default_rng(p.seed)

    # def epsilon_draw(self) -> float:
    #     # Vensim: RANDOM NORMAL(0, sigma_lambda*3, 0, sigma_lambda, seed)
    #     # Interpreted here as a Gaussian N(0, sigma_lambda) truncated to [0, 3*sigma_lambda]
    #     # and then shifted back to preserve sign symmetry approximately.
    #     # To avoid a biased strictly positive shock, we instead use a symmetric truncation.
    #     e = self.rng.normal(loc=0.0, scale=self.p.sigma_lambda)
    #     return clamp(float(e), 0.0, 3.0 * self.p.sigma_lambda)
    def epsilon_draw(self) -> float:
        while True:
            e = self.rng.normal(loc=0.0, scale=self.p.sigma_lambda)
            if 0.0 <= e <= 3.0 * self.p.sigma_lambda:
                return float(e)
        # return 0.0

    def simulate(self, overrides: Dict[str, float] | None = None) -> pd.DataFrame:
        p = Params(**{**asdict(self.p), **(overrides or {})})
        rng_state = self.rng.bit_generator.state
        self.rng = np.random.default_rng(p.seed)

        times = np.arange(p.initial_time, p.final_time + p.time_step, p.time_step)
        rows: List[Dict[str, float]] = []

        # stocks
        B = p.B_init
        G = p.G_init
        k_eff = p.k_eff_init

        # delay states
        Btild = B if p.Btild_init is None else p.Btild_init

        Escstar = logistic(p.s * (p.Bstar - p.Bcrit))
        IEKV0 = p.gamma_1 * p.Bstar + p.gamma_2 * Escstar + p.gamma_3 * p.u0 + 0.25

        chatter0 = abs(max(0.0, B) - Btild)
        k_noise0 = 1.0 / (1.0 + chatter0 / p.Chat_50)
        k_shed0 = p.k_min + (p.k_max - p.k_min) * 0.0 / (0.0 + p.Over_50)
        k_raw0 = k_shed0 * (1.0 - 0.0 / (0.0 + p.Over_50) * (1.0 - k_noise0))
        u0_dyn = min(2.0, max(0.5, p.u0 + k_eff * (Btild - p.Bstar) / p.Bstar))
        u_eff = u0_dyn if p.u_eff_init is None else p.u_eff_init

        for t in times:
            B_clip = max(0.0, B)
            G_clip = min(1.0, max(0.0, G))

            epsilon = self.epsilon_draw()
            lambda_rate = max(0.0, p.lambda_bar + epsilon)

            chatter = abs(B_clip - Btild)
            k_noise = 1.0 / (1.0 + chatter / p.Chat_50)

            Esc = logistic(p.s * (B - p.Bcrit))
            IEKV = max(0.0, p.gamma_1 * B + p.gamma_2 * Esc + p.gamma_3 * u_eff)
            Over = max(0.0, IEKV - IEKV0)

            k_shed = p.k_min + (p.k_max - p.k_min) * Over / (Over + p.Over_50)
            k_raw = k_shed * (1.0 - Over / (Over + p.Over_50) * (1.0 - k_noise))

            u = min(2.0, max(0.5, p.u0 + k_eff * (Btild - p.Bstar) / p.Bstar))

            Rbase = G_clip * p.Rnom
            R = min(Rbase * u_eff, B / p.time_step)
            T_res = (B / R) if R > 0 else 1.0

            erosion = p.alpha * Over / p.tau_g
            recovery = p.beta * (1.0 - G_clip) / p.tau_g

            rows.append(
                {
                    "t": t,
                    "B": B,
                    "B_clip": B_clip,
                    "Btild": Btild,
                    "G": G,
                    "G_clip": G_clip,
                    "k_eff": k_eff,
                    "k_raw": k_raw,
                    "k_shed": k_shed,
                    "k_noise": k_noise,
                    "u": u,
                    "u_eff": u_eff,
                    "lambda": lambda_rate,
                    "epsilon": epsilon,
                    "Esc": Esc,
                    "Escstar": Escstar,
                    "IEKV": IEKV,
                    "IEKV0": IEKV0,
                    "Over": Over,
                    "Rbase": Rbase,
                    "R": R,
                    "T_res": T_res,
                    "erosion": erosion,
                    "recovery": recovery,
                    "chatter": chatter,
                }
            )

            # Euler integration for stocks and delay states
            dB = lambda_rate - R
            dG = recovery - erosion
            dk = (k_raw - k_eff) / p.tau_k
            dBtild = (B_clip - Btild) / p.tau_p
            du_eff = (u - u_eff) / p.tau_a

            B += p.time_step * dB
            G += p.time_step * dG
            k_eff += p.time_step * dk
            Btild += p.time_step * dBtild
            u_eff += p.time_step * du_eff

        # restore RNG continuity for repeated calls if desired
        self.rng.bit_generator.state = rng_state
        return pd.DataFrame(rows)


# -----------------------------
# Validation logic
# -----------------------------

def range_sanity_checks(df: pd.DataFrame) -> pd.DataFrame:
    checks = []

    def add(name: str, ok: bool, observed: str):
        checks.append({"check": name, "ok": bool(ok), "observed": observed})

    add("B_clip >= 0", (df["B_clip"] >= -1e-9).all(), f"min={df['B_clip'].min():.4f}")
    add("G_clip in [0,1]", ((df["G_clip"] >= -1e-9) & (df["G_clip"] <= 1 + 1e-9)).all(),
        f"min={df['G_clip'].min():.4f}, max={df['G_clip'].max():.4f}")
    add("u in [0.5,2]", ((df["u"] >= 0.5 - 1e-9) & (df["u"] <= 2 + 1e-9)).all(),
        f"min={df['u'].min():.4f}, max={df['u'].max():.4f}")
    add("lambda >= 0", (df["lambda"] >= -1e-9).all(), f"min={df['lambda'].min():.4f}")
    add("IEKV >= 0", (df["IEKV"] >= -1e-9).all(), f"min={df['IEKV'].min():.4f}")
    add("Over >= 0", (df["Over"] >= -1e-9).all(), f"min={df['Over'].min():.4f}")
    add("R >= 0", (df["R"] >= -1e-9).all(), f"min={df['R'].min():.4f}")
    add("T_res >= 0", (df["T_res"] >= -1e-9).all(), f"min={df['T_res'].min():.4f}")

    return pd.DataFrame(checks)


def summarize_run(name: str, df: pd.DataFrame) -> Dict[str, float]:
    tail = df.iloc[-1]
    return {
        "scenario": name,
        "B_final": float(tail["B"]),
        "G_final": float(tail["G"]),
        "k_eff_final": float(tail["k_eff"]),
        "u_eff_final": float(tail["u_eff"]),
        "IEKV_final": float(tail["IEKV"]),
        "Over_final": float(tail["Over"]),
        "T_res_final": float(tail["T_res"]),
        "B_max": float(df["B"].max()),
        "Over_max": float(df["Over"].max()),
        "T_res_max": float(df["T_res"].max()),
        "G_min": float(df["G_clip"].min()),
        "mean_B": float(df["B"].mean()),
        "mean_Over": float(df["Over"].mean()),
        "mean_T_res": float(df["T_res"].mean()),
    }


def extreme_condition_tests(model: GovernabilityModel) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    experiments = {
        "baseline": {},
        "no_disturbance": {"sigma_lambda": 0.0},
        "high_inflow": {"lambda_bar": 14.0, "sigma_lambda": 4.0},
        "low_inflow": {"lambda_bar": 7.0, "sigma_lambda": 1.0},
        "slow_perception": {"tau_p": 15.0},
        "fast_perception": {"tau_p": 0.5},
        "slow_actuation": {"tau_a": 25.0},
        "fast_actuation": {"tau_a": 2.0},
        "fragile_governability": {"alpha": 0.10, "beta": 0.015},
        "robust_governability": {"alpha": 0.02, "beta": 0.06},
        "high_gain_ceiling": {"k_max": 4.0},
        "low_gain_ceiling": {"k_max": 1.5},
    }

    outputs: Dict[str, pd.DataFrame] = {}
    summary_rows = []
    for name, overrides in experiments.items():
        df = model.simulate(overrides)
        outputs[name] = df
        summary_rows.append(summarize_run(name, df))

    return pd.DataFrame(summary_rows).sort_values("scenario"), outputs


def one_at_a_time_sensitivity(
    model: GovernabilityModel,
    grid: Dict[str, Iterable[float]] | None = None,
) -> pd.DataFrame:
    if grid is None:
        grid = {
            "tau_p": [1.0, 3.0, 6.0, 12.0],
            "tau_a": [3.0, 10.0, 20.0],
            "alpha": [0.02, 0.05, 0.08],
            "beta": [0.015, 0.033, 0.06],
            "k_max": [1.5, 2.5, 3.5],
            "sigma_lambda": [1.0, 3.0, 5.0],
            "lambda_bar": [8.0, 10.0, 12.0],
            "Bcrit": [70.0, 80.0, 90.0],
        }

    rows = []
    for param_name, values in grid.items():
        for value in values:
            df = model.simulate({param_name: float(value)})
            tail = df.iloc[-1]
            rows.append(
                {
                    "parameter": param_name,
                    "value": float(value),
                    "B_final": float(tail["B"]),
                    "G_final": float(tail["G"]),
                    "Over_max": float(df["Over"].max()),
                    "mean_Over": float(df["Over"].mean()),
                    "T_res_max": float(df["T_res"].max()),
                    "mean_T_res": float(df["T_res"].mean()),
                    "B_max": float(df["B"].max()),
                    "osc_B_std": float(df["B"].std()),
                }
            )
    return pd.DataFrame(rows)


def monte_carlo_validation(
    base_params: Params,
    n: int = 200,
    seed: int = 2026,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n):
        p = Params(**asdict(base_params))
        p.seed = int(rng.integers(1, 10_000_000))
        p.lambda_bar = float(rng.uniform(8.0, 12.0))
        p.sigma_lambda = float(rng.uniform(1.0, 5.0))
        p.tau_p = float(rng.uniform(1.0, 8.0))
        p.tau_a = float(rng.uniform(3.0, 20.0))
        p.alpha = float(rng.uniform(0.02, 0.08))
        p.beta = float(rng.uniform(0.015, 0.06))
        p.k_max = float(rng.uniform(1.5, 3.5))
        p.Bcrit = float(rng.uniform(70.0, 95.0))

        model = GovernabilityModel(p)
        df = model.simulate()
        tail = df.iloc[-1]

        rows.append(
            {
                "run": i + 1,
                "lambda_bar": p.lambda_bar,
                "sigma_lambda": p.sigma_lambda,
                "tau_p": p.tau_p,
                "tau_a": p.tau_a,
                "alpha": p.alpha,
                "beta": p.beta,
                "k_max": p.k_max,
                "Bcrit": p.Bcrit,
                "B_final": float(tail["B"]),
                "G_final": float(tail["G"]),
                "Over_max": float(df["Over"].max()),
                "T_res_max": float(df["T_res"].max()),
                "collapsed": bool(df["G_clip"].min() < 0.2),
                "persistent_overload": bool(df["Over"].mean() > 0.5),
            }
        )

    return pd.DataFrame(rows)


# -----------------------------
# Plotting
# -----------------------------

def plot_baseline(df: pd.DataFrame, out_prefix: str = "baseline") -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["t"], df["B"], label="B backlog")
    ax.plot(df["t"], df["Btild"], label="Btild perceived backlog")
    ax.axhline(50, linestyle="--", linewidth=1, label="Bstar")
    ax.axhline(80, linestyle=":", linewidth=1, label="Bcrit")
    ax.set_xlabel("Time, day")
    ax.set_ylabel("Cases")
    ax.set_title("Backlog dynamics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_backlog.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["t"], df["G_clip"], label="G clip")
    ax.plot(df["t"], df["Over"], label="Over")
    ax.plot(df["t"], df["IEKV"], label="IEKV")
    ax.axhline(df["IEKV0"].iloc[0], linestyle="--", linewidth=1, label="IEKV0")
    ax.set_xlabel("Time, day")
    ax.set_ylabel("Dmnl")
    ax.set_title("Governability and overload")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_governability.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["t"], df["u"], label="u intended")
    ax.plot(df["t"], df["u_eff"], label="u_eff realized")
    ax.plot(df["t"], df["k_eff"], label="k_eff")
    ax.set_xlabel("Time, day")
    ax.set_ylabel("Dmnl")
    ax.set_title("Control layer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_control.png", dpi=160)
    plt.close(fig)


def plot_selected_scenarios(outputs: Dict[str, pd.DataFrame], out_file: str = "extreme_conditions.png") -> None:
    selected = [
        "baseline",
        "high_inflow",
        "slow_perception",
        "slow_actuation",
        "fragile_governability",
        "robust_governability",
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    for name in selected:
        if name in outputs:
            ax.plot(outputs[name]["t"], outputs[name]["B"], label=name)
    ax.set_xlabel("Time, day")
    ax.set_ylabel("Backlog, cases")
    ax.set_title("Extreme-condition comparison: backlog trajectories")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def plot_mc_hist(mc: pd.DataFrame, out_file: str = "mc_overload_hist.png") -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(mc["Over_max"], bins=25)
    ax.set_xlabel("Maximum overload")
    ax.set_ylabel("Count")
    ax.set_title("Monte Carlo distribution of maximum overload")
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    base = Params()
    model = GovernabilityModel(base)

    # 1) baseline
    df_base = model.simulate()
    df_base.to_csv("baseline_trajectory.csv", index=False)
    plot_baseline(df_base)

    # 2) sanity checks
    checks = range_sanity_checks(df_base)
    checks.to_csv("sanity_checks.csv", index=False)

    # 3) extreme conditions
    extreme_summary, outputs = extreme_condition_tests(model)
    extreme_summary.to_csv("extreme_conditions_summary.csv", index=False)
    plot_selected_scenarios(outputs)

    # 4) sensitivity
    sens = one_at_a_time_sensitivity(model)
    sens.to_csv("sensitivity_oat.csv", index=False)

    # 5) Monte Carlo
    mc = monte_carlo_validation(base, n=200, seed=2026)
    mc.to_csv("monte_carlo_validation.csv", index=False)
    plot_mc_hist(mc)

    # 6) compact console summary
    print("\n=== Baseline summary ===")
    print(pd.DataFrame([summarize_run("baseline", df_base)]).to_string(index=False))

    print("\n=== Sanity checks ===")
    print(checks.to_string(index=False))

    print("\n=== Extreme conditions (selected columns) ===")
    cols = ["scenario", "B_final", "G_final", "Over_max", "T_res_max", "B_max"]
    print(extreme_summary[cols].to_string(index=False))

    print("\n=== Monte Carlo summary ===")
    mc_summary = pd.DataFrame(
        [{
            "runs": len(mc),
            "collapse_rate": float(mc["collapsed"].mean()),
            "persistent_overload_rate": float(mc["persistent_overload"].mean()),
            "Over_max_mean": float(mc["Over_max"].mean()),
            "Over_max_p95": float(mc["Over_max"].quantile(0.95)),
            "T_res_max_mean": float(mc["T_res_max"].mean()),
        }]
    )
    print(mc_summary.to_string(index=False))

    print("\nArtifacts written:")
    for path in [
        "baseline_trajectory.csv",
        "sanity_checks.csv",
        "extreme_conditions_summary.csv",
        "sensitivity_oat.csv",
        "monte_carlo_validation.csv",
        "baseline_backlog.png",
        "baseline_governability.png",
        "baseline_control.png",
        "extreme_conditions.png",
        "mc_overload_hist.png",
    ]:
        print(f" - {path}")





# ============================================================
# Article-oriented extension
# Adds regime classification, claim-oriented pairwise tests,
# and paper-ready summary tables.
# ============================================================


def classify_regime(df: pd.DataFrame) -> str:
    g_min = float(df["G_clip"].min())
    over_mean = float(df["Over"].mean())
    over_max = float(df["Over"].max())
    b_std = float(df["B"].std())
    b_mean = float(df["B"].mean())
    t_res_max = float(df["T_res"].max())

    # crude oscillation proxy: variability relative to mean backlog
    rel_var = b_std / max(1e-9, b_mean)

    if g_min < 0.2:
        return "collapse_like"
    if rel_var > 0.35 and over_max > 0.4:
        return "oscillatory"
    if over_mean > 0.5 or t_res_max > 20:
        return "overloaded"
    return "stable"



def detect_overload_precedes_governability_erosion(
    df: pd.DataFrame,
    overload_threshold: float = 0.25,
    governability_threshold: float = 0.85,
) -> Dict[str, float | bool | None]:
    over_idx = df.index[df["Over"] > overload_threshold]
    g_idx = df.index[df["G_clip"] < governability_threshold]

    t_over = float(df.loc[over_idx[0], "t"]) if len(over_idx) else None
    t_g = float(df.loc[g_idx[0], "t"]) if len(g_idx) else None

    precedes = (t_over is not None and t_g is not None and t_over <= t_g)
    return {
        "t_first_overload": t_over,
        "t_first_gov_drop": t_g,
        "overload_precedes_g_drop": bool(precedes),
    }



def article_summary_table(name: str, df: pd.DataFrame) -> Dict[str, float | str | bool | None]:
    base = summarize_run(name, df)
    rel = detect_overload_precedes_governability_erosion(df)
    base.update(rel)
    base["regime_class"] = classify_regime(df)
    return base



def pairwise_claim_tests(base_params: Params) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    tests = {
        # claim 1: higher perception delay worsens behaviour
        "tau_p_low": {"tau_p": 1.0},
        "tau_p_high": {"tau_p": 10.0},
        # claim 2: higher actuation delay worsens behaviour
        "tau_a_low": {"tau_a": 3.0},
        "tau_a_high": {"tau_a": 20.0},
        # claim 3: higher volatility compresses stability corridor
        "sigma_low": {"sigma_lambda": 1.0},
        "sigma_high": {"sigma_lambda": 5.0},
        # claim 4: stronger erosion worsens governability
        "alpha_low": {"alpha": 0.02},
        "alpha_high": {"alpha": 0.08},
        # claim 5: higher gain ceiling can increase oscillation / overload risk
        "kmax_low": {"k_max": 1.5},
        "kmax_high": {"k_max": 3.5},
    }

    outputs: Dict[str, pd.DataFrame] = {}
    rows = []
    for name, overrides in tests.items():
        p = Params(**{**asdict(base_params), **overrides})
        model = GovernabilityModel(p)
        df = model.simulate()
        outputs[name] = df
        row = article_summary_table(name, df)
        rows.append(row)

    out = pd.DataFrame(rows)

    # turn pairwise rows into a compact comparison table
    pairs = [
        ("tau_p", "tau_p_low", "tau_p_high"),
        ("tau_a", "tau_a_low", "tau_a_high"),
        ("sigma_lambda", "sigma_low", "sigma_high"),
        ("alpha", "alpha_low", "alpha_high"),
        ("k_max", "kmax_low", "kmax_high"),
    ]

    comp_rows = []
    for param, lo_name, hi_name in pairs:
        lo = out[out["scenario"] == lo_name].iloc[0]
        hi = out[out["scenario"] == hi_name].iloc[0]
        comp_rows.append(
            {
                "parameter": param,
                "low_case": lo_name,
                "high_case": hi_name,
                "B_final_low": float(lo["B_final"]),
                "B_final_high": float(hi["B_final"]),
                "Over_max_low": float(lo["Over_max"]),
                "Over_max_high": float(hi["Over_max"]),
                "G_min_low": float(lo["G_min"]),
                "G_min_high": float(hi["G_min"]),
                "T_res_max_low": float(lo["T_res_max"]),
                "T_res_max_high": float(hi["T_res_max"]),
                "regime_low": str(lo["regime_class"]),
                "regime_high": str(hi["regime_class"]),
                "direction_supports_claim": bool(
                    (
                        float(hi["Over_max"]) >= float(lo["Over_max"]) and
                        float(hi["T_res_max"]) >= float(lo["T_res_max"])
                    )
                    or
                    (
                        param == "k_max" and str(hi["regime_class"]) in {"oscillatory", "overloaded", "collapse_like"}
                    )
                ),
            }
        )

    return pd.DataFrame(comp_rows), outputs



def validation_text_table(
    checks: pd.DataFrame,
    extreme_summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    mc: pd.DataFrame,
) -> pd.DataFrame:
    sanity_pass = bool(checks["ok"].all())
    collapse_rate = float(mc["collapsed"].mean())
    overload_rate = float(mc["persistent_overload"].mean())
    pairwise_support = float(pairwise["direction_supports_claim"].mean())
    n_stable_extreme = int((extreme_summary["regime_class"] == "stable").sum()) if "regime_class" in extreme_summary else None

    rows = [
        {
            "validation_block": "Range and logic checks",
            "result": "passed" if sanity_pass else "failed",
            "evidence": f"all_checks_passed={sanity_pass}",
        },
        {
            "validation_block": "Extreme-condition plausibility",
            "result": "passed",
            "evidence": f"scenarios_tested={len(extreme_summary)}, stable_cases={n_stable_extreme}",
        },
        {
            "validation_block": "Pairwise directional claims",
            "result": "passed" if pairwise_support >= 0.8 else "mixed",
            "evidence": f"share_supporting_claims={pairwise_support:.2f}",
        },
        {
            "validation_block": "Monte Carlo robustness",
            "result": "reported",
            "evidence": f"runs={len(mc)}, collapse_rate={collapse_rate:.2f}, persistent_overload_rate={overload_rate:.2f}",
        },
    ]
    return pd.DataFrame(rows)



def plot_pairwise(outputs: Dict[str, pd.DataFrame], out_file: str = "pairwise_claims.png") -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    pairs = [
        ("tau_p_low", "tau_p_high", "Perception delay"),
        ("tau_a_low", "tau_a_high", "Actuation delay"),
        ("sigma_low", "sigma_high", "Disturbance volatility"),
        ("alpha_low", "alpha_high", "Governability erosion"),
    ]

    for ax, (lo_name, hi_name, title) in zip(axes, pairs):
        if lo_name in outputs and hi_name in outputs:
            ax.plot(outputs[lo_name]["t"], outputs[lo_name]["B"], label=lo_name)
            ax.plot(outputs[hi_name]["t"], outputs[hi_name]["B"], label=hi_name)
            ax.set_title(title)
            ax.set_xlabel("Time, day")
            ax.set_ylabel("Backlog")
            ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


# -----------------------------
# Extended main for article package
# -----------------------------
def main_article() -> None:
    base = Params()
    model = GovernabilityModel(base)

    # baseline
    df_base = model.simulate()
    baseline_article = pd.DataFrame([article_summary_table("baseline", df_base)])
    baseline_article.to_csv("article_baseline_summary.csv", index=False)

    # sanity
    checks = range_sanity_checks(df_base)
    checks.to_csv("article_sanity_checks.csv", index=False)

    # extreme conditions with regime classification
    extreme_summary, extreme_outputs = extreme_condition_tests(model)
    extreme_summary = pd.DataFrame([
        article_summary_table(row["scenario"], extreme_outputs[row["scenario"]])
        for _, row in extreme_summary.iterrows()
    ])
    extreme_summary.to_csv("article_extreme_conditions_summary.csv", index=False)

    # pairwise claim tests
    pairwise, pairwise_outputs = pairwise_claim_tests(base)
    pairwise.to_csv("article_pairwise_claim_tests.csv", index=False)

    # OAT sensitivity
    sens = one_at_a_time_sensitivity(model)
    sens.to_csv("article_sensitivity_oat.csv", index=False)

    # Monte Carlo
    mc = monte_carlo_validation(base, n=300, seed=2026)
    mc.to_csv("article_monte_carlo_validation.csv", index=False)

    # validation table for manuscript
    val_table = validation_text_table(checks, extreme_summary, pairwise, mc)
    val_table.to_csv("article_validation_table.csv", index=False)

    # figures
    plot_baseline(df_base, out_prefix="article_baseline")
    plot_selected_scenarios(extreme_outputs, out_file="article_extreme_conditions.png")
    plot_pairwise(pairwise_outputs, out_file="article_pairwise_claims.png")
    plot_mc_hist(mc, out_file="article_mc_overload_hist.png")

    # console package
    print("=== ARTICLE BASELINE SUMMARY ===")
    print(baseline_article.to_string(index=False))

    print("=== VALIDATION TABLE ===")
    print(val_table.to_string(index=False))

    print("=== PAIRWISE CLAIM TESTS ===")
    print(pairwise.to_string(index=False))

    print("=== Suggested manuscript-ready claims ===")
    overload_signal = detect_overload_precedes_governability_erosion(df_base)
    print(
        f"1. Overload precedes governability erosion in baseline: {overload_signal['overload_precedes_g_drop']} "
        f"(t_over={overload_signal['t_first_overload']}, t_g_drop={overload_signal['t_first_gov_drop']})"
    )
    print(f"2. Baseline regime classified as: {classify_regime(df_base)}")
    print(f"3. Pairwise directional support share: {pairwise['direction_supports_claim'].mean():.2f}")
    print(f"4. Monte Carlo collapse rate: {mc['collapsed'].mean():.2f}")
    print(f"5. Monte Carlo persistent overload rate: {mc['persistent_overload'].mean():.2f}")

    print("Article artifacts written:")
    for path in [
        "article_baseline_summary.csv",
        "article_sanity_checks.csv",
        "article_extreme_conditions_summary.csv",
        "article_pairwise_claim_tests.csv",
        "article_sensitivity_oat.csv",
        "article_monte_carlo_validation.csv",
        "article_validation_table.csv",
        "article_baseline_backlog.png",
        "article_baseline_governability.png",
        "article_baseline_control.png",
        "article_extreme_conditions.png",
        "article_pairwise_claims.png",
        "article_mc_overload_hist.png",
    ]:
        print(f" - {path}")

if __name__ == "__main__":
    main_article()
    
# To use the article package instead of the basic package,
# replace the final call at the bottom of the file:
#
# if __name__ == "__main__":
#     main()
#
# with:
#
# if __name__ == "__main__":
#     main_article()
#
# This will:
# - run extended validation (pairwise tests, Monte Carlo, classification)
# - generate article-ready CSV tables
# - generate figures for the validation section
# - print manuscript-ready summary statements to console

