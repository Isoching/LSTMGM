#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wind_to_emethanol_stochastic.py

Scenario generation + two-stage stochastic optimization (Pyomo) for a wind-coupled e-methanol
production chain (simplified). It reads the preprocessed CSV created by
`prep_wind_price_opsd.py` and builds a day-ahead plan (first stage) plus
scenario-wise real-time recourse (second stage). The objective is to minimize
expected operating cost with penalties for curtailment, plan deviations, and
production shortfall. Optional CVaR on shortfall is supported.

USAGE EXAMPLE
-------------
python wind_to_emethanol_stochastic.py \
  --csv wind_price_GB_2023.csv \
  --date 2023-01-15 \
  --horizon_hours 24 \
  --step_min 15 \
  --n_scen 20 \
  --seed 42 \
  --capacity_elec_mw 50 \
  --elec_pmin_frac 0.3 \
  --elec_ramp_mw_per_step 5 \
  --battery_power_mw 10 \
  --battery_energy_mwh 20 \
  --eta_c 0.95 --eta_d 0.95 \
  --price_sell_factor 0.9 \
  --c_curtail 5 \
  --c_dev 2 \
  --c_short 200 \
  --prod_target_tpd 240 \
  --k_meoh_kg_per_mwh 160 \
  --cvar_beta 0.9 --cvar_lambda 0.0 \
  --solver gurobi

DEPENDENCIES
------------
pip install pandas numpy pyomo tqdm

SOLVERS
-------
- Gurobi (recommended if available): --solver gurobi
- CBC/GLPK (works for the MILP in this template): --solver cbc / --solver glpk
"""

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# Pyomo
from pyomo.environ import (
    ConcreteModel, Set, Param, Var, NonNegativeReals, Reals, Binary,
    Constraint, Objective, minimize, value, SolverFactory
)
from pyomo.environ import summation
from pyomo.environ import ConstraintList

# -----------------------------
# Utilities
# -----------------------------

def load_window(csv_path: str, date_str: str, horizon_hours: int, step_min: int) -> pd.DataFrame:
    """Load a contiguous time window (UTC) from the preprocessed CSV.

    The CSV must contain: timestamp_utc, wind_MW, wind_pu, [price_EUR_MWh]
    """
    df = pd.read_csv(csv_path, parse_dates=['timestamp_utc'])
    df = df.set_index('timestamp_utc').sort_index()

    step = f"{step_min}min"
    # Align to step boundaries
    df = df.resample(step).interpolate(method='time').ffill().bfill()

    start = pd.to_datetime(date_str, utc=True)
    end = start + pd.Timedelta(hours=horizon_hours) - pd.Timedelta(minutes=step_min)
    window = df.loc[(df.index >= start) & (df.index <= end)].copy()

    if window.empty:
        raise RuntimeError("Selected window is empty. Check date/horizon matches your CSV range.")

    # If price is missing, create a flat price to keep the model runnable
    if 'price_EUR_MWh' not in window.columns:
        window['price_EUR_MWh'] = 50.0  # flat 50 EUR/MWh

    return window[['wind_MW', 'wind_pu', 'price_EUR_MWh']].copy()


def make_scenarios(window: pd.DataFrame, n_scen: int, seed: int) -> Dict[int, pd.DataFrame]:
    """Generate wind scenarios from the base window via residual bootstrapping.
    A simple and fast approach suitable for initial studies:
    - Estimate a smooth trend by moving-average on wind_pu
    - Compute residuals and bootstrap them with light temporal smoothing
    - Recompose per-unit profiles and scale by base wind_MW
    """
    rng = np.random.default_rng(seed)
    df = window.copy()
    T = len(df)

    # Smooth trend on per-unit
    trend = df['wind_pu'].rolling(window=4, min_periods=1, center=True).mean().values
    resid = df['wind_pu'].values - trend
    resid = resid - np.nanmean(resid)
    resid = np.nan_to_num(resid, nan=0.0)

    # Residual pool
    pool = resid.copy()

    scenarios = {}
    for k in range(n_scen):
        boot = rng.choice(pool, size=T, replace=True)
        # light smoothing of bootstrapped residuals
        for t in range(1, T):
            boot[t] = 0.6*boot[t] + 0.4*boot[t-1]
        pu = np.clip(trend + boot, 0.0, 1.2)
        scen_wind = np.clip(pu * window['wind_MW'].max(), 0.0, None)  # scale by max in window
        scenarios[k] = pd.DataFrame({
            'wind_MW': scen_wind.values,
            'price_EUR_MWh': window['price_EUR_MWh'].values  # keep price deterministic by default
        }, index=window.index)
    return scenarios


@dataclass
class Params:
    T: int
    scen: Dict[int, pd.DataFrame]
    price_sell_factor: float
    c_curtail: float
    c_dev: float
    c_short: float
    k_meoh_kg_per_mwh: float
    prod_target_kg: float
    capacity_elec_mw: float
    elec_pmin_mw: float
    elec_ramp_mw_per_step: float
    battery_power_mw: float
    battery_energy_mwh: float
    eta_c: float
    eta_d: float
    step_h: float
    cvar_beta: float
    cvar_lambda: float


def build_model(p: Params):
    """Build two-stage MILP in extensive form.

    FIRST STAGE (scenario-independent):
      - y[t] ∈ {0,1}: electrolyser on/off
      - plan[t] ≥ 0: day-ahead baseline power (MW)

    SECOND STAGE (per scenario ω and time t):
      - p_elec[ω,t] (MW), charge/discharge (MW), SoC (MWh)
      - grid_in/out (MW), curtail (MW)
      - dev_pos/dev_neg (MW): deviation from plan
      - short[ω] (kg): production shortfall vs target (total-day)
      - Optional CVaR aux: z (scalar), xi[ω] ≥ short[ω] - z

    Objective:
      Min Expected[ Energy cost - sell revenue + c_curtail*curtail
                     + c_dev*(|deviation|) + c_short*short ]
          + cvar_lambda * [ z + 1/((1-beta)*|Ω|) * Σ xi[ω] ]

    Constraints:
      - Power balance each (ω,t)
      - Battery SoC dynamics and bounds
      - Electrolyser bounds & ramping & link to on/off
      - Deviation definition
      - Production aggregation and shortfall
      - CVaR epigraph if enabled
    """
    m = ConcreteModel()

    # Sets
    m.T = Set(initialize=range(p.T), ordered=True)
    m.O = Set(initialize=list(p.scen.keys()), ordered=True)

    # Params per time/scenario
    wind = {(w, t): float(p.scen[w]['wind_MW'].iloc[t]) for w in p.scen for t in range(p.T)}
    price = {t: float(p.scen[0]['price_EUR_MWh'].iloc[t]) for t in range(p.T)}  # deterministic
    price_sell = {t: p.price_sell_factor * price[t] for t in range(p.T)}

    m.wind = Param(m.O, m.T, initialize=wind, within=Reals, mutable=False)
    m.price = Param(m.T, initialize=price, within=Reals, mutable=False)
    m.price_sell = Param(m.T, initialize=price_sell, within=Reals, mutable=False)

    # First-stage variables
    m.y = Var(m.T, domain=Binary)        # on/off
    m.plan = Var(m.T, domain=NonNegativeReals, bounds=(0, p.capacity_elec_mw))

    # Second-stage variables
    m.p_elec = Var(m.O, m.T, domain=NonNegativeReals, bounds=(0, p.capacity_elec_mw))
    m.charge = Var(m.O, m.T, domain=NonNegativeReals, bounds=(0, p.battery_power_mw))
    m.discharge = Var(m.O, m.T, domain=NonNegativeReals, bounds=(0, p.battery_power_mw))
    m.soc = Var(m.O, m.T, domain=NonNegativeReals, bounds=(0, p.battery_energy_mwh))
    m.grid_in = Var(m.O, m.T, domain=NonNegativeReals)
    m.grid_out = Var(m.O, m.T, domain=NonNegativeReals)
    m.curtail = Var(m.O, m.T, domain=NonNegativeReals)

    # Deviation vars (absolute value via split)
    m.dev_pos = Var(m.O, m.T, domain=NonNegativeReals)
    m.dev_neg = Var(m.O, m.T, domain=NonNegativeReals)

    # Shortfall per scenario (total over horizon)
    m.short = Var(m.O, domain=NonNegativeReals)

    # Optional CVaR
    use_cvar = p.cvar_lambda > 1e-9
    if use_cvar:
        m.z = Var(domain=Reals)  # can be negative, model will pick appropriate level
        m.xi = Var(m.O, domain=NonNegativeReals)

    # -----------------------------
    # Constraints
    # -----------------------------

    # Power balance
    def power_bal_rule(m, w, t):
        return (
            m.wind[w, t] + m.grid_in[w, t]
            == m.p_elec[w, t] + m.charge[w, t] - m.discharge[w, t]
            + m.grid_out[w, t] + m.curtail[w, t]
        )
    m.power_bal = Constraint(m.O, m.T, rule=power_bal_rule)

    # Battery SoC dynamics
    def soc_rule(m, w, t):
        if t == 0:
            # start at half SoC to be neutral (can be changed)
            soc_prev = 0.5 * p.battery_energy_mwh
        else:
            soc_prev = m.soc[w, t-1]
        return m.soc[w, t] == soc_prev + (p.step_h * (p.eta_c * m.charge[w, t] - (1.0/p.eta_d) * m.discharge[w, t]))
    m.soc_dyn = Constraint(m.O, m.T, rule=soc_rule)

    # Electrolyser bounds linked to on/off and min power
    def elec_bound_rule1(m, w, t):
        return m.p_elec[w, t] >= p.elec_pmin_mw * m.y[t]
    def elec_bound_rule2(m, w, t):
        return m.p_elec[w, t] <= p.capacity_elec_mw * m.y[t]
    m.elec_lb = Constraint(m.O, m.T, rule=elec_bound_rule1)
    m.elec_ub = Constraint(m.O, m.T, rule=elec_bound_rule2)

    # Ramping (across time) for electrolyser
    m.ramp = ConstraintList()
    for w in p.scen:
        for t in range(1, p.T):
            m.ramp.add(m.p_elec[w, t] - m.p_elec[w, t-1] <= p.elec_ramp_mw_per_step)
            m.ramp.add(m.p_elec[w, t-1] - m.p_elec[w, t] <= p.elec_ramp_mw_per_step)

    # Deviation definition
    def dev_rule(m, w, t):
        return m.p_elec[w, t] - m.plan[t] == m.dev_pos[w, t] - m.dev_neg[w, t]
    m.dev_def = Constraint(m.O, m.T, rule=dev_rule)

    # Production aggregation and shortfall
    # Production per scenario = sum_t k * p_elec[w,t] * step_h  (kg)
    def short_rule(m, w):
        prod = sum(p.k_meoh_kg_per_mwh * m.p_elec[w, t] * p.step_h for t in m.T)
        return m.short[w] >= max(0.0, p.prod_target_kg) - prod
    m.short_con = Constraint(m.O, rule=short_rule)

    # CVaR constraints if enabled: xi[w] >= short[w] - z
    if use_cvar:
        def cvar_rule(m, w):
            return m.xi[w] >= m.short[w] - m.z
        m.cvar_con = Constraint(m.O, rule=cvar_rule)

    # -----------------------------
    # Objective
    # -----------------------------
    # Expected operating cost over scenarios
    def obj_rule(m):
        n = len(p.scen)
        scen_cost = 0.0
        for w in m.O:
            energy_cost = sum( m.price[t]*m.grid_in[w,t]*p.step_h - m.price_sell[t]*m.grid_out[w,t]*p.step_h for t in m.T )
            penalties = (
                p.c_curtail * sum(m.curtail[w, t]*p.step_h for t in m.T) +
                p.c_dev * sum((m.dev_pos[w, t] + m.dev_neg[w, t])*p.step_h for t in m.T) +
                p.c_short * m.short[w]
            )
            scen_cost += (energy_cost + penalties)
        expected_cost = scen_cost / float(n)

        if use_cvar:
            cvar_term = p.cvar_lambda * ( m.z + (1.0/((1.0 - p.cvar_beta)*float(n))) * sum(m.xi[w] for w in m.O) )
            return expected_cost + cvar_term
        else:
            return expected_cost

    m.obj = Objective(rule=obj_rule, sense=minimize)

    return m


def solve_model(m, solver_name: str):
    solver = SolverFactory(solver_name)
    if not solver.available(exception_flag=False):
        print(f"WARNING: solver '{solver_name}' not available. Trying 'glpk' as a fallback.", file=sys.stderr)
        solver = SolverFactory('glpk')
        if not solver.available(exception_flag=False):
            raise RuntimeError("No MILP solver available. Please install gurobi/cbc/glpk.")

    res = solver.solve(m, tee=False)
    return res


def collect_results(m: ConcreteModel, p: Params) -> Dict[str, pd.DataFrame]:
    """Collect key trajectories for post-processing and plotting."""
    idx = list(range(p.T))

    # First-stage
    plan = pd.Series([float(m.plan[t]()) for t in m.T], index=idx, name='plan_MW')
    onoff = pd.Series([int(round(float(m.y[t]()))) for t in m.T], index=idx, name='onoff')

    # Scenario-wise (collect scenario 0 as representative; user can loop over all)
    results = {'first_stage': pd.concat([plan, onoff], axis=1)}
    for w in m.O:
        df = pd.DataFrame({
            'p_elec_MW': [float(m.p_elec[w, t]()) for t in m.T],
            'grid_in_MW': [float(m.grid_in[w, t]()) for t in m.T],
            'grid_out_MW': [float(m.grid_out[w, t]()) for t in m.T],
            'charge_MW': [float(m.charge[w, t]()) for t in m.T],
            'discharge_MW': [float(m.discharge[w, t]()) for t in m.T],
            'soc_MWh': [float(m.soc[w, t]()) for t in m.T],
            'curtail_MW': [float(m.curtail[w, t]()) for t in m.T],
            'dev_abs_MW': [float(m.dev_pos[w, t]()+m.dev_neg[w, t]()) for t in m.T],
        }, index=idx)
        results[f'scenario_{w}'] = df

    # Expected cost value
    results['objective'] = pd.DataFrame({'obj_value': [float(value(m.obj))]})

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=str, required=True, help='CSV from prep_wind_price_opsd.py')
    ap.add_argument('--date', type=str, required=True, help='UTC start date, e.g. 2023-01-15')
    ap.add_argument('--horizon_hours', type=int, default=24)
    ap.add_argument('--step_min', type=int, default=15)
    ap.add_argument('--n_scen', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)

    # Plant + market parameters
    ap.add_argument('--capacity_elec_mw', type=float, default=50.0)
    ap.add_argument('--elec_pmin_frac', type=float, default=0.3)
    ap.add_argument('--elec_ramp_mw_per_step', type=float, default=5.0)
    ap.add_argument('--battery_power_mw', type=float, default=10.0)
    ap.add_argument('--battery_energy_mwh', type=float, default=20.0)
    ap.add_argument('--eta_c', type=float, default=0.95)
    ap.add_argument('--eta_d', type=float, default=0.95)
    ap.add_argument('--price_sell_factor', type=float, default=0.9)

    # Penalties & targets
    ap.add_argument('--c_curtail', type=float, default=5.0, help='EUR/MWh curtailed')
    ap.add_argument('--c_dev', type=float, default=2.0, help='EUR/MWh plan deviation absolute')
    ap.add_argument('--c_short', type=float, default=200.0, help='EUR/kg production shortfall')
    ap.add_argument('--prod_target_tpd', type=float, default=240.0, help='target tons per day')
    ap.add_argument('--k_meoh_kg_per_mwh', type=float, default=160.0, help='kg MeOH per MWh of p_elec')

    # CVaR
    ap.add_argument('--cvar_beta', type=float, default=0.9)
    ap.add_argument('--cvar_lambda', type=float, default=0.0, help='>0 to activate CVaR term')

    ap.add_argument('--solver', type=str, default='gurobi', help='gurobi/cbc/glpk')

    ap.add_argument('--out_prefix', type=str, default='run_output', help='prefix for CSV outputs')
    args = ap.parse_args()

    # Load window
    window = load_window(args.csv, args.date, args.horizon_hours, args.step_min)

    # Build scenarios
    scenarios = make_scenarios(window, n_scen=args.n_scen, seed=args.seed)

    # Time discretization
    step_h = args.step_min / 60.0
    T = int(args.horizon_hours / step_h + 1e-6)

    # Production target in kg
    prod_target_kg = max(0.0, args.prod_target_tpd) * 1000.0

    p = Params(
        T=T,
        scen=scenarios,
        price_sell_factor=args.price_sell_factor,
        c_curtail=args.c_curtail,
        c_dev=args.c_dev,
        c_short=args.c_short,
        k_meoh_kg_per_mwh=args.k_meoh_kg_per_mwh,
        prod_target_kg=prod_target_kg,
        capacity_elec_mw=args.capacity_elec_mw,
        elec_pmin_mw=args.capacity_elec_mw * args.elec_pmin_frac,
        elec_ramp_mw_per_step=args.elec_ramp_mw_per_step,
        battery_power_mw=args.battery_power_mw,
        battery_energy_mwh=args.battery_energy_mwh,
        eta_c=args.eta_c,
        eta_d=args.eta_d,
        step_h=step_h,
        cvar_beta=args.cvar_beta,
        cvar_lambda=args.cvar_lambda
    )

    # Build & solve model
    model = build_model(p)
    res = solve_model(model, args.solver)
    print(res.solver)

    # Collect results and save
    results = collect_results(model, p)

    # Save first-stage
    results['first_stage'].to_csv(f"{args.out_prefix}_first_stage.csv", index_label='t')

    # Save a few scenarios (to avoid too many files)
    keep = list(results.keys())
    for key in keep:
        if key.startswith('scenario_'):
            w = int(key.split('_')[-1])
            results[key].to_csv(f"{args.out_prefix}_{key}.csv", index_label='t')

    results['objective'].to_csv(f"{args.out_prefix}_objective.csv", index=False)

    print("✅ Optimization finished.")
    print(f"First-stage schedule -> {args.out_prefix}_first_stage.csv")
    print(f"Objective value      -> {args.out_prefix}_objective.csv")
    print("Per-scenario trajectories (subset) saved with prefix:", args.out_prefix)


if __name__ == '__main__':
    main()
