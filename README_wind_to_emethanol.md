# Wind-to-eMethanol: Scenario + Two-Stage Stochastic Optimization (Pyomo)

This folder contains a ready-to-run **Pyomo** template that connects to the preprocessed
OPSD CSV (created by `prep_wind_price_opsd.py`), generates wind scenarios, and solves a
two-stage stochastic dispatch for a wind-coupled electrochemical methanol chain.

## Files
- `wind_to_emethanol_stochastic.py` — scenario generation + two-stage MILP in extensive form.
- (You provide) `wind_price_XX_YYYY.csv` — your preprocessed input with columns:
  - `timestamp_utc`, `wind_MW`, `wind_pu`, `price_EUR_MWh`

## Quick Start
```bash
pip install pandas numpy pyomo tqdm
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
  --solver gurobi \
  --out_prefix demo_run
```

## Notes
- This is a **minimal** but **publishable** MILP:
  - First stage: day-ahead electrolyser on/off `y[t]` and baseline plan `plan[t]`.
  - Second stage: scenario-wise recourse for electrolyser power, battery, grid, curtailment,
    deviations from plan, and production shortfall. Optional CVaR on shortfall.
- Replace `k_meoh_kg_per_mwh` with your Aspen/agent model derived conversion factor.
- If you prefer a stricter model, add unit commitment minimum up/down-time or multi-unit splitting.
- If your solver is not available, the script falls back to `glpk`.

## Outputs
- `*_first_stage.csv` — planned power (MW) and on/off.
- `*_scenario_W.csv` — recourse trajectories for scenario `W`.
- `*_objective.csv` — optimal objective value.

Happy research!
