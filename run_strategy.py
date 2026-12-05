"""Strategy simulator: what if the stops had been made on other laps?"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from config import YEAR, GP, DRIVERS, OUT_DIR, SHOW_PLOTS, session_label
from src.common.load import load_session
from src.common.clean import clean_laps
from src.race.traffic import add_traffic_gap
from src.race.pace import estimate_fuel_effect
from src.strategy.simulator import (actual_strategy, fit_field, fit_driver, model_table,
                                    bootstrap_models, race_time, estimate_pit_loss, validate,
                                    shift_curves, stop_grid, best_strategies, apply_stops,
                                    describe, stops_of, _driver_fit_laps)
from src.strategy.plots import plot_shift_curves, plot_validation, plot_stop_grid

# ---------- Parámetros de estrategia ----------
SESSION_TYPE = "R"
TRAFFIC_S = 1.5          # umbral de aire sucio (s), igual que en run_race.py
FUEL_K = None            # None: se estima con todo el pelotón
PIT_LOSS = None          # None: se estima con las paradas del pelotón; o pon segundos fijos
MAX_SHIFT = 8            # cuántas vueltas se adelanta/retrasa cada parada
MIN_STINT = 5            # stint mínimo permitido (vueltas)
MAX_EXTRAP = 5           # vueltas máximas más allá de la edad de neumático vista en los datos
N_BOOT = 500             # remuestreos para los intervalos
PIT_LOSS_SENS = 2.0      # ± segundos para la sensibilidad a la pérdida en boxes
SEARCH_COMPOUNDS = None  # None: solo los compuestos que usó cada piloto; o p. ej. ["SOFT", "MEDIUM", "HARD"]

os.makedirs(OUT_DIR, exist_ok=True)
a, b = DRIVERS
pd.set_option("display.width", 160)

# ---------- Carga ----------
session = load_session(YEAR, GP, SESSION_TYPE)
label, slug = session_label(session)
print(f"Sesión cargada: {label}")
all_laps = session.laps

# ---------- Efecto por vuelta y modelo del pelotón ----------
all_drivers = all_laps["Driver"].unique().tolist()
field_all = add_traffic_gap(all_laps, clean_laps(session, all_drivers), threshold_s=TRAFFIC_S)
field = field_all[~field_all["DirtyAir"]]
est = estimate_fuel_effect(field)
k = FUEL_K if FUEL_K is not None else est["k"]
print(f"\nk usado: {k:.4f} s/vuelta (IC95 {est['k_ci'][0]:.4f}-{est['k_ci'][1]:.4f})")

field_model = fit_field(field, k)
print(f"Modelo del pelotón ({field_model['n_laps']} vueltas, {field_model['n_drivers']} pilotos):")
print(pd.DataFrame({"offset_vs_" + field_model["ref"]: field_model["offset"],
                    "deg_s_per_lap": field_model["deg"],
                    "max_age": field_model["max_age"]}).round(3))

# ---------- Pérdida en boxes ----------
stops_field = estimate_pit_loss(all_laps)
if PIT_LOSS is None:
    if stops_field.empty:
        raise SystemExit("No hay paradas válidas para estimar la pérdida en boxes; pon PIT_LOSS a mano.")
    pit_loss = float(stops_field["Loss_s"].median())
    q1, q3 = stops_field["Loss_s"].quantile([0.25, 0.75])
    print(f"\nPérdida en boxes estimada: {pit_loss:.1f} s (mediana de {len(stops_field)} paradas, "
          f"IQR {q1:.1f}-{q3:.1f})")
else:
    pit_loss = PIT_LOSS
    print(f"\nPérdida en boxes fijada: {pit_loss:.1f} s")
print(stops_field[stops_field["Driver"].isin(DRIVERS)].round(2).to_string(index=False))

# ---------- Modelo, validación y escenarios por piloto ----------
strategies, models, boots, val_tables, curves, bests = {}, {}, {}, {}, {}, {}
for drv in DRIVERS:
    drv_laps = add_traffic_gap(all_laps, clean_laps(session, [drv]), threshold_s=TRAFFIC_S)
    strat = actual_strategy(all_laps, drv)
    model = fit_driver(drv_laps, k, field_model)
    boot = bootstrap_models(drv_laps, k, field_model, n_boot=N_BOOT)
    strategies[drv], models[drv], boots[drv] = strat, model, boot

    print(f"\n========== {drv} ==========")
    print(f"Estrategia real: {describe(strat)}  (paradas en las vueltas {stops_of(strat)})")
    print("Modelo por compuesto (base = tiempo corregido con neumático de edad 0):")
    print(model_table(model).round(3))

    table, summ = validate(strat, model, k, all_laps, fit_laps=_driver_fit_laps(drv_laps, k))
    val_tables[drv] = table
    print(f"Validación: RMSE en vueltas ajustadas {summ['rmse_fit_s']:.3f} s ({summ['n_fit']} vueltas); "
          f"residuo medio en vueltas verdes no ajustadas {summ['mean_resid_not_fitted_s']:+.3f} s "
          f"({summ['n_not_fitted']} vueltas, sobre todo aire sucio)")
    print(f"  residuo medio por stint: {summ['mean_resid_by_stint']}")
    if summ["n_not_green"]:
        print(f"  ojo: {summ['n_not_green']} vueltas no verdes; el modelo supone carrera sin neutralizaciones")

    curves[drv] = shift_curves(strat, [model] + boot, k, pit_loss, MAX_SHIFT, MIN_STINT)
    print(f"\nMover una parada (delta vs lo real, negativo = más rápido; IC95 bootstrap):")
    for stop, g in curves[drv].groupby("Stop"):
        best = g.loc[g["Delta_s"].idxmin()]
        if best["Shift"] == 0:
            print(f"  parada {stop}: la vuelta real ({int(best['StopLap'])}) ya es la mejor del modelo "
                  f"en ±{MAX_SHIFT} vueltas")
            continue
        print(f"  parada {stop}: mejor en la vuelta {int(best['StopLap'])} ({int(best['Shift']):+d}), "
              f"{best['Delta_s']:+.2f} s [{best['CI_low']:+.2f}, {best['CI_high']:+.2f}]"
              + (f", extrapola {int(best['Extrapolated_laps'])} vueltas" if best["Extrapolated_laps"] > 0 else ""))

    bests[drv] = best_strategies(strat, [model] + boot, k, pit_loss, compounds=SEARCH_COMPOUNDS,
                                 min_stint=MIN_STINT, max_extrap=MAX_EXTRAP)
    print(f"\nMejores estrategias (neumático de salida como en carrera, stints nuevos con neumático nuevo, "
          f"máximo {MAX_EXTRAP} vueltas de extrapolación):")
    print(bests[drv].drop(columns="_strategy").round(2).to_string(index=False))
    for ns in (1, 2):
        if ns not in set(bests[drv]["Stops"]):
            print(f"  {ns} parada(s): ninguna estrategia posible sin extrapolar más de {MAX_EXTRAP} vueltas")

# ---------- Comparación entre compañeros ----------
print("\n========== Compañeros ==========")
for x, y in ((b, a), (a, b)):
    swapped = apply_stops(strategies[x], strategies[y])
    ms = [models[x]] + boots[x]
    deltas = [race_time(swapped, m, k, pit_loss) - race_time(strategies[x], m, k, pit_loss) for m in ms]
    lo, hi = pd.Series(deltas[1:]).quantile([0.025, 0.975])
    print(f"{x} con las paradas de {y} ({describe(swapped)}): {deltas[0]:+.2f} s [{lo:+.2f}, {hi:+.2f}]")

# ---------- Sensibilidad ----------
print("\nSensibilidad de la mejor estrategia frente a la real (delta en s):")
rows = []
for drv in DRIVERS:
    strat = strategies[drv]
    for name, kk, pl in (("base", k, pit_loss),
                         ("k mínimo", est["k_ci"][0], pit_loss), ("k máximo", est["k_ci"][1], pit_loss),
                         (f"boxes -{PIT_LOSS_SENS:.0f} s", k, pit_loss - PIT_LOSS_SENS),
                         (f"boxes +{PIT_LOSS_SENS:.0f} s", k, pit_loss + PIT_LOSS_SENS)):
        drv_laps = add_traffic_gap(all_laps, clean_laps(session, [drv]), threshold_s=TRAFFIC_S)
        m = fit_driver(drv_laps, kk, fit_field(field, kk)) if kk != k else models[drv]
        bs = best_strategies(strat, [m], kk, pl, compounds=SEARCH_COMPOUNDS, min_stint=MIN_STINT,
                             max_extrap=MAX_EXTRAP, top=1)
        for _, r in bs.iterrows():
            rows.append({"Driver": drv, "Case": name, "Stops": r["Stops"], "Best": r["Strategy"],
                         "Delta_s": round(r["Delta_s"], 2)})
print(pd.DataFrame(rows).to_string(index=False))

# ---------- Gráficos ----------
fig1 = plot_validation(val_tables, title=f"{label}: model vs actual lap times (raced strategy)")
fig1.savefig(f"{OUT_DIR}/{slug}_strategy_validation.png", dpi=150, bbox_inches="tight")

fig2 = plot_shift_curves(curves, max_extrap=MAX_EXTRAP,
                         title=f"{label}: moving one stop, pit loss {pit_loss:.1f} s (band: 95% bootstrap)")
fig2.savefig(f"{OUT_DIR}/{slug}_strategy_shift.png", dpi=150, bbox_inches="tight")

for drv in DRIVERS:
    strat = strategies[drv]
    if len(strat["stints"]) != 3:
        continue
    grid = stop_grid(strat, models[drv], k, pit_loss, MIN_STINT, max_extrap=MAX_EXTRAP)
    best = grid.stack().idxmin()
    fig = plot_stop_grid(grid, stops_of(strat), best_stops=best,
                         title=f"{label}, {drv}: two stops, raced compounds")
    fig.savefig(f"{OUT_DIR}/{slug}_strategy_grid_{drv}.png", dpi=150, bbox_inches="tight")

print(f"\nGráficos guardados en '{OUT_DIR}/'")
if SHOW_PLOTS:
    plt.show()
