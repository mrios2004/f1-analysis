import os
import traceback

import matplotlib.pyplot as plt

from src.load import load_session
from src.clean import clean_laps
from src.pace import (add_fuel_correction, stint_slopes, compare_slopes, compare_window,
                      estimate_fuel_effect, window_remaining)
from src.traffic import add_traffic_gap
from src.plots import plot_pace, plot_degradation, plot_window_gap, plot_delta
from src.delta import (compare_fastest, driving_style, sector_summary, calibrate_delta, corner_distances_xy)
from src.telemetry_plots import plot_telemetry
from src.corners import corner_analysis, plot_corner_deltas
from src.interactive import plot_telemetry_interactive, fmt_laptime
# ---------- Parámetros ----------
YEAR = 2024
GP = "bahrein"
SESSION_TYPE = "R"
DRIVERS = ["ALO", "STR"]

FUEL_K = None                           # None: se estima con todo el pelotón; o pon un número fijo
TRAFFIC_S = 1.5                         # umbral de aire sucio en segundos (supuesto)
CLEAN_AIR = True                        # True: regresiones, ventana y figura de degradación solo con aire limpio
CHECK_K_ROBUSTNESS = False              # True: repite la estimación de k con solo duro y con todas las vueltas (más lento)

WINDOW = (43, 57)                       # vueltas a comparar
WINDOW_COMPOUND = "HARD"
WINDOW_STINTS = {"ALO": 3, "STR": 3}    # stint de cada piloto dentro de la ventana
COMPARE = (("ALO", 2), ("STR", 2))      # stints cuya degradación se compara

RUN_DELTA = True                        # delta de vuelta rápida por distancia
DELTA_SESSION = "Q"                     # "Q": ritmo puro; "R": vueltas rápidas de carrera (no comparables)
DELTA_PHASE = "auto"    # "auto", "Q1", "Q2", "Q3", o None para la mejor vuelta de toda la sesión
SHOW_INTERACTIVE = 0     # abre la figura interactiva en el navegador al terminar

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

a, b = DRIVERS

ALIGN = "distance"            # "xy" (posición) o "distance" (velocidad integrada, el método anterior)
COMPARE_ALIGN = False    # imprime el error por sector de los dos métodos, para validar

# ---------- Carga ----------
session = load_session(YEAR, GP, SESSION_TYPE)
label = f"{session.event['EventName']} {YEAR}"
slug = label.lower().replace(" ", "_")
print(f"Sesión cargada: {label}")

# ---------- Efecto por vuelta (combustible + evolución de pista), con todo el pelotón ----------
all_drivers = session.laps["Driver"].unique().tolist()
field_all = add_traffic_gap(session.laps, clean_laps(session, all_drivers), threshold_s=TRAFFIC_S)
field = field_all[~field_all["DirtyAir"]]

est = estimate_fuel_effect(field)
print(f"\nk estimado: {est['k']:.4f} s/vuelta, IC95 ({est['k_ci'][0]:.4f}, {est['k_ci'][1]:.4f})")
print(f"  {est['n_drivers']} pilotos, {est['n_laps']} vueltas, {est['n_boot_ok']} remuestreos válidos")
print("  degradación media del pelotón por compuesto:",
      {c: round(float(v), 3) for c, v in est["deg_by_compound"].items()})

if CHECK_K_ROBUSTNESS:
    est_hard = estimate_fuel_effect(field, compounds=("HARD",))
    print(f"  k solo con duro: {est_hard['k']:.4f}, IC95 ({est_hard['k_ci'][0]:.4f}, {est_hard['k_ci'][1]:.4f})")
    est_all = estimate_fuel_effect(field_all)
    print(f"  k con todas las vueltas: {est_all['k']:.4f}, IC95 ({est_all['k_ci'][0]:.4f}, {est_all['k_ci'][1]:.4f})")

k_used = FUEL_K if FUEL_K is not None else est["k"]
print(f"k usado en el análisis: {k_used:.4f}")

# ---------- Análisis de los dos pilotos ----------
laps = clean_laps(session, DRIVERS)
laps = add_traffic_gap(session.laps, laps, threshold_s=TRAFFIC_S)
laps = add_fuel_correction(laps, k=k_used)
used = laps[~laps["DirtyAir"]] if CLEAN_AIR else laps

print("\nVueltas marcadas como aire sucio:")
print(laps.groupby("Driver")["DirtyAir"].agg(con_trafico="sum", total="count"))

# ---------- Degradación por stint ----------
for clean in (False, True):
    print(f"\nDegradación por stint, solo aire limpio = {clean}:")
    print(stint_slopes(laps, clean_air_only=clean).round(3))

slopes = stint_slopes(laps, clean_air_only=CLEAN_AIR)

print("\nComparación de degradación entre stints:")
for clean in (False, True):
    try:
        print(f"  aire limpio = {clean}:", compare_slopes(laps, *COMPARE, clean_air_only=clean))
    except KeyError as e:
        print(f"  aire limpio = {clean}: no se puede comparar, falta el stint {e}")

# ---------- Comparación en una ventana de vueltas ----------
res = compare_window(used, WINDOW[0], WINDOW[1], compound=WINDOW_COMPOUND)
if not set(DRIVERS) <= set(res.index):
    raise SystemExit(f"Algún piloto no tiene vueltas válidas en la ventana {WINDOW}:\n{res}")

# la corrección lleva el neumático de b a la edad del de a, así que se usa la degradación de b
row = slopes[(slopes["Driver"] == b) & (slopes["Stint"] == WINDOW_STINTS[b])]
if row.empty:
    raise SystemExit(f"Falta el stint {WINDOW_STINTS[b]} de {b} en la tabla de degradación "
                     f"(menos de 8 vueltas válidas). Baja min_laps o pon CLEAN_AIR = False.")
row = row.iloc[0]
DEG = float(row["Deg_s_per_lap"])
DEG_CI = (float(row["CI95_low"]), float(row["CI95_high"]))

raw_gap = res.loc[b, "mean_time"] - res.loc[a, "mean_time"]
age_gap = res.loc[b, "mean_tyre_age"] - res.loc[a, "mean_tyre_age"]

print(f"\nVentana vueltas {WINDOW[0]}-{WINDOW[1]}, {WINDOW_COMPOUND}, aire limpio = {CLEAN_AIR}:")
print(res.round(3))
print(f"Degradación de {b} usada: {DEG:.3f} {tuple(round(c, 3) for c in DEG_CI)}")
print(f"Diferencia bruta ({b} - {a}): {raw_gap:.3f} s")
print(f"Explicada por edad: {DEG * age_gap:.3f} s, resto: {raw_gap - DEG * age_gap:.3f} s "
      f"(rango {raw_gap - DEG_CI[1] * age_gap:.3f} a {raw_gap - DEG_CI[0] * age_gap:.3f})")

print("\nSensibilidad del resto de la ventana al efecto por vuelta k:")
for name, k in (("k mínimo (IC95)", est["k_ci"][0]), ("k estimado", est["k"]),
                ("k supuesto antes", 0.055), ("k máximo (IC95)", est["k_ci"][1])):
    deg_k, rest_k = window_remaining(used, res, a, b, WINDOW_STINTS[b], k)
    print(f"  {name:<18} k={k:.3f} -> degradación de {b}: {deg_k:.3f} s/vuelta, resto: {rest_k:.3f} s")

# ---------- Gráficos de ritmo y degradación ----------
fig1 = plot_pace(laps, f"{label}: ritmo de carrera")
fig1.savefig(f"{OUT_DIR}/{slug}_pace.png", dpi=150, bbox_inches="tight")

fig2 = plot_pace(laps, f"{label}: ritmo por edad de neumático", x="TyreLife")
fig2.savefig(f"{OUT_DIR}/{slug}_pace_tyre_age.png", dpi=150, bbox_inches="tight")

suffix = " (solo aire limpio)" if CLEAN_AIR else ""
fig3 = plot_degradation(used, title=f"{label}: degradación por stint, corregida por combustible{suffix}")
fig3.savefig(f"{OUT_DIR}/{slug}_degradation.png", dpi=150, bbox_inches="tight")

fig4 = plot_window_gap(
    res, DEG, DEG_CI, a=a, b=b,
    title=f"{label}, vueltas {WINDOW[0]}-{WINDOW[1]}: {b} - {a}",
)
fig4.savefig(f"{OUT_DIR}/{slug}_window_gap.png", dpi=150, bbox_inches="tight")

# ---------- Delta de vuelta rápida por distancia ----------
if RUN_DELTA:
    try:
        dsession = load_session(YEAR, GP, DELTA_SESSION)
        delta, info = compare_fastest(dsession, a, b, phase=DELTA_PHASE, align=ALIGN)
        if info["align"] == "xy":
            print(f"Trazado de referencia: {info['length']:.0f} m, separación mediana a la referencia: "
                  + ", ".join(f"{d} {v:.1f} m" for d, v in info["offset_median_m"].items()))

        if COMPARE_ALIGN:
            print("\nValidación de la alineación (telemetría - oficial, por sector, sin calibrar):")
            for method in ("distance", "xy"):
                d_m, i_m = compare_fastest(dsession, a, b, phase=DELTA_PHASE, align=method)
                s = sector_summary(d_m, i_m, a, b)
                err = (s["delta_telemetria_s"] - s["delta_oficial_s"]).round(3).tolist()
                print(f"  {method:<9} error S1/S2/S3: {err}, delta final {d_m['Delta'].iloc[-1]:.3f} s "
                      f"(oficial {i_m['lap_time_b'] - i_m['lap_time_a']:.3f})")
        
        print(f"\nFase comparada: {info['phase']}"
              + (f"  [{info['phase_note']}]" if info["phase_note"] else ""))
        for drv in (a, b):
            lap = info["laps"][drv]
            w = lap.get_weather_data()
            print(f"{drv}: vuelta {int(lap['LapNumber'])}, {lap['LapTime'].total_seconds():.3f} s, "
                  f"neumático {info['tyres'][drv]}, "
                  f"inicio en el minuto {lap['LapStartTime'].total_seconds() / 60:.1f} de sesión")
            print(f"   clima: viento {w['WindSpeed']} m/s ({w['WindDirection']}°), "
                  f"aire {w['AirTemp']} °C, pista {w['TrackTemp']} °C")

        print(f"Diferencia de tiempos de vuelta ({b} - {a}): {info['lap_time_b'] - info['lap_time_a']:.3f} s")
        print(f"Delta final en la malla: {delta['Delta'].iloc[-1]:.3f} s")
        print(driving_style(delta, [a, b]).round(1))

        sectors = info["sector_dist"]
        if sectors is not None:
            print("Fin de S1 y S2 (m):", [round(x) for x in sectors],
                  f"(discrepancia entre pilotos: {info['sector_gap_m']:.0f} m)")
            print(sector_summary(delta, info, a, b).round(3))     # validación, con el delta SIN calibrar

        delta_raw_final = delta["Delta"].iloc[-1]
        delta = calibrate_delta(delta, info)
        print(f"Delta final: sin calibrar {delta_raw_final:.3f} s, calibrado {delta['Delta'].iloc[-1]:.3f} s, "
              f"tiempos de vuelta {info['lap_time_b'] - info['lap_time_a']:.3f} s")

        corners = dsession.get_circuit_info().corners
        if info["align"] == "xy":
            corners = corners.assign(Distance=corner_distances_xy(corners, info["ref"]))
        elif corners["Distance"].max() > 1.5 * info["length"]:
            corners = corners.assign(Distance=corners["Distance"] / 10)

        table = corner_analysis(delta, a, b, corners)
        print(f"\nAnálisis por zonas de frenada (delta = {b} - {a}, positivo = {b} pierde tiempo):")
        print(table.round(3).to_string(index=False))
        print(f"Suma de los segmentos: {table['delta_s'].sum():.3f} s (delta final {delta['Delta'].iloc[-1]:.3f} s)")

        fig6 = plot_corner_deltas(table, a, b, title=f"{label}: tiempo por zona de frenada ({info['phase']})")
        fig6.savefig(f"{OUT_DIR}/{slug}_corners_{info['phase']}.png", dpi=150, bbox_inches="tight")    

        title5 = (f"{label}: {a} {fmt_laptime(info['lap_time_a'])} vs {b} {fmt_laptime(info['lap_time_b'])} "
                  f"({info['phase']}), delta {info['lap_time_b'] - info['lap_time_a']:+.3f} s")

        fig5 = plot_telemetry(delta, a, b, corners, sectors=sectors, title=title5)
        fig5.savefig(f"{OUT_DIR}/{slug}_telemetry_{info['phase']}.png", dpi=150, bbox_inches="tight")

        fig5i = plot_telemetry_interactive(delta, a, b, info, corners, sectors, title=f"{label}: vuelta rápida")
        fig5i.write_html(f"{OUT_DIR}/{slug}_telemetry_{info['phase']}.html", include_plotlyjs="cdn")
        if SHOW_INTERACTIVE:
            fig5i.show()
    except Exception:
        print("\nNo se pudo calcular el delta por distancia:")
        traceback.print_exc()

print(f"\nGráficos guardados en '{OUT_DIR}/'")
plt.show()
