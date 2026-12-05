"""Delta de vuelta rápida por distancia, calibración a sectores oficiales y zonas de frenada."""
import os

import matplotlib.pyplot as plt

from config import YEAR, GP, DRIVERS, OUT_DIR, SHOW_PLOTS, session_label
from src.common.load import load_session
from src.qualy.delta import (compare_fastest, driving_style, sector_summary, calibrate_delta,
                             corner_distances_xy)
from src.qualy.telemetry_plots import plot_telemetry
from src.qualy.corners import corner_analysis, plot_corner_deltas
from src.qualy.interactive import plot_telemetry_interactive, fmt_laptime

# ---------- Parámetros de clasificación ----------
SESSION_TYPE = "Q"          # "Q": ritmo puro; "R": vueltas rápidas de carrera (no comparables)
PHASE = "auto"              # "auto", "Q1", "Q2", "Q3", o None para la mejor vuelta de toda la sesión
ALIGN = "distance"          # "distance" (velocidad integrada) o "xy" (posición; probado, menos preciso)
COMPARE_ALIGN = False       # imprime el error por sector de los dos métodos, para validar
SHOW_INTERACTIVE = False    # abre la figura interactiva en el navegador al terminar

os.makedirs(OUT_DIR, exist_ok=True)
a, b = DRIVERS

# ---------- Carga y vueltas ----------
session = load_session(YEAR, GP, SESSION_TYPE)
label, slug = session_label(session)
print(f"Sesión cargada: {label}")

delta, info = compare_fastest(session, a, b, phase=PHASE, align=ALIGN)
if info["align"] == "xy":
    print(f"Trazado de referencia: {info['length']:.0f} m, separación mediana a la referencia: "
          + ", ".join(f"{d} {v:.1f} m" for d, v in info["offset_median_m"].items()))

if COMPARE_ALIGN:
    print("\nValidación de la alineación (telemetría - oficial, por sector, sin calibrar):")
    for method in ("distance", "xy"):
        d_m, i_m = compare_fastest(session, a, b, phase=PHASE, align=method)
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

# ---------- Sectores y calibración ----------
sectors = info["sector_dist"]
if sectors is not None:
    print("Fin de S1 y S2 (m):", [round(x) for x in sectors],
          f"(discrepancia entre pilotos: {info['sector_gap_m']:.0f} m)")
    print(sector_summary(delta, info, a, b).round(3))     # validación, con el delta SIN calibrar

delta_raw_final = delta["Delta"].iloc[-1]
delta = calibrate_delta(delta, info)
print(f"Delta final: sin calibrar {delta_raw_final:.3f} s, calibrado {delta['Delta'].iloc[-1]:.3f} s, "
      f"tiempos de vuelta {info['lap_time_b'] - info['lap_time_a']:.3f} s")

# ---------- Zonas de frenada ----------
corners = session.get_circuit_info().corners
if info["align"] == "xy":
    corners = corners.assign(Distance=corner_distances_xy(corners, info["ref"]))
elif corners["Distance"].max() > 1.5 * info["length"]:
    corners = corners.assign(Distance=corners["Distance"] / 10)

table = corner_analysis(delta, a, b, corners)
print(f"\nAnálisis por zonas de frenada (delta = {b} - {a}, positivo = {b} pierde tiempo):")
print(table.round(3).to_string(index=False))
print(f"Suma de los segmentos: {table['delta_s'].sum():.3f} s (delta final {delta['Delta'].iloc[-1]:.3f} s)")

# ---------- Gráficos ----------
phase = info["phase"]
fig1 = plot_corner_deltas(table, a, b, title=f"{label}: tiempo por zona de frenada ({phase})")
fig1.savefig(f"{OUT_DIR}/{slug}_corners_{phase}.png", dpi=150, bbox_inches="tight")

title = (f"{label}: {a} {fmt_laptime(info['lap_time_a'])} vs {b} {fmt_laptime(info['lap_time_b'])} "
         f"({phase}), delta {info['lap_time_b'] - info['lap_time_a']:+.3f} s")
fig2 = plot_telemetry(delta, a, b, corners, sectors=sectors, title=title)
fig2.savefig(f"{OUT_DIR}/{slug}_telemetry_{phase}.png", dpi=150, bbox_inches="tight")

fig3 = plot_telemetry_interactive(delta, a, b, info, corners, sectors, title=f"{label}: vuelta rápida")
fig3.write_html(f"{OUT_DIR}/{slug}_telemetry_{phase}.html", include_plotlyjs="cdn")
if SHOW_INTERACTIVE:
    fig3.show()

print(f"\nGráficos guardados en '{OUT_DIR}/'")
if SHOW_PLOTS:
    plt.show()
