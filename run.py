import os

import matplotlib.pyplot as plt

from src.load import load_session
from src.clean import clean_laps
from src.pace import (add_fuel_correction, stint_slopes, compare_slopes, compare_window,
                      estimate_fuel_effect, window_remaining)
from src.traffic import add_traffic_gap
from src.plots import plot_pace, plot_degradation, plot_window_gap

# ---------- Parámetros ----------
YEAR = 2024
GP = "bahrein"
SESSION_TYPE = "R"
DRIVERS = ["ALO", "STR"]

FUEL_K = None                         # s/vuelta de efecto del combustible (supuesto)
TRAFFIC_S = 1.5                         # umbral de aire sucio (supuesto)
CLEAN_AIR = True                        # True: regresiones, ventana y figura 3 solo con aire limpio
WINDOW = (43, 57)                       # vueltas a comparar
WINDOW_COMPOUND = "HARD"
WINDOW_STINTS = {"ALO": 3, "STR": 3}    # stint de cada piloto dentro de la ventana
COMPARE = (("ALO", 2), ("STR", 2))      # stints cuya degradación se compara

a, b = DRIVERS

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

session = load_session(YEAR, GP, SESSION_TYPE)
label = f"{session.event['EventName']} {YEAR}"
slug = label.lower().replace(" ", "_")
print(f"Sesión cargada: {label}")

# --- Efecto por vuelta (combustible + evolución de pista), estimado con todo el pelotón ---
all_drivers = session.laps["Driver"].unique().tolist()
field = clean_laps(session, all_drivers)
field = add_traffic_gap(session.laps, field, threshold_s=TRAFFIC_S)
field = field[~field["DirtyAir"]]

est = estimate_fuel_effect(field)
print(f"\nk estimado: {est['k']:.4f} s/vuelta, IC95 ({est['k_ci'][0]:.4f}, {est['k_ci'][1]:.4f})")
print(f"  {est['n_drivers']} pilotos, {est['n_laps']} vueltas, {est['n_boot_ok']} remuestreos válidos")
print("  degradación media del pelotón por compuesto:",
      {c: round(v, 3) for c, v in est["deg_by_compound"].items()})

k_used = FUEL_K if FUEL_K is not None else est["k"]
print(f"k usado en el análisis: {k_used:.4f}")

# --- Análisis de los dos pilotos ---
laps = clean_laps(session, DRIVERS)
laps = add_traffic_gap(session.laps, laps, threshold_s=TRAFFIC_S)
laps = add_fuel_correction(laps, k=k_used)
used = laps[~laps["DirtyAir"]] if CLEAN_AIR else laps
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
a, b = DRIVERS
res = compare_window(used, WINDOW[0], WINDOW[1], compound=WINDOW_COMPOUND)
if not set(DRIVERS) <= set(res.index):
    raise SystemExit(f"Algún piloto no tiene vueltas válidas en la ventana {WINDOW}:\n{res}")

# la corrección lleva el neumático de b a la edad del de a, así que se usa la degradación de b
row = slopes[(slopes["Driver"] == b) & (slopes["Stint"] == WINDOW_STINTS[b])]
if row.empty:
    raise SystemExit(f"Falta el stint {WINDOW_STINTS[b]} de {b} en la tabla de degradación.")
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

# ---------- Gráficos ----------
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

print(f"\nGráficos guardados en '{OUT_DIR}/'")
plt.show()