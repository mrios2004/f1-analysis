import os

import matplotlib.pyplot as plt

from src.load import load_session
from src.clean import clean_laps
from src.pace import add_fuel_correction, stint_slopes, compare_window
from src.plots import plot_pace, plot_degradation, plot_window_gap

# ---------- Parámetros ----------
YEAR = 2024
GP = "bahrein"            # FastF1 busca por nombre aproximado: comprueba lo que imprime abajo
SESSION_TYPE = "R"
DRIVERS = ["ALO", "STR"]

FUEL_K = 0.055          # s/vuelta de efecto del combustible (supuesto)
WINDOW = (43, 57)       # vueltas a comparar
WINDOW_COMPOUND = "HARD"
DEGS = (0.078, 0.085)   # degradación supuesta en la ventana (stints 3 de cada piloto)

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Carga y limpieza ----------
session = load_session(YEAR, GP, SESSION_TYPE)
event_name = session.event["EventName"]
label = f"{event_name} {YEAR}"
print(f"Sesión cargada: {label}")

laps = clean_laps(session, DRIVERS)
laps = add_fuel_correction(laps, k=FUEL_K)

print(laps[["Driver", "LapNumber", "Stint", "Compound", "TyreLife", "LapTimeS"]].head(20))

# ---------- Degradación por stint ----------
slopes = stint_slopes(laps)
print("\nDegradación por stint (corregida por combustible):")
print(slopes.round(3))

# ---------- Comparación en una ventana de vueltas ----------
res = compare_window(laps, WINDOW[0], WINDOW[1], compound=WINDOW_COMPOUND)
a, b = DRIVERS[0], DRIVERS[1]
raw_gap = res.loc[b, "mean_time"] - res.loc[a, "mean_time"]
age_gap = res.loc[b, "mean_tyre_age"] - res.loc[a, "mean_tyre_age"]

print(f"\nVentana vueltas {WINDOW[0]}-{WINDOW[1]}, {WINDOW_COMPOUND}:")
print(res.round(3))
print(f"Diferencia bruta ({b} - {a}): {raw_gap:.3f} s")
for deg in DEGS:
    explained = deg * age_gap
    print(f"Con degradación {deg}: explicada por edad {explained:.3f} s, resto {raw_gap - explained:.3f} s")

# ---------- Gráficos ----------
fig1 = plot_pace(laps, f"{label}: ritmo de carrera")
fig1.savefig(f"{OUT_DIR}/pace.png", dpi=150)

fig2 = plot_pace(laps, f"{label}: ritmo por edad de neumático", x="TyreLife")
fig2.savefig(f"{OUT_DIR}/pace_tyre_age.png", dpi=150)

fig3 = plot_degradation(laps, title=f"{label}: degradación por stint (corregida por combustible)")
fig3.savefig(f"{OUT_DIR}/degradation.png", dpi=150)

fig4 = plot_window_gap(
    res, degs=DEGS, a=a, b=b,
    title=f"{label}, vueltas {WINDOW[0]}-{WINDOW[1]}: {b} - {a}",
)
fig4.savefig(f"{OUT_DIR}/window_gap.png", dpi=150)

print(f"\nGráficos guardados en '{OUT_DIR}/'")
plt.show()