import numpy as np
import pandas as pd

FUEL_EFFECT_S_PER_LAP = 0.055  # supuesto, ajustable (ver sensibilidad abajo)


def add_fuel_correction(laps, k=FUEL_EFFECT_S_PER_LAP):
    laps = laps.copy()
    # equivale a rodar siempre con el combustible de la salida
    laps["LapTimeFuelCorr"] = laps["LapTimeS"] + k * laps["LapNumber"]
    return laps


def stint_slopes(laps, col="LapTimeFuelCorr", x="TyreLife", min_laps=8):
    rows = []
    for (driver, stint), g in laps.groupby(["Driver", "Stint"]):
        g = g[g[col] < g[col].median() + 1.0]  # fuera vueltas muy lentas
        if len(g) < min_laps:
            continue
        slope, intercept = np.polyfit(g[x], g[col], 1)
        rows.append({
            "Driver": driver,
            "Stint": int(stint),
            "Compound": g["Compound"].iloc[0],
            "Laps": len(g),
            "Deg_s_per_lap": slope,
            "Base_s": intercept,
        })
    return pd.DataFrame(rows)
def compare_window(laps, lap_from, lap_to, compound="HARD"):
    w = laps[laps["LapNumber"].between(lap_from, lap_to) & (laps["Compound"] == compound)]
    # filtro por piloto, para no recortar de forma desigual a uno de los dos
    w = w[w["LapTimeS"] < w.groupby("Driver")["LapTimeS"].transform("median") + 1.0]
    return w.groupby("Driver").agg(
        laps=("LapTimeS", "size"),
        mean_time=("LapTimeS", "mean"),
        mean_tyre_age=("TyreLife", "mean"),
    )