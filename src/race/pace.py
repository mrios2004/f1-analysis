import numpy as np
import pandas as pd

FUEL_EFFECT_S_PER_LAP = 0.055  # supuesto, ajustable (ver sensibilidad abajo)
RNG_SEED = 42

def add_fuel_correction(laps, k=FUEL_EFFECT_S_PER_LAP):
    laps = laps.copy()
    # equivale a rodar siempre con el combustible de la salida
    laps["LapTimeFuelCorr"] = laps["LapTimeS"] + k * laps["LapNumber"]
    return laps


def iter_stints(laps, col="LapTimeFuelCorr", min_laps=8, clean_air_only=False):
    """Devuelve (piloto, stint, vueltas) con el mismo filtro que antes."""
    if clean_air_only and "DirtyAir" in laps:
        laps = laps[~laps["DirtyAir"]]
    for (driver, stint), g in laps.groupby(["Driver", "Stint"]):
        g = g[g[col] < g[col].median() + 1.0]
        if len(g) >= min_laps:
            yield driver, int(stint), g


def _bootstrap_slopes(g, x, col, n_boot, rng):
    xs, ys = g[x].to_numpy(), g[col].to_numpy()
    n = len(g)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.ptp(xs[idx]) == 0:        # muestra degenerada
            continue
        out.append(np.polyfit(xs[idx], ys[idx], 1)[0])
    return np.array(out)


def stint_slopes(laps, col="LapTimeFuelCorr", x="TyreLife", min_laps=8,
                 clean_air_only=False, n_boot=2000):
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for driver, stint, g in iter_stints(laps, col, min_laps, clean_air_only):
        slope, intercept = np.polyfit(g[x], g[col], 1)
        boot = _bootstrap_slopes(g, x, col, n_boot, rng)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({
            "Driver": driver, "Stint": stint,
            "Compound": g["Compound"].iloc[0], "Laps": len(g),
            "Deg_s_per_lap": slope, "CI95_low": lo, "CI95_high": hi,
            "R2": np.corrcoef(g[x], g[col])[0, 1] ** 2,
            "Base_s": intercept,
        })
    return pd.DataFrame(rows)


def compare_slopes(laps, a, b, col="LapTimeFuelCorr", x="TyreLife",
                   min_laps=8, clean_air_only=False, n_boot=5000):
    """Compara la degradación de dos stints. a y b son tuplas (piloto, stint)."""
    groups = {(d, s): g for d, s, g in iter_stints(laps, col, min_laps, clean_air_only)}
    ga, gb = groups[a], groups[b]
    rng = np.random.default_rng(RNG_SEED)
    sa = _bootstrap_slopes(ga, x, col, n_boot, rng)
    sb = _bootstrap_slopes(gb, x, col, n_boot, rng)
    m = min(len(sa), len(sb))
    diff = sb[:m] - sa[:m]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    slope_a = np.polyfit(ga[x], ga[col], 1)[0]
    slope_b = np.polyfit(gb[x], gb[col], 1)[0]
    return {
        "a": a, "b": b,
        "slope_a": round(slope_a, 3), "slope_b": round(slope_b, 3),
        "diff_b_minus_a": round(slope_b - slope_a, 3),
        "CI95_diff": (round(lo, 3), round(hi, 3)),
        "P(b>a)": round(float((diff > 0).mean()), 3),
    }
def compare_window(laps, lap_from, lap_to, compound="HARD"):
    w = laps[laps["LapNumber"].between(lap_from, lap_to) & (laps["Compound"] == compound)]
    # filtro por piloto, para no recortar de forma desigual a uno de los dos
    w = w[w["LapTimeS"] < w.groupby("Driver")["LapTimeS"].transform("median") + 1.0]
    return w.groupby("Driver").agg(
        laps=("LapTimeS", "size"),
        mean_time=("LapTimeS", "mean"),
        mean_tyre_age=("TyreLife", "mean"),
    )
def _fit_fuel(d):
    """MCO: tiempo = base(piloto, compuesto) + deg(compuesto)*edad + gamma*vuelta. k = -gamma."""
    groups = d["Driver"] + "|" + d["Compound"]
    G = pd.get_dummies(groups).to_numpy(dtype=float)
    comps = sorted(d["Compound"].unique())
    age = d["TyreLife"].to_numpy(float)
    T = np.column_stack([(d["Compound"] == c).to_numpy(float) * age for c in comps])
    L = d["LapNumber"].to_numpy(float)[:, None]
    X = np.hstack([G, T, L])
    coef, _, rank, _ = np.linalg.lstsq(X, d["LapTimeS"].to_numpy(float), rcond=None)
    return {
        "ok": rank == X.shape[1],
        "k": -coef[-1],
        "deg": dict(zip(comps, coef[G.shape[1]:-1])),
    }


def estimate_fuel_effect(laps, compounds=("SOFT", "MEDIUM", "HARD"),
                         min_laps_group=5, n_boot=1000, seed=RNG_SEED):
    """Estima k (s por vuelta) con todo el pelotón. IC95 por bootstrap sobre pilotos."""
    d = laps[laps["Compound"].isin(compounds)].copy()
    # fuera vueltas anómalas dentro de cada stint
    keep = d.groupby(["Driver", "Stint"])["LapTimeS"].transform(lambda s: s < s.median() + 1.5)
    d = d[keep]
    # fuera grupos piloto-compuesto con pocas vueltas
    size = d.groupby(["Driver", "Compound"])["LapNumber"].transform("size")
    d = d[size >= min_laps_group]

    main = _fit_fuel(d)
    if not main["ok"]:
        raise ValueError("El modelo no está identificado: faltan pilotos con varios stints "
                         "en el mismo compuesto.")

    by_driver = {drv: g for drv, g in d.groupby("Driver")}
    drivers = list(by_driver)
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_boot):
        pick = rng.choice(drivers, len(drivers), replace=True)
        parts = []
        for j, drv in enumerate(pick):
            part = by_driver[drv].copy()
            part["Driver"] = f"{drv}#{j}"       # duplicados cuentan como pilotos distintos
            parts.append(part)
        fit = _fit_fuel(pd.concat(parts))
        if fit["ok"]:
            ks.append(fit["k"])
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return {
        "k": main["k"], "k_ci": (lo, hi), "deg_by_compound": main["deg"],
        "n_drivers": len(drivers), "n_laps": len(d), "n_boot_ok": len(ks),
    }


def window_remaining(laps, res, a, b, stint_b, k, x="TyreLife"):
    """Resto de la diferencia en la ventana tras corregir la edad, para un k dado."""
    g = laps[(laps["Driver"] == b) & (laps["Stint"] == stint_b)].copy()
    g["T"] = g["LapTimeS"] + k * g["LapNumber"]
    g = g[g["T"] < g["T"].median() + 1.0]       # mismo filtro que stint_slopes
    deg = np.polyfit(g[x], g["T"], 1)[0]
    raw = res.loc[b, "mean_time"] - res.loc[a, "mean_time"]
    age_gap = res.loc[b, "mean_tyre_age"] - res.loc[a, "mean_tyre_age"]
    return deg, raw - deg * age_gap