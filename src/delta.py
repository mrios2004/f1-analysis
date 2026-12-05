import numpy as np
import pandas as pd

LINEAR_CHANNELS = ["Speed", "Throttle", "RPM"]   # se interpolan de forma lineal
STEP_CHANNELS = ["nGear", "Brake"]               # discretos: se toma el último valor conocido
PHASES = ["Q1", "Q2", "Q3"]


# ---------- Selección de vueltas ----------

def _valid_fastest(laps, drv):
    """Vuelta más rápida válida de un piloto dentro de un conjunto de vueltas, o None."""
    sub = laps.pick_drivers(drv)
    if len(sub) == 0:
        return None
    try:
        lap = sub.pick_fastest()
    except Exception:
        return None
    if lap is None or pd.isna(lap["LapTime"]):
        return None
    return lap


def select_laps(session, a, b, phase="auto"):
    """Elige la vuelta más rápida de cada piloto, preferiblemente dentro de la misma fase de clasificación.

    phase: "auto" (última fase en la que ambos tienen vuelta válida), "Q1", "Q2", "Q3",
           o None (mejor vuelta de toda la sesión, aunque sean de fases distintas).
    Devuelve (lap_a, lap_b, fase_usada, nota). Si no hay fase común, cae a toda la sesión ("overall").
    """
    note = None
    if phase is not None:
        try:
            parts = dict(zip(PHASES, session.laps.split_qualifying_sessions()))
        except Exception as e:
            parts = {}
            note = f"No se pudo separar Q1/Q2/Q3 ({type(e).__name__}: {e})."

        found = {}
        for name in PHASES:
            part = parts.get(name)
            if part is None or len(part) == 0:
                continue
            la, lb = _valid_fastest(part, a), _valid_fastest(part, b)
            if la is not None and lb is not None:
                found[name] = (la, lb)

        if phase == "auto" and found:
            name = [p for p in PHASES if p in found][-1]
            return found[name][0], found[name][1], name, note
        if phase in found:
            return found[phase][0], found[phase][1], phase, note

        extra = ("Ninguna fase en la que ambos tengan vuelta válida" if phase == "auto"
                 else f"Falta vuelta válida de alguno en {phase}")
        note = f"{note} {extra}; se usa la mejor vuelta de toda la sesión." if note else \
            f"{extra}; se usa la mejor vuelta de toda la sesión."

    lap_a, lap_b = _valid_fastest(session.laps, a), _valid_fastest(session.laps, b)
    if lap_a is None or lap_b is None:
        raise ValueError(f"No hay vuelta válida para {a} o {b} en esta sesión.")
    return lap_a, lap_b, "overall", note


def _tyre_label(lap):
    comp = lap["Compound"] if pd.notna(lap["Compound"]) else "?"
    age = f"{lap['TyreLife']:.0f}" if pd.notna(lap["TyreLife"]) else "?"
    fresh = ", nuevo" if bool(lap["FreshTyre"]) is True else ""
    return f"{comp} (edad {age}{fresh})"


# ---------- Telemetría ----------

def _session_offset(tel, lap):
    """Segundos entre el inicio oficial de la vuelta y la primera muestra de telemetría."""
    try:
        t0 = float((tel["SessionTime"].iloc[0] - lap["LapStartTime"]).total_seconds())
    except Exception:
        t0 = float("nan")
    return t0 if np.isfinite(t0) else 0.0


def _channels(tel):
    t = (tel["Time"] - tel["Time"].iloc[0]).dt.total_seconds().to_numpy()
    data = {"t": t}
    for ch in LINEAR_CHANNELS + STEP_CHANNELS:
        data[ch] = tel[ch].astype(float).to_numpy()   # Brake es booleano -> 0.0 / 1.0
    return data


def _profile(lap):
    """Método 'distance': distancia integrada desde la velocidad."""
    tel = lap.get_car_data().add_distance()
    d = tel["Distance"].to_numpy(float)
    d = np.maximum.accumulate(d - d[0])
    return d, _channels(tel), _session_offset(tel, lap)


# ---------- Alineación por posición X/Y ----------

XY_SCALE = 0.1   # X/Y de FastF1 vienen en décimas de metro


def build_reference(lap):
    """Trazado de referencia (polilínea) a partir de las posiciones de una vuelta.

    Devuelve dict con x, y (m) y s, la distancia acumulada a lo largo de la polilínea.
    """
    pos = lap.get_pos_data()
    x = pos["X"].to_numpy(float) * XY_SCALE
    y = pos["Y"].to_numpy(float) * XY_SCALE
    step = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate([[True], step > 0.1])        # fuera puntos repetidos
    x, y = x[keep], y[keep]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return {"x": x, "y": y, "s": s}


def project_onto_reference(px, py, ref, back=5, ahead=60):
    """Proyecta puntos (en orden de paso) sobre la polilínea de referencia.

    La búsqueda avanza con la vuelta (ventana alrededor del último segmento encontrado),
    así un punto no puede saltar a otra parte del circuito que pase cerca.
    Devuelve (distancia a lo largo de la referencia, separación perpendicular en m).
    """
    rx, ry, rs = ref["x"], ref["y"], ref["s"]
    dx, dy = np.diff(rx), np.diff(ry)
    len2 = dx ** 2 + dy ** 2
    len2_safe = np.where(len2 > 0, len2, 1.0)
    nseg = len(dx)
    dist = np.empty(len(px))
    off = np.empty(len(px))
    last = 0
    for k in range(len(px)):
        lo, hi = max(0, last - back), min(nseg, last + ahead)
        idx = np.arange(lo, hi)
        t = ((px[k] - rx[idx]) * dx[idx] + (py[k] - ry[idx]) * dy[idx]) / len2_safe[idx]
        t = np.clip(t, 0.0, 1.0)
        qx, qy = rx[idx] + t * dx[idx], ry[idx] + t * dy[idx]
        d2 = (px[k] - qx) ** 2 + (py[k] - qy) ** 2
        j = int(np.argmin(d2))
        seg = idx[j]
        dist[k] = rs[seg] + t[j] * np.sqrt(len2[seg])
        off[k] = np.sqrt(d2[j])
        last = seg
    return dist, off


def _profile_xy(lap, ref):
    """Método 'xy': distancia a lo largo del trazado de referencia, a partir de la posición."""
    tel = lap.get_telemetry()                           # canales del coche + X/Y interpolados
    px = tel["X"].to_numpy(float) * XY_SCALE
    py = tel["Y"].to_numpy(float) * XY_SCALE
    ok = np.isfinite(px) & np.isfinite(py)
    tel, px, py = tel[ok], px[ok], py[ok]
    d, off = project_onto_reference(px, py, ref)
    d = np.maximum.accumulate(d)                        # sin retrocesos por ruido
    return d, _channels(tel), _session_offset(tel, lap), off


def corner_distances_xy(corners, ref):
    """Distancia de cada curva a lo largo del trazado de referencia (a partir de su X/Y)."""
    px = corners["X"].to_numpy(float) * XY_SCALE
    py = corners["Y"].to_numpy(float) * XY_SCALE
    order = np.argsort(corners["Number"].to_numpy())
    d = np.empty(len(px))
    # cada curva se proyecta por separado sobre todo el trazado (no hay orden de paso)
    for i in order:
        di, _ = project_onto_reference(px[i:i + 1], py[i:i + 1], ref, back=0, ahead=len(ref["x"]))
        d[i] = di[0]
    return d


def _step_interp(grid, x, y):
    idx = np.searchsorted(x, grid, side="right") - 1
    return y[np.clip(idx, 0, len(y) - 1)]


def _sec(td):
    return float(td.total_seconds()) if pd.notna(td) else float("nan")


def _sector_info(lap_a, lap_b, da, db, data_a, data_b, t0_a, t0_b):
    """Distancia a la que acaban S1 y S2, a partir de los tiempos oficiales de sector."""
    times_a = [_sec(lap_a[f"Sector{i}Time"]) for i in (1, 2, 3)]
    times_b = [_sec(lap_b[f"Sector{i}Time"]) for i in (1, 2, 3)]
    if not (np.all(np.isfinite(times_a)) and np.all(np.isfinite(times_b))):
        return None, times_a, times_b, None

    def boundaries(times, d, data, t0):
        c = np.cumsum(times)[:2]                 # tiempo desde el inicio de vuelta al acabar S1 y S2
        return np.interp(c - t0, data["t"], d)

    sa = boundaries(times_a, da, data_a, t0_a)
    sb = boundaries(times_b, db, data_b, t0_b)
    return list(np.mean([sa, sb], axis=0)), times_a, times_b, float(np.max(np.abs(sa - sb)))


def compare_fastest(session, a, b, n=1500, phase="auto", align="xy"):
    """Compara la vuelta más rápida de dos pilotos en una malla común de distancia.

    phase: ver select_laps.
    align: "xy" (proyecta la posición de ambas vueltas sobre el trazado de la vuelta de `a`)
           o "distance" (integra la velocidad, el método anterior).
    Devuelve (DataFrame, info). Delta = T_b - T_a: positivo significa que b va por detrás.
    """
    lap_a, lap_b, phase_used, phase_note = select_laps(session, a, b, phase)

    ref = None
    off_a = off_b = None
    if align == "xy":
        ref = build_reference(lap_a)
        da, data_a, t0_a, off_a = _profile_xy(lap_a, ref)
        db, data_b, t0_b, off_b = _profile_xy(lap_b, ref)
        length = min(da[-1], db[-1])
    else:
        da, data_a, t0_a = _profile(lap_a)
        db, data_b, t0_b = _profile(lap_b)
        length = da[-1]
        db = db * (length / db[-1])                  # corrige la deriva de integrar la velocidad

    grid = np.linspace(0, length, n)
    out = pd.DataFrame({"Distance": grid})
    for name, d, data in ((a, da, data_a), (b, db, data_b)):
        out[f"T_{name}"] = np.interp(grid, d, data["t"])
        for ch in LINEAR_CHANNELS:
            out[f"{ch}_{name}"] = np.interp(grid, d, data[ch])
        for ch in STEP_CHANNELS:
            out[f"{ch}_{name}"] = _step_interp(grid, d, data[ch])
    out["Delta"] = out[f"T_{b}"] - out[f"T_{a}"]

    sector_dist, times_a, times_b, sector_gap = _sector_info(
        lap_a, lap_b, da, db, data_a, data_b, t0_a, t0_b)

    info = {
        "align": align,
        "ref": ref,                                  # trazado de referencia (solo con align="xy")
        "offset_median_m": {a: float(np.median(off_a)), b: float(np.median(off_b))} if ref else None,
        "phase": phase_used,
        "phase_note": phase_note,
        "laps": {a: lap_a, b: lap_b},
        "tyres": {a: _tyre_label(lap_a), b: _tyre_label(lap_b)},
        "lap_time_a": lap_a["LapTime"].total_seconds(),
        "lap_time_b": lap_b["LapTime"].total_seconds(),
        "lap_a": int(lap_a["LapNumber"]),
        "lap_b": int(lap_b["LapNumber"]),
        "length": length,
        "sector_dist": sector_dist,
        "sector_gap_m": sector_gap,
        "sector_times_a": times_a,
        "sector_times_b": times_b,
    }
    return out, info


def sector_summary(df, info, a, b):
    """Delta por sector medido con la telemetría frente al delta oficial de los tiempos de sector."""
    if info["sector_dist"] is None:
        return None
    bounds = [0.0] + list(info["sector_dist"]) + [info["length"]]
    delta_at = np.interp(bounds, df["Distance"], df["Delta"])
    rows = []
    for i in range(3):
        rows.append({
            "Sector": f"S{i + 1}",
            "delta_telemetria_s": delta_at[i + 1] - delta_at[i],
            "delta_oficial_s": info["sector_times_b"][i] - info["sector_times_a"][i],
        })
    return pd.DataFrame(rows).set_index("Sector")


def driving_style(df, names):
    """Porcentaje del tiempo de vuelta a fondo, frenando y sin gas ni freno, más velocidades extremas."""
    rows = []
    for n in names:
        w = np.gradient(df[f"T_{n}"].to_numpy())  # tiempo que pasa en cada punto de la malla
        w = w / w.sum()
        thr = df[f"Throttle_{n}"].to_numpy()
        brk = df[f"Brake_{n}"].to_numpy() > 0.5
        rows.append({
            "Driver": n,
            "full_throttle_%": 100 * w[thr >= 99].sum(),
            "braking_%": 100 * w[brk].sum(),
            "coasting_%": 100 * w[(thr <= 1) & ~brk].sum(),
            "top_speed_kmh": df[f"Speed_{n}"].max(),
            "min_speed_kmh": df[f"Speed_{n}"].min(),
        })
    return pd.DataFrame(rows).set_index("Driver")


def calibrate_delta(df, info):
    """Ajusta Delta para que en los fines de sector coincida con los tiempos oficiales de sector.

    Entre dos puntos de anclaje (inicio, fin de S1, fin de S2, final) la corrección es lineal.
    Guarda el delta original en Delta_raw.
    """
    if info["sector_dist"] is None:
        return df
    df = df.copy()
    df["Delta_raw"] = df["Delta"]
    official = np.cumsum(np.array(info["sector_times_b"]) - np.array(info["sector_times_a"]))
    anchors = [0.0] + list(info["sector_dist"]) + [info["length"]]
    tel = np.interp(anchors, df["Distance"], df["Delta"])
    err = np.concatenate([[0.0], official - tel[1:]])
    df["Delta"] = df["Delta"] + np.interp(df["Distance"], anchors, err)
    return df
