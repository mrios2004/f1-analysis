import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def brake_zones(dist, brake, min_len_m=20.0, merge_gap_m=120.0):
    """Inicios de zona de frenada (m) a partir del freno on/off sobre la malla de distancia.

    Descarta toques de freno de menos de min_len_m y junta frenadas cuyos inicios están a menos
    de merge_gap_m (por ejemplo, dos frenadas casi seguidas de una chicane).
    """
    b = np.asarray(brake) > 0.5
    runs, i, n = [], 0, len(b)
    while i < n:
        if b[i]:
            j = i
            while j + 1 < n and b[j + 1]:
                j += 1
            runs.append((dist[i], dist[j]))
            i = j + 1
        else:
            i += 1
    runs = [(s, e) for s, e in runs if e - s >= min_len_m]
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][0] < merge_gap_m:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [s for s, _ in merged]


def _metrics(df, drv, lo, hi):
    """Frenada, velocidad mínima y aplicación de gas de un piloto dentro del segmento [lo, hi)."""
    empty = dict(brake_on=np.nan, entry_speed=np.nan, vmin=np.nan, dmin=np.nan,
                 gas_on=np.nan, full_gas=np.nan)
    d = df["Distance"].to_numpy()
    brk = df[f"Brake_{drv}"].to_numpy() > 0.5
    spd = df[f"Speed_{drv}"].to_numpy()
    thr = df[f"Throttle_{drv}"].to_numpy()

    rising = brk & ~np.concatenate([[False], brk[:-1]])           # solo inicios de frenada, no colas
    idx_b = np.flatnonzero(rising & (d >= lo - 60.0) & (d < hi))
    if idx_b.size == 0:
        return empty
    i0 = idx_b[0]
    end = np.searchsorted(d, hi)
    seg = np.arange(i0, end)
    if seg.size == 0:
        return empty
    j = seg[np.argmin(spd[seg])]
    after = np.arange(j, end)
    gas = after[thr[after] >= 50]
    full = after[thr[after] >= 99]
    return dict(
        brake_on=d[i0], entry_speed=spd[i0], vmin=spd[j], dmin=d[j],
        gas_on=d[gas[0]] if gas.size else np.nan,
        full_gas=d[full[0]] if full.size else np.nan,
    )


def corner_analysis(df, a, b, corners=None, min_len_m=20.0, merge_gap_m=120.0):
    """Análisis por zonas de frenada.

    Cada segmento va desde el inicio de una frenada de `a` hasta el inicio de la siguiente, así que
    los segmentos cubren toda la vuelta sin solaparse. Dentro de cada uno se separa:
      entrada_s: del inicio de la frenada a la velocidad mínima de `a`
      salida_s:  de la velocidad mínima de `a` al inicio de la siguiente frenada
    Todos los deltas son b - a: positivo significa que b pierde tiempo.

    Columnas de diagnóstico del eje de distancia:
      dist_vmin_dif_m: diferencia (b - a) de la distancia a la que se alcanza la velocidad mínima.
        Si b frena antes Y alcanza la mínima antes, puede ser un desfase del eje de distancia.
        Si frena antes pero la mínima coincide, es conducción.
    """
    d = df["Distance"].to_numpy()
    delta = df["Delta"].to_numpy()
    length = d[-1]

    def D(x):
        return float(np.interp(x, d, delta))

    def label(lo, hi):
        if corners is None:
            return ""
        nums = corners[(corners["Distance"] >= lo) & (corners["Distance"] < hi)]["Number"].astype(int).tolist()
        if not nums:
            return ""
        return str(nums[0]) if len(nums) == 1 else f"{nums[0]}-{nums[-1]}"

    starts = brake_zones(d, df[f"Brake_{a}"].to_numpy(), min_len_m, merge_gap_m)
    edges = [0.0] + starts + [length]

    cols_blank = {k: np.nan for k in (
        "entrada_s", "salida_s",
        f"frenada_{a}_m", f"frenada_{b}_m", "dif_frenada_m",
        f"vmin_{a}", f"vmin_{b}",
        f"dist_vmin_{a}_m", f"dist_vmin_{b}_m", "dist_vmin_dif_m",
        f"gas_{a}_m", f"gas_{b}_m", "dif_gas_m")}
    rows = [{
        "Segmento": "Recta inicial", "Curvas": label(0.0, edges[1]), "inicio_m": 0.0,
        "delta_s": D(edges[1]) - D(0.0), **cols_blank,
    }]

    for k in range(len(starts)):
        lo, hi = edges[k + 1], edges[k + 2]
        ma, mb = _metrics(df, a, lo, hi), _metrics(df, b, lo, hi)
        split = ma["dmin"] if np.isfinite(ma["dmin"]) else (lo + hi) / 2
        rows.append({
            "Segmento": f"Zona {k + 1}", "Curvas": label(lo, hi), "inicio_m": lo,
            "delta_s": D(hi) - D(lo),
            "entrada_s": D(split) - D(lo),
            "salida_s": D(hi) - D(split),
            f"frenada_{a}_m": ma["brake_on"], f"frenada_{b}_m": mb["brake_on"],
            "dif_frenada_m": mb["brake_on"] - ma["brake_on"],          # positivo: b frena más tarde
            f"vmin_{a}": ma["vmin"], f"vmin_{b}": mb["vmin"],
            f"dist_vmin_{a}_m": ma["dmin"], f"dist_vmin_{b}_m": mb["dmin"],
            "dist_vmin_dif_m": mb["dmin"] - ma["dmin"],                # positivo: b alcanza la mínima más tarde
            f"gas_{a}_m": ma["gas_on"], f"gas_{b}_m": mb["gas_on"],
            "dif_gas_m": mb["gas_on"] - ma["gas_on"],                  # positivo: b pisa el gas más tarde
        })
    return pd.DataFrame(rows)


def plot_corner_deltas(table, a, b, title=None):
    """Barras por zona de frenada: tiempo de entrada y de salida, y total (rombo blanco)."""
    t = table.dropna(subset=["entrada_s"]).reset_index(drop=True)
    labels = [f"T{c}" if c else s for s, c in zip(t["Segmento"], t["Curvas"])]
    x = np.arange(len(t))
    w = 0.38

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(x - w / 2, t["entrada_s"], w, color="#ffd12e", label="Entrada (frenada hasta velocidad mínima)")
        ax.bar(x + w / 2, t["salida_s"], w, color="#00d5ff", label="Salida (hasta la siguiente frenada)")
        ax.scatter(x, t["delta_s"], marker="D", color="white", zorder=3, label="Total del segmento")
        ax.axhline(0, color="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Curva(s) de la zona de frenada")
        ax.set_ylabel(f"Delta {b} - {a} (s): positivo = {b} pierde tiempo")
        ax.set_title(title or f"Tiempo por zona de frenada: {b} frente a {a}")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig
