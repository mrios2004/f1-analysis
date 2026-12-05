import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

COMPOUND_COLORS = {
    "SOFT": "#ff3333",
    "MEDIUM": "#ffd12e",
    "HARD": "#ffffff",
    "INTERMEDIATE": "#39b54a",
    "WET": "#3a7bff",
}
DRIVER_MARKERS = ["o", "s", "^", "D"]
DRIVER_LINESTYLES = ["-", "--", "-.", ":"]
DARKNESS = [0.0, 0.40, 0.65, 0.80]   # tonalidad por piloto (0 = color puro, 1 = negro)


def shade(color, factor):
    """Oscurece un color mezclándolo con negro (factor 0 = igual, 1 = negro)."""
    r, g, b = to_rgb(color)
    return (r * (1 - factor), g * (1 - factor), b * (1 - factor))


def _legend_outside(ax):
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))


def _style(i):
    n = len(DARKNESS)
    return DARKNESS[i % n], DRIVER_MARKERS[i % n], DRIVER_LINESTYLES[i % n]


def plot_pace(laps, title=None, x="LapNumber"):
    """Tiempo por vuelta frente a número de vuelta (o edad del neumático con x='TyreLife')."""
    drivers = list(laps["Driver"].unique())

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, driver in enumerate(drivers):
            dark, marker, linestyle = _style(i)
            d_laps = laps[laps["Driver"] == driver]
            for stint, group in d_laps.groupby("Stint"):
                group = group.sort_values("LapNumber")
                compound = group["Compound"].iloc[0]
                base = COMPOUND_COLORS.get(compound, "#aaaaaa")
                ax.plot(
                    group[x],
                    group["LapTimeS"],
                    color=shade(base, dark),
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=1.3,
                    label=f"{driver} {compound} (stint {int(stint)})",
                )

        ax.set_xlabel("Edad del neumático (vueltas)" if x == "TyreLife" else "Vuelta")
        ax.set_ylabel("Tiempo por vuelta (s)")
        ax.set_title(title or "Ritmo de carrera")
        ax.grid(alpha=0.25)
        _legend_outside(ax)
        fig.tight_layout()
        return fig


def plot_degradation(laps, col="LapTimeFuelCorr", min_laps=8, title=None):
    """Tiempo corregido por combustible frente a edad del neumático, con recta por stint."""
    drivers = list(laps["Driver"].unique())

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, driver in enumerate(drivers):
            dark, marker, linestyle = _style(i)
            d = laps[laps["Driver"] == driver]
            for stint, g in d.groupby("Stint"):
                g = g[g[col] < g[col].median() + 1.0]       # mismo filtro que stint_slopes
                if len(g) < min_laps:
                    continue
                compound = g["Compound"].iloc[0]
                color = shade(COMPOUND_COLORS.get(compound, "#aaaaaa"), dark)
                slope, intercept = np.polyfit(g["TyreLife"], g[col], 1)
                xs = np.array([g["TyreLife"].min(), g["TyreLife"].max()])
                ax.scatter(g["TyreLife"], g[col], color=color, marker=marker, alpha=0.6)
                ax.plot(
                    xs, slope * xs + intercept,
                    color=color, linestyle=linestyle, linewidth=2,
                    label=f"{driver} {compound} stint {int(stint)}: {slope:.3f} s/vuelta",
                )

        ax.set_xlabel("Edad del neumático (vueltas)")
        ax.set_ylabel("Tiempo por vuelta corregido (s)")
        ax.set_title(title or "Degradación por stint")
        ax.grid(alpha=0.25)
        _legend_outside(ax)
        fig.tight_layout()
        return fig


def plot_window_gap(res, deg, deg_ci, a="ALO", b="STR", title=None):
    """Desglosa la diferencia bruta en una ventana usando la degradación de b y su intervalo."""
    raw = res.loc[b, "mean_time"] - res.loc[a, "mean_time"]
    age_gap = res.loc[b, "mean_tyre_age"] - res.loc[a, "mean_tyre_age"]
    explained = deg * age_gap
    lo, hi = sorted(c * age_gap for c in deg_ci)
    remaining = raw - explained

    labels = ["Diferencia bruta", "Por edad de neumático", f"Resto (a favor de {a})"]
    values = [raw, explained, remaining]
    colors = ["#888888", "#ffd12e", "#ff3333"]
    yerr = [
        [0, explained - lo, hi - explained],     # error hacia abajo
        [0, hi - explained, explained - lo],     # error hacia arriba
    ]

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(labels, values, color=colors, yerr=yerr, capsize=6, ecolor="white")
        for xpos, v in enumerate(values):
            ax.text(xpos, v / 2, f"{v:.2f} s", ha="center", va="center",
                    color="black", fontweight="bold")
        ax.set_ylabel("Segundos por vuelta")
        ax.set_title(title or f"{b} - {a}: diferencia en la ventana de vueltas")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        return fig


def plot_delta(df, a, b, corners=None, title=None):
    """Velocidad de las dos vueltas y delta acumulado de tiempo a lo largo de la distancia."""
    with plt.style.context("dark_background"):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 7), sharex=True,
            gridspec_kw={"height_ratios": [2, 1]},
        )
        ax1.plot(df["Distance"], df[f"Speed_{a}"], color="#ff3333", label=a)
        ax1.plot(df["Distance"], df[f"Speed_{b}"], color="#aaaaaa", linestyle="--", label=b)
        ax1.set_ylabel("Velocidad (km/h)")
        ax1.legend(loc="lower left")
        ax1.grid(alpha=0.25)

        ax2.plot(df["Distance"], df["Delta"], color="#ffd12e")
        ax2.axhline(0, color="white", linewidth=0.8)
        ax2.set_ylabel(f"Delta {b} - {a} (s)")
        ax2.set_xlabel("Distancia (m)")
        ax2.grid(alpha=0.25)

        if corners is not None:
            for _, c in corners.iterrows():
                for ax in (ax1, ax2):
                    ax.axvline(c["Distance"], color="white", alpha=0.15, linewidth=0.8)
                ax1.text(c["Distance"], ax1.get_ylim()[1], f"{int(c['Number'])}",
                         ha="center", va="top", fontsize=8, alpha=0.7)

        ax1.set_title(title or f"Vuelta rápida: {a} vs {b}")
        fig.tight_layout()
        return fig
