import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np

COMPOUND_COLORS = {
    "SOFT": "#ff3333",
    "MEDIUM": "#ffd12e",
    "HARD": "#ffffff",
    "INTERMEDIATE": "#39b54a",
    "WET": "#3a7bff",
}
DRIVER_MARKERS = ["o", "s", "^", "D"]
DRIVER_LINESTYLES = ["-", "--", "-.", ":"]


def shade(color, factor):
    """Oscurece un color mezclándolo con negro (factor 0 = igual, 1 = negro)."""
    r, g, b = to_rgb(color)
    return (r * (1 - factor), g * (1 - factor), b * (1 - factor))


def plot_pace(laps, title=None, x="LapNumber"):
    drivers = list(laps["Driver"].unique())
    darkness = [0.0, 0.40, 0.65, 0.80]  # tonalidad por piloto

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, driver in enumerate(drivers):
            d_laps = laps[laps["Driver"] == driver]
            for stint, group in d_laps.groupby("Stint"):
                group = group.sort_values("LapNumber")
                compound = group["Compound"].iloc[0]
                base = COMPOUND_COLORS.get(compound, "#aaaaaa")
                ax.plot(
                    group[x],
                    group["LapTimeS"],
                    color=shade(base, darkness[i]),
                    marker=DRIVER_MARKERS[i],
                    linestyle=DRIVER_LINESTYLES[i],
                    linewidth=1.3,
                    label=f"{driver} {compound} (stint {int(stint)})",
                )

        ax.set_xlabel("Edad del neumático (vueltas)" if x == "TyreLife" else "Vuelta")
        ax.set_ylabel("Tiempo por vuelta (s)")
        ax.set_title(title or "Ritmo de carrera")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig
def plot_degradation(laps, col="LapTimeFuelCorr", min_laps=8, title=None):
    """Tiempo corregido por combustible frente a edad del neumático, con recta por stint."""
    drivers = list(laps["Driver"].unique())
    darkness = [0.0, 0.40, 0.65, 0.80]

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, driver in enumerate(drivers):
            d = laps[laps["Driver"] == driver]
            for stint, g in d.groupby("Stint"):
                g = g[g[col] < g[col].median() + 1.0]  # mismo filtro que stint_slopes
                if len(g) < min_laps:
                    continue
                compound = g["Compound"].iloc[0]
                color = shade(COMPOUND_COLORS.get(compound, "#aaaaaa"), darkness[i])
                slope, intercept = np.polyfit(g["TyreLife"], g[col], 1)
                xs = np.array([g["TyreLife"].min(), g["TyreLife"].max()])
                ax.scatter(g["TyreLife"], g[col], color=color,
                           marker=DRIVER_MARKERS[i], alpha=0.6)
                ax.plot(xs, slope * xs + intercept, color=color,
                        linestyle=DRIVER_LINESTYLES[i], linewidth=2,
                        label=f"{driver} {compound} stint {int(stint)}: {slope:.3f} s/vuelta")

        ax.set_xlabel("Edad del neumático (vueltas)")
        ax.set_ylabel("Tiempo por vuelta corregido por combustible (s)")
        ax.set_title(title or "Degradación por stint")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig


def plot_window_gap(res, degs=(0.078, 0.085), a="ALO", b="STR", title=None):
    """Desglosa la diferencia bruta entre pilotos en una ventana de vueltas."""
    raw = res.loc[b, "mean_time"] - res.loc[a, "mean_time"]
    age_gap = res.loc[b, "mean_tyre_age"] - res.loc[a, "mean_tyre_age"]
    exp_lo, exp_hi = min(degs) * age_gap, max(degs) * age_gap
    exp_mid = (exp_lo + exp_hi) / 2
    rem_mid = raw - exp_mid
    half = (exp_hi - exp_lo) / 2  # incertidumbre por la degradación supuesta

    labels = ["Diferencia bruta", "Por edad de neumático", f"Resto (a favor de {a})"]
    values = [raw, exp_mid, rem_mid]
    colors = ["#888888", "#ffd12e", "#ff3333"]

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(labels, values, color=colors, yerr=[0, half, half],
               capsize=6, ecolor="white")
        for x, v in enumerate(values):
            ax.text(x, v / 2, f"{v:.2f} s", ha="center", va="center",
                    color="black", fontweight="bold")
        ax.set_ylabel("Segundos por vuelta")
        ax.set_title(title or f"{b} - {a}: diferencia en la ventana de vueltas")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        return fig    