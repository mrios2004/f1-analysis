"""Figures for the strategy simulator."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

DRIVER_COLORS = ("#257de0", "#f47230")      # driver a, driver b
STOP_STYLES = ("-", "--", ":")


def _driver_color(i):
    return DRIVER_COLORS[i % len(DRIVER_COLORS)]


def plot_shift_curves(curves, title="", max_extrap=5):
    """curves: {driver: shift_curves() DataFrame}. One panel per driver.

    Hollow markers: the tyre runs more than `max_extrap` laps past the data.
    """
    drivers = list(curves)
    fig, axes = plt.subplots(1, len(drivers), figsize=(6 * len(drivers), 4.2), sharey=True,
                             squeeze=False)
    for i, (ax, drv) in enumerate(zip(axes[0], drivers)):
        df, color = curves[drv], _driver_color(i)
        ex_labelled = False
        for j, (stop, g) in enumerate(df.groupby("Stop")):
            g = g.sort_values("Shift")
            ls = STOP_STYLES[j % len(STOP_STYLES)]
            actual_lap = int(g.loc[g["Shift"] == 0, "StopLap"].iloc[0]) if (g["Shift"] == 0).any() else None
            label = f"stop {stop}" + (f" (raced: lap {actual_lap})" if actual_lap else "")
            ax.plot(g["Shift"], g["Delta_s"], ls, color=color, lw=2, label=label)
            if g["CI_low"].notna().any():
                ax.fill_between(g["Shift"], g["CI_low"], g["CI_high"], color=color, alpha=0.12, lw=0)
            ex = g[g["Extrapolated_laps"] > max_extrap]
            show = len(ex) and not ex_labelled
            ax.plot(ex["Shift"], ex["Delta_s"], "o", ms=8, mfc="white", mec=color, mew=1.5, ls="none",
                    label=f"tyre > {max_extrap} laps older than in the data" if show else None)
            ex_labelled = ex_labelled or bool(len(ex))
        ax.axhline(0, color="#9c9c9c", lw=1)
        ax.axvline(0, color="#9c9c9c", lw=1, ls=":")
        ax.set_title(drv)
        ax.set_xlabel("stop moved by (laps; negative = earlier)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    axes[0][0].set_ylabel("race time vs raced stops (s)\nnegative = faster")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_validation(tables, title=""):
    """tables: {driver: validate() table}. Actual green laps vs model, by lap."""
    drivers = list(tables)
    fig, axes = plt.subplots(len(drivers), 1, figsize=(10, 3.4 * len(drivers)), sharex=True,
                             squeeze=False)
    for i, (ax, drv) in enumerate(zip(axes[:, 0], drivers)):
        t, color = tables[drv], _driver_color(i)
        ok = t[t["Kind"].isin(["fit", "green, not fitted"])]
        fit = ok[ok["Kind"] == "fit"]
        other = ok[ok["Kind"] != "fit"]
        ax.plot(fit["LapNumber"], fit["LapTime_s"], "o", ms=5, color=color, label="lap used in the fit")
        ax.plot(other["LapNumber"], other["LapTime_s"], "o", ms=5, mfc="white", mec=color,
                label="green lap not used (dirty air / outlier)")
        for _, g in t[t["LapNumber"] > 1].groupby("Stint"):
            ax.plot(g["LapNumber"], g["Pred_s"], "-", color="#383838", lw=1.5)
        ax.plot([], [], "-", color="#383838", lw=1.5, label="model")
        for lap in t.loc[t["Kind"] == "pit", "LapNumber"]:
            ax.axvline(lap, color="#9c9c9c", lw=1, ls=":")
        if len(ok):
            lo, hi = np.percentile(ok["LapTime_s"], [1, 99])
            ax.set_ylim(lo - 0.6, hi + 0.6)
        ax.set_ylabel(f"{drv} lap time (s)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[-1, 0].set_xlabel("lap (dotted lines: pit laps)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_stop_grid(grid, actual_stops, best_stops=None, title="", vmax=10):
    """Heat map of the two-stop grid (delta vs raced strategy)."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    data = grid.to_numpy(dtype=float)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.imshow(np.clip(data, -vmax, vmax), origin="lower", cmap="RdBu_r", norm=norm,
                   extent=[grid.columns[0] - 0.5, grid.columns[-1] + 0.5,
                           grid.index[0] - 0.5, grid.index[-1] + 0.5], aspect="auto")
    im.format_cursor_data = lambda v: f"{v:+.2f} s"
    ax.plot(actual_stops[1], actual_stops[0], "o", ms=9, mfc="none", mec="black", mew=2,
            label=f"raced: laps {actual_stops[0]} and {actual_stops[1]}")
    if best_stops is not None:
        ax.plot(best_stops[1], best_stops[0], "*", ms=14, color="black",
                label=f"model optimum: laps {best_stops[0]} and {best_stops[1]}")
    valid = np.argwhere(~np.isnan(data))
    if len(valid):
        (r0, c0), (r1, c1) = valid.min(0), valid.max(0)
        ax.set_ylim(grid.index[r0] - 1, grid.index[r1] + 1)
        ax.set_xlim(grid.columns[c0] - 1, grid.columns[c1] + 1)
    ax.set_xlabel("second stop (in-lap)")
    ax.set_ylabel("first stop (in-lap)")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(f"race time vs raced (s), clipped at ±{vmax}\nblue = faster; "
                 f"empty = tyre too far beyond the data")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set_title(title)
    fig.tight_layout()
    return fig
