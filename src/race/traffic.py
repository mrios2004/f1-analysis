import numpy as np


def add_traffic_gap(all_laps, laps, threshold_s=1.5):
    """Hueco en meta con el coche que cruzó justo antes (de cualquier piloto).

    Si el hueco es menor que threshold_s, la vuelta se marca como DirtyAir.
    """
    t_all = all_laps.dropna(subset=["Time"])[["Driver", "Time"]].copy()
    t_all["T"] = t_all["Time"].dt.total_seconds()

    out = laps.copy()
    gaps = []
    for _, row in out.iterrows():
        t = row["Time"].total_seconds()
        others = t_all.loc[t_all["Driver"] != row["Driver"], "T"].to_numpy()
        prev = others[others < t]
        gaps.append(t - prev.max() if prev.size else np.nan)

    out["GapAheadS"] = gaps
    out["DirtyAir"] = out["GapAheadS"] < threshold_s   # NaN cuenta como aire limpio
    return out