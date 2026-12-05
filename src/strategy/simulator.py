"""Race strategy simulator built on the fitted pace model.

Lap-time model for one driver:

    lap_time(n, c, age) = base[c] + deg[c] * age - k * n

n is the lap number, c the compound and age the tyre age (FastF1 TyreLife).
k is the per-lap effect (fuel burn + track evolution) estimated from the whole
field. base and deg are fitted per driver and compound on clean-air, green-flag
laps; a compound the driver did not race falls back to the field's offset and
degradation for that compound.

A pit stop costs `pit_loss` seconds on top of two normal laps (in-lap + out-lap).
Lap 1 is never simulated: it is the same in every strategy, so it cancels when
strategies are compared. Traffic, safety cars and position effects (undercut,
overcut, being stuck behind someone) are not modelled.
"""
from itertools import combinations, product

import numpy as np
import pandas as pd

GREEN = "1"
DRY = ("SOFT", "MEDIUM", "HARD")


# ---------------------------------------------------------------- helpers
def _with_seconds(laps):
    laps = laps.copy()
    if "LapTime_s" not in laps:
        laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()
    return laps


def _is_green(laps):
    return laps["TrackStatus"].astype(str) == GREEN


def _is_pit_lap(laps):
    pit = pd.Series(False, index=laps.index)
    for col in ("PitInTime", "PitOutTime"):
        if col in laps:
            pit |= laps[col].notna()
    return pit


def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


# ---------------------------------------------------------------- strategies
def actual_strategy(all_laps, driver):
    """Stints actually run by `driver`, read from session.laps."""
    d = all_laps[all_laps["Driver"] == driver].sort_values("LapNumber")
    if d.empty:
        raise ValueError(f"No laps for {driver}")
    stints = []
    for _, s in d.groupby("Stint", sort=True):
        s = s.sort_values("LapNumber")
        start, end = int(s["LapNumber"].iloc[0]), int(s["LapNumber"].iloc[-1])
        ages = s.dropna(subset=["TyreLife"])
        start_age = (int(ages["TyreLife"].iloc[0] - (ages["LapNumber"].iloc[0] - start))
                     if not ages.empty else 1)
        stints.append({"compound": str(s["Compound"].iloc[0]), "start": start, "end": end,
                       "start_age": max(start_age, 1)})
    return {"driver": driver, "n_laps": int(d["LapNumber"].max()), "stints": stints}


def make_strategy(n_laps, stops, compounds, start_ages=None, driver=None):
    """Strategy from in-lap numbers. stops=[18, 38], compounds=['SOFT','HARD','HARD']."""
    stops = list(stops)
    if len(compounds) != len(stops) + 1:
        raise ValueError("compounds must have one more element than stops")
    if start_ages is None:
        start_ages = [1] * len(compounds)
    bounds = [0] + stops + [n_laps]
    stints = [{"compound": c, "start": bounds[i] + 1, "end": bounds[i + 1], "start_age": a}
              for i, (c, a) in enumerate(zip(compounds, start_ages))]
    return {"driver": driver, "n_laps": n_laps, "stints": stints}


def stops_of(strategy):
    return [s["end"] for s in strategy["stints"][:-1]]


def compounds_of(strategy):
    return [s["compound"] for s in strategy["stints"]]


def describe(strategy):
    parts = [f"{s['compound'][0]} {s['start']}-{s['end']}" for s in strategy["stints"]]
    return " | ".join(parts)


def is_valid(strategy, min_stint=5):
    st = strategy["stints"]
    if any(s["end"] - s["start"] + 1 < min_stint for s in st):
        return False
    dry = [c for c in compounds_of(strategy) if c in DRY]
    return len(set(dry)) >= 2 or len(dry) < len(st)      # two dry compounds rule


# ---------------------------------------------------------------- model fitting
def fit_field(field, k, ref="HARD", outlier_s=1.0):
    """Pooled fit over the field: corrected time = driver + offset[c] + deg[c] * age.

    Returns compound offsets relative to `ref`, degradation per compound and the
    highest tyre age seen on each compound.
    """
    f = _with_seconds(field)
    f = f[_is_green(f) & ~_is_pit_lap(f)].dropna(subset=["LapTime_s", "TyreLife", "Compound"])
    f = f[f["Compound"].isin(DRY)]
    y_all = (f["LapTime_s"] + k * f["LapNumber"]).to_numpy()
    drivers = sorted(f["Driver"].unique())
    comps = sorted(f["Compound"].unique())
    if ref not in comps:
        ref = f["Compound"].value_counts().idxmax()

    def design(df):
        cols = [(df["Driver"] == d).astype(float) for d in drivers]
        cols += [(df["Compound"] == c).astype(float) for c in comps if c != ref]
        cols += [(df["Compound"] == c) * df["TyreLife"] for c in comps]
        return np.column_stack(cols)

    keep = np.ones(len(f), bool)
    for _ in range(2):                                  # one refit without slow outliers
        beta, resid = _ols(design(f[keep]), y_all[keep])
        full_resid = y_all - design(f) @ beta
        keep = full_resid < outlier_s

    nd = len(drivers)
    others = [c for c in comps if c != ref]
    offset = {ref: 0.0, **{c: float(beta[nd + i]) for i, c in enumerate(others)}}
    deg = {c: float(beta[nd + len(others) + i]) for i, c in enumerate(comps)}
    max_age = f[keep].groupby("Compound")["TyreLife"].max().astype(int).to_dict()
    return {"ref": ref, "offset": offset, "deg": deg, "max_age": max_age,
            "n_laps": int(keep.sum()), "n_drivers": nd}


def _driver_fit_laps(laps, k, outlier_s=1.0):
    d = _with_seconds(laps)
    d = d[_is_green(d) & ~_is_pit_lap(d)].dropna(subset=["LapTime_s", "TyreLife", "Compound"])
    if "DirtyAir" in d:
        d = d[~d["DirtyAir"].astype(bool)]
    d = d.assign(Corrected_s=d["LapTime_s"] + k * d["LapNumber"])
    med = d.groupby("Stint")["Corrected_s"].transform("median")
    return d[d["Corrected_s"] <= med + outlier_s]


def fit_driver(laps, k, field_model, min_laps=8, outlier_s=1.0, _prepared=None):
    """base and deg per compound for one driver (laps: that driver's clean laps)."""
    d = _prepared if _prepared is not None else _driver_fit_laps(laps, k, outlier_s)
    model = {}
    for c, g in d.groupby("Compound"):
        if len(g) < min_laps or g["TyreLife"].nunique() < 3:
            continue
        X = np.column_stack([np.ones(len(g)), g["TyreLife"].to_numpy(float)])
        (base, deg), resid = _ols(X, g["Corrected_s"].to_numpy())
        model[c] = {"base": float(base), "deg": float(deg), "n": len(g),
                    "max_age": int(g["TyreLife"].max()), "resid_sd": float(np.std(resid, ddof=2)),
                    "source": "driver"}
    if not model:
        raise ValueError("Not enough clean laps on any compound to fit this driver")

    ref = max(model, key=lambda c: model[c]["n"])      # driver's best-sampled compound
    for c in field_model["deg"]:
        if c in model:
            continue
        base = model[ref]["base"] + field_model["offset"][c] - field_model["offset"][ref]
        model[c] = {"base": float(base), "deg": field_model["deg"][c], "n": 0,
                    "max_age": field_model["max_age"].get(c, 0), "resid_sd": np.nan,
                    "source": f"field (offset vs {ref})"}
    return model


def model_table(model):
    t = pd.DataFrame(model).T[["base", "deg", "n", "max_age", "source"]]
    t.index.name = "Compound"
    return t


def bootstrap_models(laps, k, field_model, n_boot=500, seed=0, min_laps=8, outlier_s=1.0):
    """Refit the driver model on laps resampled with replacement within each compound."""
    rng = np.random.default_rng(seed)
    base = _driver_fit_laps(laps, k, outlier_s)
    models = []
    for _ in range(n_boot):
        parts = [g.iloc[rng.integers(0, len(g), len(g))] for _, g in base.groupby("Compound")]
        try:
            models.append(fit_driver(None, k, field_model, min_laps, _prepared=pd.concat(parts)))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return models


# ---------------------------------------------------------------- simulation
def _stint_time(stint, model, k, from_lap):
    a = max(stint["start"], from_lap)
    b = stint["end"]
    if a > b:
        return 0.0
    n = b - a + 1
    age0 = stint["start_age"] + (a - stint["start"])
    p = model[stint["compound"]]
    return n * p["base"] + p["deg"] * (n * age0 + n * (n - 1) / 2) - k * (a + b) * n / 2


def race_time(strategy, model, k, pit_loss, from_lap=2):
    """Simulated time from `from_lap` to the flag, pit losses included."""
    st = strategy["stints"]
    return sum(_stint_time(s, model, k, from_lap) for s in st) + pit_loss * (len(st) - 1)


def predict_laps(strategy, model, k):
    rows = []
    for i, s in enumerate(strategy["stints"], start=1):
        p = model[s["compound"]]
        for n in range(s["start"], s["end"] + 1):
            age = s["start_age"] + n - s["start"]
            rows.append({"LapNumber": n, "Stint": i, "Compound": s["compound"], "Age": age,
                         "Pred_s": p["base"] + p["deg"] * age - k * n})
    return pd.DataFrame(rows)


def _end_age(stint):
    return stint["start_age"] + stint["end"] - stint["start"]


def age_limits(model, raced=None):
    """Oldest tyre age trusted per compound: seen in the fit or actually raced."""
    lim = {c: p["max_age"] for c, p in model.items()}
    for s in (raced["stints"] if raced else []):
        lim[s["compound"]] = max(lim.get(s["compound"], 0), _end_age(s))
    return lim


def extrapolation(strategy, model, limits=None):
    """Laps beyond the oldest trusted tyre age, worst stint (0 = no extrapolation)."""
    limits = limits or age_limits(model)
    return max(0, max(_end_age(s) - limits[s["compound"]] for s in strategy["stints"]))


# ---------------------------------------------------------------- pit loss
def estimate_pit_loss(all_laps, window=4, min_ref=4):
    """Time lost per stop: in-lap + out-lap minus two local reference laps.

    The reference is the median of the driver's green, non-pit laps up to
    `window` laps before the in-lap and after the out-lap. Uses every driver.
    """
    laps = _with_seconds(all_laps)
    rows = []
    for drv, d in laps.groupby("Driver"):
        d = d.set_index("LapNumber").sort_index()
        for s in d.index[d["PitInTime"].notna()]:
            s = int(s)
            if s <= 1 or s + 1 not in d.index or pd.isna(d.loc[s + 1, "PitOutTime"]):
                continue
            inl, outl = d.loc[s], d.loc[s + 1]
            if str(inl["TrackStatus"]) != GREEN or str(outl["TrackStatus"]) != GREEN:
                continue
            ref_idx = list(range(s - window, s)) + list(range(s + 2, s + 2 + window))
            ref = d.loc[d.index.intersection(ref_idx)]
            ref = ref[(ref["TrackStatus"].astype(str) == GREEN)
                      & ref["PitInTime"].isna() & ref["PitOutTime"].isna()]["LapTime_s"].dropna()
            if len(ref) < min_ref or pd.isna(inl["LapTime_s"]) or pd.isna(outl["LapTime_s"]):
                continue
            rows.append({"Driver": drv, "InLap": s, "In_s": inl["LapTime_s"],
                         "Out_s": outl["LapTime_s"], "Ref_s": ref.median(),
                         "Loss_s": inl["LapTime_s"] + outl["LapTime_s"] - 2 * ref.median()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- validation
def validate(strategy, model, k, all_laps, fit_laps=None):
    """Actual vs predicted lap times for the strategy the driver really ran."""
    d = _with_seconds(all_laps[all_laps["Driver"] == strategy["driver"]]).set_index("LapNumber")
    pred = predict_laps(strategy, model, k).set_index("LapNumber")
    t = pred.join(d[["LapTime_s", "TrackStatus"]], how="left")
    t["Pit"] = _is_pit_lap(d).reindex(t.index, fill_value=False).to_numpy()
    t["Green"] = (t["TrackStatus"].astype(str) == GREEN).to_numpy()
    in_fit = set(fit_laps["LapNumber"].astype(int)) if fit_laps is not None else set()
    t["InFit"] = t.index.isin(in_fit)
    t["Resid_s"] = t["LapTime_s"] - t["Pred_s"]

    def kind(r):
        if r.name == 1:
            return "lap 1"
        if r["Pit"]:
            return "pit"
        if not r["Green"]:
            return "not green"
        return "fit" if r["InFit"] else "green, not fitted"

    t["Kind"] = t.apply(kind, axis=1)
    fit = t[t["Kind"] == "fit"]
    other = t[t["Kind"] == "green, not fitted"]
    summary = {
        "rmse_fit_s": float(np.sqrt((fit["Resid_s"] ** 2).mean())) if len(fit) else np.nan,
        "n_fit": len(fit),
        "mean_resid_not_fitted_s": float(other["Resid_s"].mean()) if len(other) else np.nan,
        "n_not_fitted": len(other),
        "mean_resid_by_stint": fit.groupby("Stint")["Resid_s"].mean().round(3).to_dict(),
        "n_not_green": int((t["Kind"] == "not green").sum()),
    }
    return t.reset_index(), summary


# ---------------------------------------------------------------- what-ifs
def shift_curves(strategy, models, k, pit_loss, max_shift=8, min_stint=5):
    """Move one stop at a time by -max_shift..+max_shift laps; delta vs the actual stops.

    `models`: point model first, then bootstrap models (for the interval).
    Tyre sets (start ages) are kept as raced.
    """
    point, boots = models[0], models[1:]
    stops = stops_of(strategy)
    comps = compounds_of(strategy)
    ages = [s["start_age"] for s in strategy["stints"]]

    def times(m, strat):
        return race_time(strat, m, k, pit_loss)

    base_t = [times(m, strategy) for m in models]
    limits = age_limits(point, strategy)
    rows = []
    for i in range(len(stops)):
        for sh in range(-max_shift, max_shift + 1):
            new = stops.copy()
            new[i] += sh
            if any(b <= a for a, b in zip([0] + new, new + [strategy["n_laps"]])):
                continue
            alt = make_strategy(strategy["n_laps"], new, comps, ages, strategy["driver"])
            if not is_valid(alt, min_stint):
                continue
            deltas = np.array([times(m, alt) - bt for m, bt in zip(models, base_t)])
            rows.append({"Stop": i + 1, "Shift": sh, "StopLap": new[i], "Delta_s": deltas[0],
                         "CI_low": np.percentile(deltas[1:], 2.5) if boots else np.nan,
                         "CI_high": np.percentile(deltas[1:], 97.5) if boots else np.nan,
                         "Extrapolated_laps": extrapolation(alt, point, limits)})
    return pd.DataFrame(rows)


def stop_grid(strategy, model, k, pit_loss, min_stint=5, max_extrap=None):
    """Two-stop grid with the raced compounds: delta vs actual for every (stop1, stop2).

    Cells that run a tyre more than `max_extrap` laps past the trusted age are left empty.
    """
    if len(strategy["stints"]) != 3:
        raise ValueError("stop_grid needs a two-stop strategy")
    n = strategy["n_laps"]
    comps = compounds_of(strategy)
    ages = [s["start_age"] for s in strategy["stints"]]
    base_t = race_time(strategy, model, k, pit_loss)
    limits = age_limits(model, strategy)
    grid = pd.DataFrame(np.nan, index=range(1, n), columns=range(1, n))
    for s1 in range(min_stint, n):
        for s2 in range(s1 + min_stint, n - min_stint + 1):
            alt = make_strategy(n, [s1, s2], comps, ages)
            if max_extrap is not None and extrapolation(alt, model, limits) > max_extrap:
                continue
            grid.loc[s1, s2] = race_time(alt, model, k, pit_loss) - base_t
    grid.index.name, grid.columns.name = "Stop1", "Stop2"
    return grid


def best_strategies(strategy, models, k, pit_loss, n_stops=(1, 2), compounds=None,
                    min_stint=5, max_extrap=5, keep_first=True, top=5):
    """Search stop laps and compound orders; return the fastest per number of stops.

    By default only the compounds the driver raced are used: the model for the
    others is borrowed from the field and the team's available sets are unknown.
    New stints start on new tyres (age 1); the first stint keeps the raced tyre set.
    Strategies that run a tyre more than `max_extrap` laps past the oldest age in
    the data are discarded (the degradation line is not trusted that far).
    """
    point, boots = models[0], models[1:]
    n = strategy["n_laps"]
    first = strategy["stints"][0]
    compounds = compounds or sorted(set(compounds_of(strategy)))
    base_t = [race_time(strategy, m, k, pit_loss) for m in models]
    limits = age_limits(point, strategy)
    out = []
    for ns in n_stops:
        found = []
        for seq in product(compounds, repeat=ns + 1):
            if keep_first and seq[0] != first["compound"]:
                continue
            ages = [first["start_age"] if seq[0] == first["compound"] else 1] + [1] * ns
            for stops in combinations(range(min_stint, n - min_stint + 1), ns):
                alt = make_strategy(n, stops, list(seq), ages, strategy["driver"])
                if not is_valid(alt, min_stint):
                    continue
                ex = extrapolation(alt, point, limits)
                if ex > max_extrap:
                    continue
                found.append((race_time(alt, point, k, pit_loss) - base_t[0], alt, ex))
        found.sort(key=lambda x: x[0])
        for delta, alt, ex in found[:top]:
            ds = np.array([race_time(alt, m, k, pit_loss) - bt for m, bt in zip(boots, base_t[1:])])
            out.append({"Stops": ns, "Strategy": describe(alt), "Delta_s": delta,
                        "CI_low": np.percentile(ds, 2.5) if len(ds) else np.nan,
                        "CI_high": np.percentile(ds, 97.5) if len(ds) else np.nan,
                        "Extrapolated_laps": ex, "_strategy": alt})
    return pd.DataFrame(out)


def apply_stops(strategy, other):
    """`strategy`'s driver and first tyre set, with `other`'s stop laps and compounds."""
    first = strategy["stints"][0]
    comps = compounds_of(other)
    ages = [first["start_age"] if comps[0] == first["compound"] else 1]
    ages += [s["start_age"] for s in other["stints"][1:]]
    stops = [s for s in stops_of(other) if s < strategy["n_laps"]]
    return make_strategy(strategy["n_laps"], stops, comps[:len(stops) + 1], ages[:len(stops) + 1],
                         strategy["driver"])
