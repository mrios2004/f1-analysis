# Teammate Pace & Telemetry Analysis

A Python toolkit to compare two drivers of the same team using public F1 timing and telemetry data ([FastF1](https://docs.fastf1.dev/)). Same car, same weekend, so most of the difference comes from the driver, the tyres, the fuel load and the traffic. The hard part is separating those causes, and that is what this project tries to do, with honest uncertainty on every number.

> **Status: work in progress.** Race pace and degradation, qualifying lap comparison, delta calibration and braking-zone analysis are done. A strategy simulator is next (see [Roadmap](#roadmap)).

## What it does

**Race (pace and degradation)**
- Keeps only valid, representative laps (no in/out laps, no safety car or yellow flags, only accurate timings) and flags laps in **dirty air**.
- Estimates the **per-lap pace gain** (fuel burn + track evolution) from the whole field instead of assuming a value.
- Measures **tyre degradation per stint** with bootstrap confidence intervals.
- Compares both drivers **at equal tyre age** over a window of laps, with a sensitivity analysis of the assumptions.

**Qualifying (fastest-lap comparison)**
- Picks each driver's fastest lap **within the same qualifying phase** (Q1/Q2/Q3) and reports tyre, tyre age and weather for each lap.
- Aligns both laps on a common distance grid: speed, throttle, brake, gear, RPM and cumulative time delta.
- Marks sector boundaries and **calibrates the telemetry delta to the official sector times**, so the delta at the end of every sector matches the timing exactly.
- Splits the lap into **braking zones** and, for each one, separates time lost on entry and on exit, braking point, minimum speed and throttle application.
- Exports a static figure for the README and an **interactive Plotly figure** (hover shows every channel at the same distance).

## Case study: Bahrain GP 2024, Alonso vs Stroll

### Part 1: race pace and degradation

All figures use clean-air laps and a per-lap effect of 0.067 s (estimated from 701 laps of 20 drivers, 95% CI 0.063-0.072).

**Stint 2 (hard): Stroll degrades clearly more.**

| | Degradation (s/lap) | Laps used |
|---|---|---|
| Alonso | 0.065 | 21 |
| Stroll | 0.142 | 11 |

The difference is **0.077 s/lap** (95% bootstrap CI 0.037-0.116, which does not include zero). It holds with and without the traffic filter and does not depend on the per-lap effect assumed, because both stints shift by the same amount when that value changes.

**Stint 3 (hard): no distinguishable difference.** Alonso 0.095 s/lap [0.064-0.154], Stroll 0.091 s/lap [0.083-0.103]. The intervals overlap almost completely and the order flips depending on the traffic filter, so I do not claim a difference.

**Laps 43-57 (hard, clean air): about 0.5 s/lap in favour of Alonso.** The raw gap is 1.71 s/lap. Stroll's tyres were about 13 laps older; correcting with his own stint-3 degradation (0.091 s/lap) leaves **about 0.51 s/lap** (0.35-0.62 s from the uncertainty of the slope alone). Across the 95% CI of the per-lap effect, the remainder moves between 0.45 and 0.57 s. This does not mean "Alonso is 0.5 s better": the remainder also contains set-up, tyre set, residual traffic and track evolution.

### Part 2: qualifying, fastest laps in Q2

The common phase chosen automatically was Q2. Both laps were set on **new soft tyres (age 2)**, about 36 s apart in session time, with the same weather record (1.4 m/s wind, 18.0 °C air, 21.2 °C track).

| | Lap | Time | Tyre |
|---|---|---|---|
| Alonso | 10 | 1:29.801 | Soft, new |
| Stroll | 11 | 1:30.200 | Soft, new |

Gap: **+0.399 s** for Stroll. Official sector times (Stroll minus Alonso):

| Sector | Delta (s) |
|---|---|
| S1 | -0.259 (Stroll faster) |
| S2 | +0.338 |
| S3 | +0.320 |

Stroll gains time in sector 1 and loses it in sectors 2 and 3. Braking zones, from the telemetry delta calibrated to the official sector times (sector totals are exact; the split between zones inside a sector is still approximate, see limitations):

| Zone | Corners | Delta (s, calibrated) | Min speed ALO / STR (km/h) | STR braking point vs ALO |
|---|---|---|---|---|
| 1 | 1-3 | -0.15 | 63 / 69 | same point |
| 4 | 8 | +0.25 | 77 / 71 | 21 m earlier |
| 6 | 11-12 | +0.17 | 160 / 150 | 14 m earlier |
| 8 | 14-15 | +0.19 | 132 / 124 | 7 m earlier |

Stroll carries more speed through turns 1-3 and less through 8, 11-12 and 14-15, which is where most of his deficit is. He also brakes 7-25 m earlier than Alonso in six of the eight zones (turn 13 is excluded: the brake signal flickers there and the detection is unreliable). Throttle application (distance from the minimum-speed point to 50% throttle) is similar for both drivers, so the deficit comes from corner entry and minimum speed rather than from getting back on the power. I do not claim whether this is driving style, set-up or fuel load; the data cannot separate them.

### Figures

Generated in `output/` (file names include the race and the qualifying phase):

![Race pace](output/bahrain_grand_prix_2024_pace.png)
![Pace by tyre age](output/bahrain_grand_prix_2024_pace_tyre_age.png)
![Degradation per stint](output/bahrain_grand_prix_2024_degradation.png)
![Gap breakdown, laps 43-57](output/bahrain_grand_prix_2024_window_gap.png)
![Q2 telemetry comparison](output/bahrain_grand_prix_2024_telemetry_Q2.png)
![Time per braking zone](output/bahrain_grand_prix_2024_corners_Q2.png)

The interactive version is saved as `output/bahrain_grand_prix_2024_telemetry_Q2.html`. GitHub does not render HTML files; download it and open it in a browser.

## Method

1. **Lap selection (race).** FastF1 laps without pit in/out laps, with track status "1" (green flag) and `IsAccurate`. Within each stint, laps more than 1 s above the stint median are dropped.
2. **Dirty air.** A lap is flagged when the car that crossed the line just before (any driver) was less than 1.5 s ahead at the finish line. A cheap proxy based on lap timing only.
3. **Per-lap effect `k`.** Pooled least squares over all drivers' clean-air laps: `lap time = base(driver, compound) + degradation(compound) x tyre age + gamma x lap number`, with `k = -gamma`. It assumes each driver has the same base pace on a given compound across stints. CI from bootstrapping drivers (1,000 resamples).
4. **Degradation per stint.** Linear regression of fuel-corrected lap time against tyre age, minimum 8 laps. 95% CI from 2,000 bootstrap resamples. Stint comparison by bootstrapping the difference of slopes (5,000 resamples).
5. **Window comparison.** Both drivers on the same compound and lap range, corrected for the tyre-age gap with the older-tyre driver's own degradation slope.
6. **Qualifying lap selection.** `split_qualifying_sessions()` separates Q1/Q2/Q3; the last phase in which both drivers set a valid time is used. Deleted laps are excluded by FastF1's fastest-lap selection.
7. **Distance alignment.** Distance is integrated from speed, the second lap is rescaled to the first one's length, and all channels are interpolated on a 1,500-point grid (about 3.6 m per point). Brake and gear are held as steps, not interpolated.
8. **Sector boundaries.** The distance at which each official sector time is reached, averaged over both drivers.
9. **Delta calibration.** Within each sector, the telemetry delta is corrected with a linear term so that its value at the sector boundary equals the official sector delta. After calibration the lap total matches the official 0.399 s exactly.
10. **Braking zones.** A zone starts when the reference driver starts braking (brake events shorter than 20 m are ignored and starts closer than 120 m are merged) and ends where the next one starts, so zones cover the whole lap without overlapping. Entry/exit is split at the reference driver's minimum speed.

### Tested and rejected: alignment by track position (X/Y)

I also tried aligning the laps by track position instead of integrated distance: building a reference line from X/Y coordinates and projecting both laps onto it. It was worse: the sector errors against the official times were larger and the delta was noisier, because the position data is sparse and itself interpolated. The code is kept in `src/delta.py` (`align="xy"`) for reference, but the default is `align="distance"` plus calibration.

## Limitations

- **Small samples (race).** Stints have 11-25 clean laps, so intervals are wide. Bootstrap intervals assume independent laps, which is optimistic.
- **`k` mixes fuel burn and track evolution.** The model cannot separate them.
- **Linear degradation.** A straight line hides any tyre cliff.
- **Telemetry resolution.** Car data arrives at only a few samples per second, brake is on/off without pressure, and **there is no steering angle in the public feed**.
- **Delta accuracy.** Distance comes from integrating speed, which drifts. Before calibration the telemetry delta summed to 0.52 s against the official 0.40 s, with sector errors of 0.02-0.09 s. Calibration makes the sector totals exact, but the linear correction only redistributes the error inside each sector, so zone values are still approximate: differences smaller than about 0.05 s per zone are not meaningful, and distances are quantised at about 3.6 m.
- **Uncontrolled factors in qualifying.** Fuel load, engine mode, tow and the exact track state are not in the data. One pair of laps does not describe the drivers in general.
- **Confounders in the race.** Set-up, tyre set condition and strategy are not modelled.
- **One weekend.** Nothing generalises to other races without repeating the analysis.

## Project structure

```
.
├── run.py                  # entry point: parameters at the top, prints tables, saves figures
├── requirements.txt
├── output/                 # generated figures
└── src/
    ├── load.py             # load a session through FastF1 (cache configured once)
    ├── clean.py            # lap filtering
    ├── traffic.py          # dirty-air flag
    ├── pace.py             # per-lap effect, degradation, stint and window comparisons
    ├── plots.py            # race figures
    ├── delta.py            # lap selection by phase, distance alignment, sectors, calibration, driving style
    ├── corners.py          # braking-zone analysis
    ├── telemetry_plots.py  # static telemetry figure
    └── interactive.py      # interactive Plotly figure
```

## Getting started

Python 3.12 is recommended (some scientific packages lag behind the newest Python releases).

```bash
pip install -r requirements.txt
python run.py
```

Edit the parameters at the top of `run.py` (`YEAR`, `GP`, `DRIVERS`, `WINDOW`, `COMPARE`, `DELTA_SESSION`, `DELTA_PHASE`, ...) to analyse another race or pair of drivers. The window and stints are chosen by hand from the degradation table, so they must be reviewed for each new race.

FastF1 caches downloads in `cache/` (not tracked by git). Recent FastF1 versions may ask you to sign in with an F1TV account (Access plan or higher); see the [FastF1 authentication docs](https://docs.fastf1.dev/api_reference/accounts_auth.html). The first run is slow because it downloads the sessions.

## Roadmap

- [x] Lap cleaning and dirty-air flag
- [x] Per-lap effect estimated from the whole field
- [x] Degradation per stint with bootstrap intervals
- [x] Equal-tyre-age comparison with sensitivity analysis
- [x] Fastest-lap comparison by distance, within the same qualifying phase
- [x] Sector check against official times
- [x] Braking-zone analysis and interactive figure
- [x] Calibrate the telemetry delta to the official sector times
- [x] Align laps by track position (X/Y): tested, less accurate than integrated distance (kept as an option)
- [ ] Strategy simulation using the fitted degradation model
- [ ] Lateral acceleration and friction circle estimated from position data
- [ ] One-command report for any pair of drivers

## Data and disclaimer

Timing and telemetry data come from the Formula 1 live timing feed through FastF1. This is an independent educational project, not affiliated with Formula 1 or any team, and this repository does not redistribute the data.

## Author

Manuel Ríos Rodríguez, Computer Engineering student and MSc in Competition Engineering student (Campos Racing).
