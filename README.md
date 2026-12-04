# Teammate Pace & Tyre Degradation Analysis

A Python toolkit to compare two drivers of the same team using public F1 timing data ([FastF1](https://docs.fastf1.dev/)). Same car, same race, so most of the difference comes from the driver, the tyres, the fuel load and the traffic. The hard part is separating those causes, and that is what this project tries to do, with honest uncertainty on every number.

> **Status: work in progress.** Pace and degradation analysis is done. Fastest-lap delta by distance and corner-by-corner analysis are next (see [Roadmap](#roadmap)).

## What it does

- Loads a race session and keeps only valid, representative laps (no in/out laps, no safety car or yellow flags, only accurate timings).
- Flags laps in **dirty air** using the gap to the car that crossed the line just before.
- Estimates the **per-lap pace gain** (fuel burn + track evolution) from the whole field, instead of assuming a value.
- Measures **tyre degradation per stint** (seconds lost per lap of tyre age) with bootstrap confidence intervals.
- Compares both drivers **at equal tyre age** over a window of laps, with a sensitivity analysis of the assumptions.

## Case study: Bahrain GP 2024, Alonso vs Stroll

Both drivers ran two-stop races, with the hard tyre in their last two stints. All figures below use clean-air laps and a per-lap effect of 0.067 s (estimated from 701 laps of 20 drivers, 95% CI 0.063-0.072).

### 1. Stint 2 (hard): Stroll degrades clearly more

| | Degradation (s/lap) | Laps used |
|---|---|---|
| Alonso | 0.065 | 21 |
| Stroll | 0.142 | 11 |

The difference is **0.077 s/lap** (95% bootstrap CI 0.037-0.116, so it does not include zero). It holds with and without the traffic filter, and it does not depend on the per-lap effect assumed, because both stints shift by the same amount when that value changes.

### 2. Stint 3 (hard): no distinguishable difference

Alonso 0.095 s/lap [0.064-0.154], Stroll 0.091 s/lap [0.083-0.103]. The intervals overlap almost completely and the order flips depending on the traffic filter, so I do not claim a difference here.

### 3. Laps 43-57 (hard, clean air): about 0.5 s/lap in favour of Alonso

| | Laps used | Mean lap time | Mean tyre age |
|---|---|---|---|
| Alonso | 13 | 94.97 s | 9.8 laps |
| Stroll | 15 | 96.68 s | 23.0 laps |

- Raw gap: **1.71 s/lap**.
- Stroll's tyres were about 13 laps older. Using his own stint-3 degradation (0.091 s/lap), tyre age explains **1.20 s**.
- What remains: **about 0.51 s/lap** for Alonso (0.35-0.62 s from the uncertainty of the degradation slope alone).
- Sensitivity to the per-lap effect: across its 95% CI the remainder moves between 0.45 and 0.57 s. Alonso stays ahead in every case I tested.

This does **not** mean "Alonso is 0.5 s better". The remainder also contains set-up, tyre set, residual traffic and track evolution differences that this analysis cannot separate.

### Figures

Generated in `output/` (file names include the race, so results for different races do not overwrite each other):

![Race pace](output/bahrain_grand_prix_2024_pace.png)
![Pace by tyre age](output/bahrain_grand_prix_2024_pace_tyre_age.png)
![Degradation per stint](output/bahrain_grand_prix_2024_degradation.png)
![Gap breakdown, laps 43-57](output/bahrain_grand_prix_2024_window_gap.png)

## Method

1. **Lap selection.** FastF1 laps without pit in/out laps, with track status "1" (green flag) and `IsAccurate`. Within each stint, laps more than 1 s above the stint median are dropped.
2. **Dirty air.** A lap is flagged when the car that crossed the line just before (any driver) was less than 1.5 s ahead at the finish line. This is a cheap proxy based on lap timing only, not a continuous gap measurement.
3. **Per-lap effect `k`.** Pooled least squares over all drivers' clean-air laps: `lap time = base(driver, compound) + degradation(compound) x tyre age + gamma x lap number`, with `k = -gamma`. It assumes each driver has the same base pace on a given compound across stints. Confidence interval from bootstrapping drivers (1,000 resamples).
4. **Degradation per stint.** Linear regression of fuel-corrected lap time (`lap time + k x lap number`) against tyre age, minimum 8 laps per stint. 95% CI from 2,000 bootstrap resamples.
5. **Stint comparison.** Bootstrap of the difference between two stint slopes (5,000 resamples).
6. **Window comparison.** Both drivers on the same compound and lap range, corrected for the tyre-age gap using the older-tyre driver's own degradation slope.

## Limitations

- **Small samples.** Stints have 11-25 clean laps, so intervals are wide. Bootstrap intervals assume independent laps, which is optimistic (traffic and track evolution create correlation).
- **`k` mixes fuel burn and track evolution.** The model cannot separate them. For comparisons between drivers on the same laps this is what is wanted, but it should not be read as a pure fuel effect.
- **Linear degradation.** Real tyres can have a "cliff"; a straight line hides it.
- **Traffic is approximate.** Gap at the finish line only; lapped cars count as traffic.
- **Confounders.** Set-up, tyre set condition, engine modes and strategy are not modelled.
- **One race.** Nothing here generalises to other races without repeating the analysis.

## Project structure

```
.
├── run.py            # entry point: parameters at the top, prints tables, saves figures
├── requirements.txt
├── output/           # generated figures
└── src/
    ├── load.py       # load a session through FastF1 (with cache)
    ├── clean.py      # lap filtering
    ├── traffic.py    # dirty-air flag
    ├── pace.py       # fuel/track effect, degradation, stint and window comparisons
    └── plots.py      # figures
```

## Getting started

Python 3.12 is recommended (some scientific packages lag behind the newest Python releases).

```bash
pip install -r requirements.txt
python run.py
```

Edit the parameters at the top of `run.py` (`YEAR`, `GP`, `DRIVERS`, `WINDOW`, `COMPARE`, ...) to analyse another race or pair of drivers. The window and stints are chosen by hand from the degradation table, so they must be reviewed for each new race.

FastF1 caches downloads in `cache/` (not tracked by git). Recent FastF1 versions may ask you to sign in with an F1TV account (Access plan or higher); see the [FastF1 authentication docs](https://docs.fastf1.dev/api_reference/accounts_auth.html). The first run is slow because it downloads the session.

## Roadmap

- [x] Lap cleaning and dirty-air flag
- [x] Per-lap effect estimated from the whole field
- [x] Degradation per stint with bootstrap intervals
- [x] Equal-tyre-age comparison with sensitivity analysis
- [ ] Fastest-lap delta by distance (qualifying and race)
- [ ] Corner-by-corner analysis (braking point, minimum speed, throttle application)
- [ ] Driving-style metrics (full throttle, braking and coasting time)
- [ ] Strategy simulation using the fitted degradation model
- [ ] One-command report for any pair of drivers

## Data and disclaimer

Timing and telemetry data come from the Formula 1 live timing feed through FastF1. This is an independent educational project, not affiliated with Formula 1 or any team, and this repository does not redistribute the data.

## Author

Manuel Ríos Rodríguez, Computer Engineering student and MSc in Competition Engineering student (Campos Racing).
