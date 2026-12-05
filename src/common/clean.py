def clean_laps(session, drivers):
    laps = session.laps.pick_drivers(drivers)
    laps = laps.pick_wo_box()
    laps = laps[laps["TrackStatus"] == "1"]
    laps = laps[laps["IsAccurate"]].copy()
    laps["LapTimeS"] = laps["LapTime"].dt.total_seconds()
    return laps