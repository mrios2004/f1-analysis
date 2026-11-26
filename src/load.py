import fastf1


def load_session(year, gp, session_type="R", cache_dir="cache"):
    fastf1.Cache.enable_cache(cache_dir)
    session = fastf1.get_session(year, gp, session_type)
    session.load()
    return session