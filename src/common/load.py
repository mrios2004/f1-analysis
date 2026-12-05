import os
import warnings

import fastf1

_CACHE_READY = False


def _setup_cache(cache_dir):
    global _CACHE_READY
    if _CACHE_READY:
        return
    os.makedirs(cache_dir, exist_ok=True)
    try:
        fastf1.Cache.configure(cache_dir=cache_dir)
    except (TypeError, AttributeError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            fastf1.Cache.enable_cache(cache_dir)
    _CACHE_READY = True


def load_session(year, gp, session_type="R", cache_dir="cache", quiet=True):
    _setup_cache(cache_dir)
    if quiet:
        fastf1.set_log_level("WARNING")
    session = fastf1.get_session(year, gp, session_type)
    session.load()
    return session