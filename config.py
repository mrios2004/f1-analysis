"""Parámetros compartidos por todos los análisis."""

YEAR = 2024
GP = "Bahrain Grand Prix"
DRIVERS = ["ALO", "STR"]

OUT_DIR = "output"
SHOW_PLOTS = True        # abre las figuras de matplotlib al terminar


def session_label(session, year=YEAR):
    """Título legible y slug para nombres de archivo, sacados del propio evento."""
    label = f"{session.event['EventName']} {year}"
    return label, label.lower().replace(" ", "_")
