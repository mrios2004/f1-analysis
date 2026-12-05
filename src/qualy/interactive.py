import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLOR_A = "#ff3333"
COLOR_B = "#b0b0b0"
COLOR_DELTA = "#ffd12e"
COLOR_SECTOR = "#00d5ff"

# canal, etiqueta del eje, etiqueta en el tooltip, formato en el tooltip, forma de la línea
PANELS = [
    ("Speed", "Velocidad (km/h)", "Velocidad", "%{y:.0f} km/h", "linear"),
    ("Throttle", "Acelerador (%)", "Acelerador", "%{y:.0f} %", "linear"),
    ("Brake", "Freno", "Freno", None, "hv"),
    ("nGear", "Marcha", "Marcha", "%{y:.0f}", "hv"),
    ("RPM", "RPM", "RPM", "%{y:.0f} rpm", "linear"),
]
ROW_HEIGHTS = [3, 1.3, 0.8, 1.3, 1.5, 1.5]


def fmt_laptime(seconds):
    """89.542 -> '1:29.542'."""
    m, s = divmod(float(seconds), 60)
    return f"{int(m)}:{s:06.3f}"


def plot_telemetry_interactive(df, a, b, info, corners=None, sectors=None, title=None):
    """Versión interactiva de la comparación: tooltip unificado por distancia, zoom y cursor vertical.

    info: el diccionario que devuelve compare_fastest (tiempos de vuelta, neumáticos, fase).
    """
    t_a, t_b = info["lap_time_a"], info["lap_time_b"]
    names = {a: f"{a} {fmt_laptime(t_a)}", b: f"{b} {fmt_laptime(t_b)}"}
    styles = {a: dict(color=COLOR_A, dash="solid"), b: dict(color=COLOR_B, dash="dash")}
    last = len(PANELS) + 1

    fig = make_subplots(rows=last, cols=1, shared_xaxes=True,
                        vertical_spacing=0.025, row_heights=ROW_HEIGHTS)

    for row, (ch, axis_label, hover_label, fmt, shape) in enumerate(PANELS, start=1):
        for drv in (a, b):
            y = df[f"{ch}_{drv}"]
            extra = {}
            if ch == "Brake":
                extra["customdata"] = np.where(y.to_numpy() > 0.5, "ON", "OFF")
                template = f"{drv} · {hover_label}: %{{customdata}}<extra></extra>"
            else:
                template = f"{drv} · {hover_label}: {fmt}<extra></extra>"
            fig.add_trace(
                go.Scatter(
                    x=df["Distance"], y=y, mode="lines",
                    line=dict(width=1.6, shape=shape, **styles[drv]),
                    name=names[drv], legendgroup=drv, showlegend=(row == 1),
                    hovertemplate=template, **extra,
                ),
                row=row, col=1,
            )
        fig.update_yaxes(title_text=axis_label, row=row, col=1)

    fig.add_trace(
        go.Scatter(
            x=df["Distance"], y=df["Delta"], mode="lines",
            line=dict(color=COLOR_DELTA, width=1.8),
            name=f"Delta {b} - {a}", showlegend=False,
            hovertemplate=f"Delta {b} - {a}: %{{y:+.3f}} s<extra></extra>",
        ),
        row=last, col=1,
    )
    fig.add_hline(y=0, line_color="white", line_width=0.8, row=last, col=1)
    fig.update_yaxes(title_text=f"Delta {b} - {a} (s)", row=last, col=1)
    fig.update_xaxes(title_text="Distancia (m)", row=last, col=1)
    fig.update_yaxes(dtick=1, row=4, col=1)                       # marchas enteras
    fig.update_yaxes(tickvals=[0, 1], range=[-0.1, 1.1], row=3, col=1)

    if corners is not None:
        for _, c in corners.iterrows():
            for row in range(1, last + 1):
                fig.add_vline(x=c["Distance"], line_color="white", line_width=0.8,
                              opacity=0.15, row=row, col=1)
            fig.add_annotation(x=c["Distance"], y=0.98, xref="x", yref="y domain",
                               text=f"{int(c['Number'])}", showarrow=False, yanchor="top",
                               font=dict(size=10, color="#bbbbbb"))

    if sectors is not None:
        for xs in sectors:
            for row in range(1, last + 1):
                fig.add_vline(x=xs, line_color=COLOR_SECTOR, line_width=1.3,
                              line_dash="dash", opacity=0.85, row=row, col=1)
        edges = [0.0, *sectors, float(df["Distance"].max())]
        for i in range(3):
            fig.add_annotation(x=(edges[i] + edges[i + 1]) / 2, y=0.9,
                               xref=f"x{last}", yref=f"y{last} domain",
                               text=f"S{i + 1}", showarrow=False, yanchor="top",
                               font=dict(size=13, color=COLOR_SECTOR))

    head = (f"{a}: {fmt_laptime(t_a)} (vuelta {info['lap_a']}, {info['tyres'][a]}) · "
            f"{b}: {fmt_laptime(t_b)} (vuelta {info['lap_b']}, {info['tyres'][b]}) · "
            f"Δ {t_b - t_a:+.3f} s [{info['phase']}]")
    fig.update_layout(
        template="plotly_dark",
        height=1050,
        hovermode="x unified",
        title=dict(text=f"{title or 'Vuelta rápida'}<br><sup>{head}</sup>", x=0.01),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        margin=dict(t=130, l=70, r=30, b=60),
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor",
                     spikethickness=1, spikecolor="#888888")
    return fig
