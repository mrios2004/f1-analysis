import matplotlib.pyplot as plt

COLOR_A = "#ff3333"
COLOR_B = "#aaaaaa"
COLOR_SECTOR = "#00d5ff"


def plot_telemetry(df, a, b, corners=None, sectors=None, title=None):
    """Seis paneles sobre la distancia: velocidad, acelerador, freno, marcha, RPM y delta de tiempo.

    corners: DataFrame con Number y Distance (líneas blancas finas con el número de curva).
    sectors: [fin de S1, fin de S2] en metros (líneas discontinuas cian con las etiquetas S1, S2 y S3).
    """
    panels = [
        ("Speed", "Velocidad (km/h)", "line"),
        ("Throttle", "Acelerador (%)", "line"),
        ("Brake", "Freno (on/off)", "step"),
        ("nGear", "Marcha", "step"),
        ("RPM", "RPM", "line"),
    ]
    ratios = [3, 1.3, 0.8, 1.3, 1.5, 1.5]

    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(
            len(panels) + 1, 1, figsize=(12, 13), sharex=True,
            gridspec_kw={"height_ratios": ratios},
        )

        for ax, (ch, ylabel, kind) in zip(axes[:-1], panels):
            for name, color, ls in ((a, COLOR_A, "-"), (b, COLOR_B, "--")):
                y = df[f"{ch}_{name}"]
                if kind == "step":
                    ax.step(df["Distance"], y, where="post", color=color, linestyle=ls,
                            linewidth=1.2, label=name)
                else:
                    ax.plot(df["Distance"], y, color=color, linestyle=ls,
                            linewidth=1.2, label=name)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        axes[0].legend(loc="lower left")

        ax_d = axes[-1]
        ax_d.plot(df["Distance"], df["Delta"], color="#ffd12e")
        ax_d.axhline(0, color="white", linewidth=0.8)
        ax_d.set_ylabel(f"Delta {b} - {a} (s)")
        ax_d.set_xlabel("Distancia (m)")
        ax_d.grid(alpha=0.25)

        if corners is not None:
            for _, c in corners.iterrows():
                for ax in axes:
                    ax.axvline(c["Distance"], color="white", alpha=0.15, linewidth=0.8)
                axes[0].text(c["Distance"], axes[0].get_ylim()[1], f"{int(c['Number'])}",
                             ha="center", va="top", fontsize=8, alpha=0.7)

        if sectors is not None:
            for xs in sectors:
                for ax in axes:
                    ax.axvline(xs, color=COLOR_SECTOR, linestyle="--", linewidth=1.3, alpha=0.85)
            edges = [0.0, *sectors, df["Distance"].max()]
            for i in range(3):
                ax_d.text((edges[i] + edges[i + 1]) / 2, 0.88, f"S{i + 1}",
                          transform=ax_d.get_xaxis_transform(), ha="center", va="top",
                          color=COLOR_SECTOR, fontsize=11, fontweight="bold")

        axes[0].set_title(title or f"Vuelta rápida: {a} vs {b}")
        fig.tight_layout()
        return fig
