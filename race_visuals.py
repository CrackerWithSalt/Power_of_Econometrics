"""Horse-race visuals for the app: an animated race replay and a podium.

Each model is a horse. On every forecast day a horse gains ground when its
loss is smaller than the field's average loss that day, and loses ground when
it is bigger. The replay shows how the lead changed over the forecast period.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

NAMES = {"gjr": "GJR-GARCH-t", "garchN": "GARCH(1,1)", "hist": "Historical avg",
         "ma": "Moving avg", "ols": "OLS", "arma": "ARMA", "arimax": "ARIMAX",
         "zero": "Zero", "mean": "Historical mean"}
COLOURS = ["#FCA311", "#14213D", "#5B7DB1", "#000000", "#A9B0BF"]   # app palette (lanes, shown pale)
MEDALS = ["🥇", "🥈", "🥉"]


def daily_losses(fc, h, horses, loss_fn):
    """One column of daily losses per horse, indexed by the forecast date."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    losses = pd.DataFrame({m: loss_fn(d[f"actual_h{h}"], d[f"{m}_h{h}"]) for m in horses})
    losses.index = d["date"]
    return losses


def race_positions(losses, n_frames=60):
    """See module docstring. Works for any frequency (dates come from `losses`)."""
    """losses: table with one column of daily losses per horse.
    Returns a long table: frame, date, horse, position on the track."""
    gain = (losses.mean(axis=1).values[:, None] - losses.values).cumsum(axis=0)
    lead = np.abs(gain[-1]).max()
    scale = 10 / lead if lead > 0 else 1.0            # biggest final lead = 10 units
    steps = np.linspace(0, len(losses) - 1, n_frames).round().astype(int)
    rows = []
    for k, t in enumerate(steps):
        for j, horse in enumerate(losses.columns):
            rows.append({"frame": k, "date": losses.index[t].date(), "horse": horse,
                         "lane": j, "x": 100 * t / (len(losses) - 1) + scale * gain[t, j],
                         "ground_gained": gain[t, j]})
    return pd.DataFrame(rows)


def race_figure(pos, title, names=None):
    """Animated track: press Start to watch the race (it runs in the browser).
    `names` overrides the display names in NAMES (e.g. {"ma": "13-week avg"})."""
    NAMES_ = {**NAMES, **(names or {})}
    horses = list(pos["horse"].unique())
    x_max = pos["x"].max() + 10

    def traces(k):
        d = pos[pos["frame"] == k]
        return [go.Scatter(x=d["x"], y=d["lane"], mode="text", text=["🏇"] * len(d),
                           textfont={"size": 34},
                           hovertext=[f"{NAMES_.get(hh, hh)}: ground gained {g:.2f}"
                                      for hh, g in zip(d["horse"], d["ground_gained"])],
                           hoverinfo="text", showlegend=False)]

    n = pos["frame"].max()
    fig = go.Figure(data=traces(0),
                    frames=[go.Frame(data=traces(k), name=str(k)) for k in range(n + 1)])
    for j, horse in enumerate(horses):                # coloured lanes
        fig.add_hrect(y0=j - 0.5, y1=j + 0.5, fillcolor=COLOURS[j % len(COLOURS)],
                      opacity=0.16, line_width=0)
    fig.add_vline(x=pos.loc[pos["frame"] == n, "x"].max() + 5, line_width=4,
                  line_dash="dot", line_color="#14213D", annotation_text="FINISH",
                  annotation_font_color="#14213D")
    fig.update_layout(
        title={"text": title, "x": 0.5}, height=150 + 70 * len(horses),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font={"color": "#14213D"},
        xaxis={"range": [x_max, -12], "showticklabels": False, "showgrid": False,
               "zeroline": False, "title": "← direction of the race"},
        yaxis={"tickvals": list(range(len(horses))),
               "ticktext": [NAMES_.get(hh, hh) for hh in horses], "showgrid": False,
               "zeroline": False, "automargin": True,
               "range": [len(horses) - 0.4, -0.6]},          # first horse on top
        margin={"l": 10, "r": 10, "t": 50, "b": 90},
        updatemenus=[{"type": "buttons", "x": 0, "y": -0.12, "xanchor": "left",
                      "yanchor": "top", "bgcolor": "#FCA311", "showactive": False, "bordercolor": "#14213D",
                      "font": {"color": "#000000"},
                      "buttons": [{"label": "▶ Start the race", "method": "animate",
                                   "args": [None, {"frame": {"duration": 90, "redraw": True},
                                                   "transition": {"duration": 60},
                                                   "fromcurrent": False}]}]}],
        sliders=[{"steps": [{"label": str(d), "method": "animate",
                             "args": [[str(k)], {"mode": "immediate",
                                                 "frame": {"duration": 0, "redraw": True}}]}
                            for k, d in enumerate(pos.groupby("frame")["date"].first())],
                  "currentvalue": {"prefix": "Race date: "}, "x": 0.25, "len": 0.75,
                  "y": -0.05}])
    return fig


def podium(board, loss, names=None):
    """Markdown ranking of every horse by its average loss (lowest wins)."""
    NAMES_ = {**NAMES, **(names or {})}
    ranked = board[loss].sort_values()
    lines = []
    for i, (horse, value) in enumerate(ranked.items()):
        badge = MEDALS[i] if i < 3 else f"{i + 1}."
        lines.append(f"{badge} **{NAMES_.get(horse, horse)}**: {loss} {value:.4f}")
    margin = 100 * (ranked.iloc[-1] / ranked.iloc[0] - 1)
    lines.append(f"\nFirst to last: {margin:.2f}% difference in average {loss}"
                 + (" (a photo finish!)" if margin < 1 else ""))
    return "  \n".join(lines)
