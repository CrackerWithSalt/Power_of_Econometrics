"""Horse-race visuals for the app: an animated race replay and a results board.

Each model is a horse. On every forecast day a horse gains ground when its
loss is smaller than the field's average loss that day, and loses ground when
it is bigger. The replay shows how the lead changed over the forecast period.
Cosmetic only: nothing here changes a forecast, a loss or a test.
"""
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go

NAMES = {"gjr": "GJR-GARCH-t", "garchN": "GARCH(1,1)", "hist": "Historical avg",
         "ma": "Moving avg", "ols": "OLS", "arma": "ARMA", "arimax": "ARIMAX",
         "zero": "Zero", "mean": "Historical mean"}

# Racehorse names: a pun on how each model forecasts (the model name is always shown too)
HORSES = {"gjr": "Bad News Bolt",       # reacts more to bad news, fat (t) tails
          "garchN": "Old Faithful",     # the classic GARCH(1,1)
          "ma": "Rear-View Mirror",     # only looks at the last 20 days / 13 weeks
          "hist": "Long Memory",        # remembers every day since 2016
          "mean": "Mean Machine",       # historical mean of returns
          "zero": "Nothing Ventured",   # always forecasts 0
          "ols": "Spread Betting",      # bets on the spread and VSTOXX
          "arma": "Echo Chamber",       # listens to its own past returns and errors
          "arimax": "Insider Tip"}      # its own past plus outside information

# Race-day palette
INK, TURF, TURF_2, GOLD, CREAM = "#0B3D2E", "#2E6B3F", "#2A6238", "#C9A227", "#F7F3E8"
SILKS = ["#C9A227", "#8C1C13", "#1F3A5F", "#F7F3E8", "#6A4C93"]   # saddle-cloth colours
SILK_TEXT = ["#3B2B00", "#FFFFFF", "#FFFFFF", "#0B3D2E", "#FFFFFF"]
MEDALS = ["🥇", "🥈", "🥉"]


def horse(key):
    return HORSES.get(key, key)


def daily_losses(fc, h, horses, loss_fn):
    """One column of daily losses per horse, indexed by the forecast date."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    losses = pd.DataFrame({m: loss_fn(d[f"actual_h{h}"], d[f"{m}_h{h}"]) for m in horses})
    losses.index = d["date"]
    return losses


def race_positions(losses, n_frames=60):
    """See module docstring. Works for any frequency (dates come from `losses`).
    losses: table with one column of daily losses per horse.
    Returns a long table: frame, date, horse, position on the track."""
    gain = (losses.mean(axis=1).values[:, None] - losses.values).cumsum(axis=0)
    lead = np.abs(gain[-1]).max()
    scale = 10 / lead if lead > 0 else 1.0            # biggest final lead = 10 units
    steps = np.linspace(0, len(losses) - 1, n_frames).round().astype(int)
    rows = []
    for k, t in enumerate(steps):
        for j, horse_key in enumerate(losses.columns):
            rows.append({"frame": k, "date": losses.index[t].date(), "horse": horse_key,
                         "lane": j, "x": 100 * t / (len(losses) - 1) + scale * gain[t, j],
                         "ground_gained": gain[t, j]})
    return pd.DataFrame(rows)


def _commentary(pos):
    """One line of race commentary per frame: who leads, and lead changes."""
    lines, prev = [], None
    n = pos["frame"].max()
    for k in range(n + 1):
        d = pos[pos["frame"] == k]
        leader = d.loc[d["x"].idxmax(), "horse"]
        date = d["date"].iloc[0]
        if k == 0:
            text = "Under starter's orders..."
        elif k == n:
            text = f"{horse(leader)} crosses the line first!"
        elif leader != prev:
            text = f"{date:%b %Y}: {horse(leader)} takes the lead!"
        else:
            text = f"{date:%b %Y}: {horse(leader)} leads"
        lines.append(text)
        prev = leader
    return lines


def race_figure(pos, title, names=None):
    """Animated turf track: press "They're off" to watch the race (it runs in the
    browser). `names` overrides the model names in NAMES (e.g. {"ma": "13-week avg"})."""
    NAMES_ = {**NAMES, **(names or {})}
    horses = list(pos["horse"].unique())
    n = pos["frame"].max()
    finish = pos.loc[pos["frame"] == n, "x"].max() + 0.5   # the winner's nose is on the line
    x_max = pos["x"].max() + 10
    talk = _commentary(pos)

    def traces(k):
        d = pos[pos["frame"] == k]
        hover = [f"{horse(hh)} ({NAMES_.get(hh, hh)}): ground gained {g:.2f}"
                 for hh, g in zip(d["horse"], d["ground_gained"])]
        cloth = go.Scatter(                            # numbered saddle cloth behind each horse
            x=d["x"] - 2.6, y=d["lane"] + 0.12, mode="markers+text",
            marker={"symbol": "square", "size": 17,
                    "color": [SILKS[j % len(SILKS)] for j in d["lane"]],
                    "line": {"width": 1, "color": INK}},
            text=[str(j + 1) for j in d["lane"]], textposition="middle center",
            textfont={"size": 11, "color": [SILK_TEXT[j % len(SILK_TEXT)] for j in d["lane"]]},
            hovertext=hover, hoverinfo="text", showlegend=False)
        runner = go.Scatter(x=d["x"], y=d["lane"], mode="text", text=["🏇"] * len(d),
                            textfont={"size": 34}, hovertext=hover, hoverinfo="text",
                            showlegend=False)
        return [cloth, runner]

    def heading(k):
        return {"text": f"{title}<br><span style='font-size:14px;color:{GOLD}'>"
                        f"{html.escape(talk[k])}</span>", "x": 0.5}   # default height: centred in the top margin

    fig = go.Figure(data=traces(0),
                    frames=[go.Frame(data=traces(k), name=str(k),
                                     layout={"title": heading(k)}) for k in range(n + 1)])
    for j in range(len(horses)):                       # turf lanes with white running rails
        fig.add_hrect(y0=j - 0.5, y1=j + 0.5, fillcolor=TURF if j % 2 == 0 else TURF_2,
                      opacity=1, line_width=0, layer="below")
        if j > 0:
            fig.add_hline(y=j - 0.5, line_width=1, line_dash="dash", line_color="#9CC5A1")
    fig.add_hline(y=-0.5, line_width=4, line_color=CREAM)
    fig.add_hline(y=len(horses) - 0.5, line_width=4, line_color=CREAM)
    for k in range(1, 5):                              # furlong poles: distance still to run
        fig.add_vline(x=finish * k / 5, line_width=1, line_color="rgba(247,243,232,0.55)")
        fig.add_annotation(x=finish * k / 5, y=1, yref="paper", yanchor="bottom", yshift=4,
                           text=f"{5 - k}f", showarrow=False, font={"size": 11, "color": INK})
    fig.add_vline(x=finish, line_width=7, line_color="#FFFFFF")       # chequered post
    fig.add_vline(x=finish, line_width=7, line_dash="dot", line_color="#111111")
    fig.add_annotation(x=finish, y=1, yref="paper", yanchor="bottom", yshift=4, text="<b>FINISH</b>",
                       showarrow=False, font={"size": 12, "color": INK})
    fig.add_annotation(x=0, y=0, xref="paper", yref="paper", xanchor="left", yanchor="top",
                       yshift=-3, text="← direction of the race", showarrow=False,
                       font={"size": 12, "color": INK})
    fig.add_annotation(x=0, y=1, yref="paper", yanchor="bottom", yshift=4, text="START",
                       showarrow=False, font={"size": 11, "color": INK})
    fig.update_layout(
        title=heading(0), height=170 + 70 * len(horses),
        plot_bgcolor=CREAM, paper_bgcolor=CREAM, font={"color": INK},
        xaxis={"range": [x_max, -12], "showticklabels": False, "showgrid": False,
               "zeroline": False},
        yaxis={"tickvals": list(range(len(horses))),
               "ticktext": [f"<b>{horse(hh)}</b><br><span style='font-size:11px'>"
                            f"{NAMES_.get(hh, hh)}</span>" for hh in horses],
               "showgrid": False, "zeroline": False, "automargin": True,
               "range": [len(horses) - 0.5, -0.5]},       # first horse on top
        margin={"l": 10, "r": 10, "t": 115, "b": 95},
        updatemenus=[{"type": "buttons", "x": 0, "y": -0.12, "xanchor": "left",
                      "yanchor": "top", "bgcolor": GOLD, "showactive": False,
                      "bordercolor": INK, "font": {"color": INK, "size": 13},
                      "buttons": [{"label": "🏁 They're off!", "method": "animate",
                                   "args": [None, {"frame": {"duration": 90, "redraw": True},
                                                   "transition": {"duration": 60},
                                                   "fromcurrent": False}]}]}],
        sliders=[{"steps": [{"label": str(d), "method": "animate",
                             "args": [[str(k)], {"mode": "immediate",
                                                 "frame": {"duration": 0, "redraw": True}}]}
                            for k, d in enumerate(pos.groupby("frame")["date"].first())],
                  "currentvalue": {"prefix": "Race date: "}, "x": 0.25, "len": 0.75,
                  "y": -0.05, "bgcolor": "#EDE6D3", "activebgcolor": GOLD,
                  "bordercolor": INK, "font": {"color": INK}}])
    return fig


def podium(board, loss, names=None):
    """Plain markdown ranking of every horse by its average loss (lowest wins)."""
    NAMES_ = {**NAMES, **(names or {})}
    ranked = board[loss].sort_values()
    lines = []
    for i, (key, value) in enumerate(ranked.items()):
        badge = MEDALS[i] if i < 3 else f"{i + 1}."
        lines.append(f"{badge} **{horse(key)}** ({NAMES_.get(key, key)}): {loss} {value:.4f}")
    margin = 100 * (ranked.iloc[-1] / ranked.iloc[0] - 1)
    lines.append(f"\nFirst to last: {margin:.2f}% difference in average {loss}"
                 + (" (a photo finish!)" if margin < 1 else ""))
    return "  \n".join(lines)


def results_board(board, loss, names=None):
    """HTML 'official result' board: a 2-1-3 podium and the full finishing order."""
    NAMES_ = {**NAMES, **(names or {})}
    ranked = board[loss].sort_values()
    keys = list(ranked.index)
    esc = html.escape

    def block(place, height, colour, text_colour):
        key = keys[place]
        return (f"<div style='flex:1;text-align:center'>"
                f"<div style='font-size:12px;color:{CREAM};line-height:1.2;"
                f"margin-bottom:4px'>{esc(horse(key))}</div>"
                f"<div style='background:{colour};color:{text_colour};height:{height}px;"
                f"font-weight:700;font-size:18px;padding-top:4px'>{place + 1}</div></div>")

    podium_html = (block(1, 46, "#C0C6CF", "#2C2C2C") + block(0, 70, GOLD, "#3B2B00")
                   + block(2, 32, "#B07A4A", "#3B2B00")) if len(keys) >= 3 else ""
    rows = "".join(
        f"<div style='display:flex;justify-content:space-between;gap:8px;padding:3px 0;"
        f"border-bottom:1px solid rgba(247,243,232,0.15)'>"
        f"<span>{MEDALS[i] if i < 3 else f'{i + 1}.'} <b>{esc(horse(k))}</b><br>"
        f"<span style='font-size:11px;color:#BFD6C8'>{esc(NAMES_.get(k, k))}</span></span>"
        f"<span style='font-variant-numeric:tabular-nums'>{v:.4f}</span></div>"
        for i, (k, v) in enumerate(ranked.items()))
    win = 100 * (ranked.iloc[1] / ranked.iloc[0] - 1) if len(ranked) > 1 else 0.0
    spread = 100 * (ranked.iloc[-1] / ranked.iloc[0] - 1)
    note = (f"Won by {win:.2f}% in average {loss}"
            + (" (a photo finish!)" if spread < 1 else "")
            + f"<br>First to last: {spread:.2f}%")
    return (f"<div style='background:{INK};color:{CREAM};border-radius:6px;padding:12px 14px;"
            f"border-top:4px solid {GOLD};font-size:13px'>"
            f"<div style='color:{GOLD};font-size:12px;letter-spacing:0.08em;"
            f"text-transform:uppercase;margin-bottom:8px'>Official result · {esc(loss)}</div>"
            f"<div style='display:flex;align-items:flex-end;gap:6px;margin-bottom:10px'>"
            f"{podium_html}</div>{rows}"
            f"<div style='color:{GOLD};margin-top:8px;font-size:12px'>{note}</div></div>")
