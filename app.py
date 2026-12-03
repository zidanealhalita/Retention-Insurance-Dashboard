"""
Dashboard Retensi & Performa Distribusi Polis Asuransi
Disusun oleh: Muhammad Zidane Alhalita

Dash (Python) -- siap dijalankan lokal (python app.py) maupun di PythonAnywhere
(WSGI memakai variabel `server`, lihat wsgi_pythonanywhere.py).
"""
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Group, Scheme, Sign, Symbol
from plotly.subplots import make_subplots

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(BASE_DIR, "artifacts")
AUTHOR = "Muhammad Zidane Alhalita"

# --------------------------------------------------------------------------------------
# Data & artefak model
# --------------------------------------------------------------------------------------
if not (
    os.path.exists(os.path.join(ART_DIR, "scored_policies.csv"))
    and os.path.exists(os.path.join(ART_DIR, "metrics.json"))
):
    # Artefak belum ada (mis. folder artifacts terhapus): latih ulang otomatis.
    import train_model

    train_model.main()

with open(os.path.join(ART_DIR, "metrics.json"), encoding="utf-8") as f:
    M = json.load(f)

DF = pd.read_csv(os.path.join(ART_DIR, "scored_policies.csv"), parse_dates=["renewal_date"])
DF["contacted_before_renewal"] = DF["contacted_before_renewal"].astype(bool)
DF["lapse"] = 1 - DF["renewed"]
DF["renewed_premium"] = DF["annual_premium"] * DF["renewed"]
DF["lapsed_premium"] = DF["annual_premium"] * DF["lapse"]
DF["month"] = DF["renewal_date"].dt.to_period("M").dt.to_timestamp()

BIN_EDGES = [-np.inf, -10, 0, 5, 10, 15, 20, np.inf]
BIN_LABELS = ["≤ -10%", "-10 s.d. 0%", "0 s.d. 5%", "5 s.d. 10%", "10 s.d. 15%", "15 s.d. 20%", "> 20%"]
DF["prem_bin"] = pd.cut(DF["premium_change_pct"], bins=BIN_EDGES, labels=BIN_LABELS, right=True)

PRODUCTS = sorted(DF["product_line"].unique())
REGIONS = sorted(DF["region"].unique())
CHANNELS = sorted(DF["channel"].unique())
MIN_DATE = DF["renewal_date"].min().date()
MAX_DATE = DF["renewal_date"].max().date()

# --------------------------------------------------------------------------------------
# Palet & gaya grafik (urutan hue kategorikal tetap; warna mengikuti entitas)
# --------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
BLUE_SOFT = "#84b9f3"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CHANNEL_COLORS = {"Agent": BLUE, "Bancassurance": ORANGE, "Broker": AQUA, "Digital": YELLOW}
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
GRAPH_CFG = {"displaylogo": False, "displayModeBar": "hover",
             "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


# --------------------------------------------------------------------------------------
# Helper format angka (gaya Indonesia: titik ribuan, koma desimal)
# --------------------------------------------------------------------------------------
def idn(x, d=0):
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def rp(x):
    ax = abs(x)
    if ax >= 1e12:
        return f"Rp {idn(x / 1e12, 2)} T"
    if ax >= 1e9:
        return f"Rp {idn(x / 1e9, 2)} M"
    if ax >= 1e6:
        return f"Rp {idn(x / 1e6, 1)} jt"
    return f"Rp {idn(x, 0)}"


def pct(x, d=1):
    return f"{idn(x * 100, d)}%"


def base_fig(fig, height=320, legend=False, title=None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=16, t=44 if title else 28, b=12),
        font=dict(family=FONT, size=12, color=TEXT),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        separators=",.",
        hoverlabel=dict(bgcolor="#ffffff", font_size=12, font_family=FONT, bordercolor=GRID),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12)),
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=TEXT)) if title else None,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED), automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=MUTED), automargin=True)
    return fig


def round_bars(fig, radius=4):
    try:
        fig.update_traces(marker_cornerradius=radius, selector=dict(type="bar"))
    except Exception:  # plotly lama tanpa cornerradius
        pass
    return fig


def empty_fig(msg="Tidak ada data untuk filter yang dipilih", height=320):
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=14, color=MUTED))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base_fig(fig, height)


# --------------------------------------------------------------------------------------
# Filter
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=128)
def _filtered(products, regions, channels, start, end):
    d = DF
    if products:
        d = d[d["product_line"].isin(products)]
    if regions:
        d = d[d["region"].isin(regions)]
    if channels:
        d = d[d["channel"].isin(channels)]
    if start:
        d = d[d["renewal_date"] >= pd.to_datetime(start)]
    if end:
        d = d[d["renewal_date"] <= pd.to_datetime(end)]
    return d


def filter_df(products, regions, channels, start, end):
    return _filtered(tuple(products or ()), tuple(regions or ()), tuple(channels or ()), start, end)


# --------------------------------------------------------------------------------------
# Komponen UI
# --------------------------------------------------------------------------------------
def kpi_card(label, value, sub=None, accent=BLUE):
    return html.Div(
        className="kpi-card",
        style={"borderTopColor": accent},
        children=[
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(sub or "", className="kpi-sub"),
        ],
    )


def graph(id_, height=320):
    return dcc.Graph(id=id_, config=GRAPH_CFG, style={"height": f"{height}px"})


def card(title, children, note=None):
    kids = [html.H3(title, className="card-title")]
    if note:
        kids.append(html.P(note, className="card-note"))
    kids += children if isinstance(children, list) else [children]
    return html.Div(className="card", children=kids)


def dd(id_, options, placeholder):
    return dcc.Dropdown(id=id_, options=[{"label": o, "value": o} for o in options], multi=True,
                        placeholder=placeholder, clearable=True)


def label(text):
    return html.Label(text, className="ctl-label")


# --------------------------------------------------------------------------------------
# Figur: portofolio
# --------------------------------------------------------------------------------------
def fig_rate_by(d, col, title, height=320):
    if d.empty:
        return empty_fig(height=height)
    g = (d.groupby(col, observed=True)
         .agg(n=("renewed", "size"), rr=("renewed", "mean"), prem=("annual_premium", "sum"))
         .sort_values("rr"))
    avg = d["renewed"].mean()
    fig = go.Figure(go.Bar(
        x=g["rr"], y=g.index.astype(str), orientation="h", marker_color=BLUE,
        text=[pct(v) for v in g["rr"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=TEXT),
        customdata=np.c_[g["n"], [rp(v) for v in g["prem"]]],
        hovertemplate="<b>%{y}</b><br>Renewal rate: %{x:.1%}<br>Polis: %{customdata[0]:,}"
                      "<br>Total premi: %{customdata[1]}<extra></extra>",
    ))
    fig.add_vline(x=avg, line=dict(color=MUTED, width=1, dash="dash"), layer="below")
    fig.add_annotation(x=avg, y=1.0, yref="paper", yanchor="bottom", text=f"Rata-rata {pct(avg)}",
                       showarrow=False, font=dict(size=11, color=MUTED), xanchor="center")
    base_fig(fig, height)
    fig.update_xaxes(range=[0, 1.08], tickformat=".0%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.45, margin=dict(l=12, r=36, t=40, b=12))
    return round_bars(fig)


def fig_trend(d, height=430):
    if d.empty:
        return empty_fig(height=height)
    g = (d.groupby("month")
         .agg(n=("renewed", "size"), rr=("renewed", "mean"), prem=("annual_premium", "sum"))
         .reset_index())
    avg = d["renewed"].mean()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
    fig.add_trace(go.Scatter(
        x=g["month"], y=g["rr"], mode="lines+markers", name="Renewal rate",
        line=dict(color=BLUE, width=2), marker=dict(size=7, color=BLUE, line=dict(color="#ffffff", width=2)),
        hovertemplate="Renewal rate: %{y:.1%}<extra></extra>"), row=1, col=1)
    fig.add_hline(y=avg, line=dict(color=MUTED, width=1, dash="dash"), row=1, col=1,
                  annotation_text=f"Rata-rata {pct(avg)}", annotation_position="top left",
                  annotation_font=dict(size=11, color=MUTED))
    fig.add_trace(go.Bar(
        x=g["month"], y=g["n"], name="Jumlah polis jatuh tempo", marker_color=BLUE_SOFT,
        customdata=[rp(v) for v in g["prem"]],
        hovertemplate="Polis jatuh tempo: %{y:,}<br>Total premi: %{customdata}<extra></extra>"), row=2, col=1)
    base_fig(fig, height, legend=True)
    lo = max(0, g["rr"].min() - 0.05)
    hi = min(1, g["rr"].max() + 0.05)
    fig.update_yaxes(range=[lo, hi], tickformat=".0%", title_text="Renewal rate", row=1, col=1)
    fig.update_yaxes(title_text="Polis", row=2, col=1)
    fig.update_xaxes(tickformat="%b %Y", row=2, col=1)
    fig.update_layout(hovermode="x unified", bargap=0.35)
    return round_bars(fig, 3)


def fig_prem_change(d, height=360):
    if d.empty:
        return empty_fig(height=height)
    g = (d.groupby("prem_bin", observed=True)
         .agg(n=("renewed", "size"), rr=("renewed", "mean"), prem=("annual_premium", "sum"))
         .reindex(BIN_LABELS).dropna())
    avg = d["renewed"].mean()
    fig = go.Figure(go.Bar(
        x=g.index.astype(str), y=g["rr"], marker_color=BLUE,
        text=[pct(v) for v in g["rr"]], textposition="outside", cliponaxis=False,
        customdata=np.c_[g["n"], [rp(v) for v in g["prem"]]],
        hovertemplate="<b>Perubahan premi %{x}</b><br>Renewal rate: %{y:.1%}<br>Polis: %{customdata[0]:,}"
                      "<br>Total premi: %{customdata[1]}<extra></extra>"))
    fig.add_hline(y=avg, line=dict(color=MUTED, width=1, dash="dash"),
                  annotation_text=f"Rata-rata {pct(avg)}", annotation_position="bottom right",
                  annotation_font=dict(size=11, color=MUTED))
    base_fig(fig, height)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    fig.update_xaxes(title_text="Perubahan premi vs periode sebelumnya")
    fig.update_layout(bargap=0.4, margin=dict(l=12, r=16, t=28, b=12))
    return round_bars(fig)


def fig_prem_change_channel(d, height=360):
    if d.empty:
        return empty_fig(height=height)
    g = (d.groupby(["prem_bin", "channel"], observed=True)
         .agg(n=("renewed", "size"), rr=("renewed", "mean")).reset_index())
    g = g[g["n"] >= 30]  # sel kecil tidak ditampilkan agar tidak menyesatkan
    fig = go.Figure()
    for ch in CHANNELS:
        s = g[g["channel"] == ch].set_index("prem_bin").reindex(BIN_LABELS).dropna()
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s.index.astype(str), y=s["rr"], mode="lines+markers", name=ch,
            line=dict(color=CHANNEL_COLORS[ch], width=2),
            marker=dict(size=8, color=CHANNEL_COLORS[ch], line=dict(color="#ffffff", width=2)),
            customdata=s["n"],
            hovertemplate="<b>" + ch + "</b><br>Perubahan premi %{x}<br>Renewal rate: %{y:.1%}"
                          "<br>Polis: %{customdata:,}<extra></extra>"))
    base_fig(fig, height, legend=True)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_xaxes(title_text="Perubahan premi vs periode sebelumnya", categoryorder="array",
                     categoryarray=BIN_LABELS)
    fig.update_layout(hovermode="x unified", margin=dict(l=12, r=16, t=48, b=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    return fig


# --------------------------------------------------------------------------------------
# Agen
# --------------------------------------------------------------------------------------
RANK_OPTIONS = {
    "renewal_rate": "Renewal rate",
    "premium": "Total premi",
    "renewed_premium": "Premi diperpanjang",
    "par": "Premium at risk",
}


def agent_table(d, rank_by, min_policies):
    a = d[d["agent_id"].notna()]
    if a.empty:
        return pd.DataFrame()
    g = (a.groupby("agent_id")
         .agg(policies=("renewed", "size"), premium=("annual_premium", "sum"),
              renewed_premium=("renewed_premium", "sum"), par=("premium_at_risk", "sum"),
              renewal_rate=("renewed", "mean"))
         .reset_index())
    g = g[g["policies"] >= min_policies]
    if g.empty:
        return g
    avg = a["renewed"].mean()
    g["delta_pp"] = (g["renewal_rate"] - avg) * 100
    asc = rank_by == "par"  # premium at risk: makin kecil makin baik
    g = g.sort_values([rank_by, "policies"], ascending=[asc, False]).reset_index(drop=True)
    g.insert(0, "rank", np.arange(1, len(g) + 1))
    g["renewal_rate_pct"] = g["renewal_rate"] * 100
    for c in ("premium", "renewed_premium", "par"):
        g[c + "_jt"] = g[c] / 1e6
    return g


def fig_agent_bars(g, rank_by, height=420):
    if g.empty:
        return empty_fig(height=height)
    n = min(10, max(1, len(g) // 2))
    top, bot = g.head(n), g.tail(n)
    bot = bot[~bot["agent_id"].isin(top["agent_id"])]
    fmt = (lambda v: pct(v)) if rank_by == "renewal_rate" else rp
    fig = go.Figure()
    for sub, name, col in [(top, f"Peringkat teratas ({len(top)})", BLUE), (bot, f"Peringkat terbawah ({len(bot)})", ORANGE)]:
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            x=sub[rank_by], y=sub["agent_id"], orientation="h", name=name, marker_color=col,
            text=[fmt(v) for v in sub[rank_by]], textposition="outside", cliponaxis=False,
            customdata=np.c_[sub["rank"], sub["policies"], [pct(v) for v in sub["renewal_rate"]],
                             [rp(v) for v in sub["premium"]]],
            hovertemplate="<b>%{y}</b> (peringkat %{customdata[0]})<br>Polis: %{customdata[1]}"
                          "<br>Renewal rate: %{customdata[2]}<br>Total premi: %{customdata[3]}<extra></extra>"))
    base_fig(fig, height, legend=True)
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    if rank_by == "renewal_rate":
        fig.update_xaxes(tickformat=".0%", range=[0, 1.12])
    fig.update_layout(bargap=0.4, margin=dict(l=12, r=70, t=48, b=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    return round_bars(fig)


def fig_agent_scatter(g, height=420):
    if g.empty:
        return empty_fig(height=height)
    avg_rr = float((g["renewal_rate"] * g["policies"]).sum() / g["policies"].sum())
    fig = go.Figure(go.Scatter(
        x=g["premium"] / 1e6, y=g["renewal_rate"], mode="markers",
        marker=dict(size=9, color=BLUE, opacity=0.85, line=dict(color="#ffffff", width=2)),
        customdata=np.c_[g["agent_id"], g["rank"], g["policies"], [rp(v) for v in g["premium"]]],
        hovertemplate="<b>%{customdata[0]}</b> (peringkat %{customdata[1]})<br>Renewal rate: %{y:.1%}"
                      "<br>Total premi: %{customdata[3]}<br>Polis: %{customdata[2]}<extra></extra>"))
    fig.add_hline(y=avg_rr, line=dict(color=MUTED, width=1, dash="dash"),
                  annotation_text=f"Rata-rata {pct(avg_rr)}", annotation_position="top left",
                  annotation_font=dict(size=11, color=MUTED))
    base_fig(fig, height)
    fig.update_xaxes(title_text="Total premi dikelola (Rp juta)", tickformat=",.0f", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text="Renewal rate", tickformat=".0%")
    fig.update_layout(margin=dict(l=12, r=16, t=28, b=12))
    return fig


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def fig_roc(height=390):
    r = M["roc"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak (AUC 0,50)",
                             line=dict(color=MUTED, width=1, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"Model (AUC {idn(M['auc_holdout'], 3)})",
                             line=dict(color=BLUE, width=2.5), fill="tozeroy", fillcolor="rgba(37,125,224,0.10)",
                             hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>"))
    base_fig(fig, height, legend=True)
    fig.update_xaxes(title_text="False positive rate", range=[0, 1], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text="True positive rate", range=[0, 1.0])
    fig.update_layout(margin=dict(l=12, r=16, t=48, b=12))
    return fig


def fig_importance(height=390):
    imp = sorted(M["importance"], key=lambda d: d["importance"])
    fig = go.Figure(go.Bar(
        x=[max(d["importance"], 0) for d in imp], y=[d["label"] for d in imp], orientation="h", marker_color=BLUE,
        text=[idn(d["importance"], 3) if d["importance"] >= 0.0005 else "≈ 0" for d in imp], textposition="outside", cliponaxis=False,
        customdata=[d["importance"] for d in imp],
        hovertemplate="<b>%{y}</b><br>Penurunan ROC-AUC: %{customdata:.4f}<extra></extra>"))
    base_fig(fig, height)
    fig.update_xaxes(title_text="Penurunan ROC-AUC bila fitur diacak", showgrid=True, gridcolor=GRID,
                     range=[0, max(d["importance"] for d in imp) * 1.2])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.4, margin=dict(l=12, r=36, t=20, b=12))
    return round_bars(fig, 3)


def fig_deciles(height=360):
    dec = M["deciles"]
    x = [f"{d['decile']}" for d in dec]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[d["pred"] for d in dec], mode="lines+markers", name="Prediksi model",
                             line=dict(color=BLUE, width=2), marker=dict(size=8, color=BLUE, line=dict(color="#fff", width=2))))
    fig.add_trace(go.Scatter(x=x, y=[d["actual"] for d in dec], mode="lines+markers", name="Lapse aktual",
                             line=dict(color=ORANGE, width=2), marker=dict(size=8, color=ORANGE, line=dict(color="#fff", width=2))))
    base_fig(fig, height, legend=True)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title_text="Lapse rate")
    fig.update_xaxes(title_text="Desil probabilitas lapse (1 = terendah, 10 = tertinggi)")
    fig.update_layout(hovermode="x unified", margin=dict(l=12, r=16, t=48, b=12))
    return fig


def fig_prob_hist(d, height=360):
    if d.empty:
        return empty_fig(height=height)
    edges = np.linspace(0, 1, 41)  # 40 bin lebar 2,5 poin persen
    mid = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    for val, name, col in [(1, "Renewed", BLUE), (0, "Lapse", ORANGE)]:
        counts, _ = np.histogram(d.loc[d["renewed"] == val, "lapse_prob"], bins=edges)
        fig.add_trace(go.Bar(
            x=mid, y=counts, name=name, marker_color=col, opacity=0.75,
            hovertemplate="Prob. lapse ≈ %{x:.1%}: %{y:,} polis<extra>" + name + "</extra>"))
    base_fig(fig, height, legend=True)
    fig.update_layout(barmode="overlay", bargap=0.05, margin=dict(l=12, r=16, t=48, b=12))
    fig.update_xaxes(tickformat=".0%", title_text="Probabilitas lapse", range=[0, 1])
    fig.update_yaxes(title_text="Jumlah polis")
    return fig


# --------------------------------------------------------------------------------------
# Simulasi retensi
# --------------------------------------------------------------------------------------
def sim_calc(d, pct_contact, save_rate, cost, scope, rank_by):
    pool = d if scope == "all" else d[~d["contacted_before_renewal"]]
    if pool.empty:
        return None
    key = "lapse_prob" if rank_by == "prob" else "premium_at_risk"
    p = pool.sort_values(key, ascending=False)
    N = len(p)
    n = int(min(N, max(1, round(pct_contact / 100 * N))))
    par = p["premium_at_risk"].to_numpy()
    cum = np.cumsum(par)
    act = np.cumsum(p["lapsed_premium"].to_numpy())
    cnt = np.arange(1, N + 1)
    par_t, par_pool = float(cum[n - 1]), float(cum[-1])
    saved = save_rate * par_t
    spend = n * cost
    net = saved - spend
    rand_par = par_pool * n / N
    return dict(
        pool=pool, N=N, n=n, target=p.iloc[:n], par_target=par_t, par_pool=par_pool,
        saved=saved, spend=spend, net=net, roi=(net / spend) if spend > 0 else float("nan"),
        lift=(par_t / rand_par) if rand_par > 0 else float("nan"), saved_random=save_rate * rand_par,
        act_target=float(act[n - 1]), act_pool=float(act[-1]),
        x=cnt / N, gain=cum / par_pool if par_pool > 0 else cum * 0, net_curve=save_rate * cum - cost * cnt,
    )


def _thin(arr_x, *arrs, k=250):
    idx = np.unique(np.linspace(0, len(arr_x) - 1, min(k, len(arr_x))).astype(int))
    return [np.asarray(a)[idx] for a in (arr_x, *arrs)]


def fig_gain(s, height=360):
    x, gain = _thin(s["x"], s["gain"])
    x = np.r_[0, x]
    gain = np.r_[0, gain]
    sel_x = s["n"] / s["N"]
    sel_y = s["par_target"] / s["par_pool"] if s["par_pool"] > 0 else 0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak", line=dict(color=MUTED, width=1, dash="dash"),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=gain, mode="lines", name="Diurutkan model", line=dict(color=BLUE, width=2.5),
                             hovertemplate="Hubungi %{x:.0%} polis → tangkap %{y:.0%} premium at risk<extra></extra>"))
    fig.add_trace(go.Scatter(x=[sel_x], y=[sel_y], mode="markers", name="Skenario dipilih",
                             marker=dict(size=12, color=ORANGE, line=dict(color="#fff", width=2)),
                             hovertemplate=f"Skenario: {pct(sel_x, 0)} polis → {pct(sel_y, 0)} premium at risk<extra></extra>"))
    base_fig(fig, height, legend=True)
    fig.update_xaxes(tickformat=".0%", title_text="% polis dihubungi", range=[0, 1], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(tickformat=".0%", title_text="% premium at risk tertangkap", range=[0, 1.02])
    fig.update_layout(margin=dict(l=12, r=16, t=48, b=12))
    return fig


def fig_net_curve(s, height=360):
    x, net = _thin(s["x"], s["net_curve"])
    net = net / 1e6
    best = int(np.argmax(s["net_curve"]))
    best_x, best_y = (best + 1) / s["N"], s["net_curve"][best] / 1e6
    sel_y = s["net"] / 1e6
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.add_trace(go.Scatter(x=x, y=net, mode="lines", name="Net benefit", line=dict(color=BLUE, width=2.5),
                             hovertemplate="Hubungi %{x:.0%} polis → net Rp %{y:,.1f} jt<extra></extra>"))
    fig.add_trace(go.Scatter(x=[s["n"] / s["N"]], y=[sel_y], mode="markers", name="Skenario dipilih",
                             marker=dict(size=12, color=ORANGE, line=dict(color="#fff", width=2)),
                             hovertemplate=f"Skenario: net Rp {idn(sel_y, 1)} jt<extra></extra>"))
    fig.add_trace(go.Scatter(x=[best_x], y=[best_y], mode="markers", name=f"Titik optimal ({pct(best_x, 0)} polis)",
                             marker=dict(size=11, symbol="diamond", color=TEXT, line=dict(color="#fff", width=2)),
                             hovertemplate=f"Optimal: {pct(best_x, 0)} polis → net Rp {idn(best_y, 1)} jt<extra></extra>"))
    base_fig(fig, height, legend=True)
    fig.update_xaxes(tickformat=".0%", title_text="% polis dihubungi", range=[0, 1], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text="Net benefit (Rp juta)", tickformat=",.0f")
    fig.update_layout(margin=dict(l=12, r=16, t=48, b=12))
    return fig


SEG_OPTIONS = {"channel": "Channel", "product_line": "Produk", "region": "Wilayah"}


def fig_saved_by(s, save_rate, dim, height=340):
    t = s["target"]
    g = (t.groupby(dim).agg(par=("premium_at_risk", "sum"), n=("renewed", "size")).sort_values("par"))
    g["saved"] = g["par"] * save_rate
    fig = go.Figure(go.Bar(
        x=g["saved"] / 1e6, y=g.index.astype(str), orientation="h", marker_color=BLUE,
        text=[rp(v) for v in g["saved"]], textposition="outside", cliponaxis=False,
        customdata=np.c_[g["n"], [rp(v) for v in g["par"]]],
        hovertemplate="<b>%{y}</b><br>Polis dihubungi: %{customdata[0]:,}<br>Premium at risk target: "
                      "%{customdata[1]}<br>Estimasi terselamatkan: %{text}<extra></extra>"))
    base_fig(fig, height)
    fig.update_xaxes(title_text="Estimasi premi terselamatkan (Rp juta)", tickformat=",.0f", showgrid=True, gridcolor=GRID,
                     range=[0, float(g["saved"].max()) / 1e6 * 1.25])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.45, margin=dict(l=12, r=60, t=20, b=12))
    return round_bars(fig)


# --------------------------------------------------------------------------------------
# Tabel
# --------------------------------------------------------------------------------------
def _num(id_, name, fmt):
    return {"id": id_, "name": name, "type": "numeric", "format": fmt}


F_INT = Format().group(Group.yes).groups(3).group_delimiter(".").decimal_delimiter(",")
F_RP = (Format().symbol(Symbol.yes).symbol_prefix("Rp ").group(Group.yes).groups(3)
        .group_delimiter(".").decimal_delimiter(",").scheme(Scheme.fixed).precision(0))
F_JT = (Format().scheme(Scheme.fixed).precision(1).group(Group.yes).groups(3)
        .group_delimiter(".").decimal_delimiter(","))
F_PCT1 = (Format().scheme(Scheme.fixed).precision(1).decimal_delimiter(",")
          .symbol(Symbol.yes).symbol_suffix("%"))
F_PP = (Format().scheme(Scheme.fixed).precision(1).decimal_delimiter(",").sign(Sign.positive)
        .symbol(Symbol.yes).symbol_suffix(" pp"))
F_PCT_CHG = Format().scheme(Scheme.fixed).precision(1).decimal_delimiter(",").sign(Sign.positive)

TABLE_STYLE = dict(
    style_header={"backgroundColor": "#f3f5f8", "color": TEXT, "fontWeight": "600", "border": "none",
                  "borderBottom": f"1px solid {GRID}", "fontFamily": FONT, "fontSize": "12px"},
    style_cell={"fontFamily": FONT, "fontSize": "13px", "padding": "8px 10px", "border": "none",
                "borderBottom": "1px solid #f0f0f0", "color": TEXT, "textAlign": "left",
                "whiteSpace": "normal", "height": "auto"},
    style_data_conditional=[{"if": {"state": "active"}, "backgroundColor": "#eef5fd", "border": "none"}],
    style_table={"overflowX": "auto"},
)
NUMERIC_ALIGN = [{"if": {"column_type": "numeric"}, "textAlign": "right", "whiteSpace": "nowrap"}]


# --------------------------------------------------------------------------------------
# App & layout
# --------------------------------------------------------------------------------------
app = Dash(
    __name__,
    title="Dashboard Retensi Polis · " + AUTHOR,
    update_title=None,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server  # <- dipakai oleh WSGI (PythonAnywhere)

FILTER_INPUTS = [
    Input("f-product", "value"),
    Input("f-region", "value"),
    Input("f-channel", "value"),
    Input("f-date", "start_date"),
    Input("f-date", "end_date"),
]

header = html.Div(className="header", children=[
    html.Div([
        html.H1("Dashboard Retensi & Performa Distribusi Polis"),
        html.P("Pemantauan renewal rate, premi berisiko lapse, performa channel & agen, "
               "prediksi lapse (machine learning) dan simulasi kampanye retensi."),
    ]),
    html.Div(className="header-author", children=[
        html.Span("Disusun oleh"),
        html.Strong(AUTHOR),
    ]),
])

filters = html.Div(className="filters", children=[
    html.Div([label("Produk"), dd("f-product", PRODUCTS, "Semua produk")], className="ctl"),
    html.Div([label("Wilayah"), dd("f-region", REGIONS, "Semua wilayah")], className="ctl"),
    html.Div([label("Channel"), dd("f-channel", CHANNELS, "Semua channel")], className="ctl"),
    html.Div([label("Periode jatuh tempo"),
              dcc.DatePickerRange(id="f-date", min_date_allowed=MIN_DATE, max_date_allowed=MAX_DATE,
                                  start_date=MIN_DATE, end_date=MAX_DATE, display_format="DD MMM YYYY",
                                  minimum_nights=0)], className="ctl ctl-date"),
    html.Div([html.Button("Reset filter", id="f-reset", n_clicks=0, className="btn-ghost")], className="ctl ctl-btn"),
])

tab_portfolio = html.Div(className="tab-body", children=[
    html.Div(className="grid g3", children=[
        card("Renewal rate per channel", graph("g-channel", 300)),
        card("Renewal rate per wilayah", graph("g-region", 300)),
        card("Renewal rate per produk", graph("g-product", 300)),
    ]),
    card("Tren bulanan renewal rate", graph("g-trend", 430),
         "Berdasarkan bulan jatuh tempo polis. Bulan terakhir (Jun 2026) belum penuh, jumlah polisnya lebih sedikit."),
    html.Div(className="grid g2", children=[
        card("Dampak kenaikan premi terhadap renewal", graph("g-premchg", 360)),
        card("Dampak kenaikan premi per channel", graph("g-premchg-ch", 360),
             "Titik dengan kurang dari 30 polis tidak ditampilkan."),
    ]),
])

tab_agents = html.Div(className="tab-body", children=[
    html.Div(className="controls-row", children=[
        html.Div([label("Urutkan peringkat berdasarkan"),
                  dcc.RadioItems(id="a-rank", value="renewal_rate", inline=True, className="radio",
                                 options=[{"label": v, "value": k} for k, v in RANK_OPTIONS.items()])], className="ctl wide"),
        html.Div([label("Minimum polis per agen"),
                  dcc.Slider(id="a-min", min=0, max=80, step=5, value=30,
                             marks={0: "0", 20: "20", 40: "40", 60: "60", 80: "80"},
                             tooltip={"placement": "bottom"})], className="ctl wide"),
    ]),
    html.Div(id="a-caption", className="caption"),
    html.Div(className="grid g2 agents-grid", children=[
        card("Peringkat agen", html.Div(id="a-table-wrap")),
        html.Div(className="stack", children=[
            card("Top & bottom agen", graph("g-agent-bars", 440)),
            card("Sebaran agen", graph("g-agent-scatter", 340),
                 "Setiap titik adalah satu agen: makin ke atas renewal rate makin baik, makin ke kanan portofolio premi makin besar."),
        ]),
    ]),
])

tab_model = html.Div(className="tab-body", children=[
    html.Div(className="grid g4", children=[
        kpi_card("ROC-AUC (CV 5-fold)", idn(M["auc_cv"], 3), "Acuan sekitar 0,73", BLUE),
        kpi_card("ROC-AUC (data uji 25%)", idn(M["auc_holdout"], 3), "Model dilatih pada 75% data", BLUE),
        kpi_card("Pembanding: gradient boosting", idn(M["auc_alt_gbm"], 3), "CV 5-fold, fitur sama", BLUE_SOFT),
        kpi_card("Lapse rate portofolio", pct(M["lapse_rate"]), f"{idn(M['n_policies'])} polis historis", ORANGE),
    ]),
    html.Div(className="grid g2", children=[
        card("Evaluasi: kurva ROC", dcc.Graph(figure=fig_roc(), config=GRAPH_CFG, style={"height": "390px"}),
             "Dihitung pada 25% data yang tidak dipakai untuk melatih model."),
        card("Feature importance", dcc.Graph(figure=fig_importance(), config=GRAPH_CFG, style={"height": "390px"}),
             "Seberapa besar ROC-AUC turun ketika nilai satu fitur diacak. Nilai mendekati 0 berarti fitur hampir tidak berpengaruh."),
    ]),
    html.Div(className="grid g2", children=[
        card("Kalibrasi model", dcc.Graph(figure=fig_deciles(), config=GRAPH_CFG, style={"height": "360px"}),
             "Garis prediksi dan aktual yang berimpit menandakan probabilitas dapat dipercaya sebagai estimasi."),
        card("Sebaran probabilitas lapse (ikut filter)", graph("g-prob-hist", 360)),
    ]),
    card("Cara kerja model", html.Div(className="prose", children=[
        html.P([html.B("Target: "), "lapse (polis tidak diperpanjang). ",
                html.B("Model: "), "regresi logistik, dipilih karena ROC-AUC CV terbaik dibanding gradient boosting pada data ini."]),
        html.P([html.B("Fitur: "), "produk, wilayah, channel, metode bayar, usia, lama nasabah, jumlah produk, premi tahunan, "
                "perubahan premi, diskon, klaim & lama penyelesaian, keluhan, dan apakah dihubungi sebelum renewal."]),
        html.P([html.B("Probabilitas per polis "), "adalah prediksi out-of-fold (5-fold CV): setiap polis diskor oleh model yang tidak "
                "pernah melihat polis itu saat dilatih, sehingga tidak bocor. Model final (dilatih pada seluruh data) tersimpan di ",
                html.Code("artifacts/model.joblib"), " untuk scoring polis baru."]),
    ])),
])

tab_risk = html.Div(className="tab-body", children=[
    html.Div(className="controls-row", children=[
        html.Div([label("Probabilitas lapse minimum"),
                  dcc.Slider(id="r-thr", min=0.2, max=0.8, step=0.01, value=round(M["cutoff_high"], 2),
                             marks={v / 100: f"{v}%" for v in range(20, 90, 10)},
                             tooltip={"placement": "bottom", "template": "{value}"})], className="ctl wide"),
        html.Div([label("Cakupan"),
                  dcc.RadioItems(id="r-scope", value="all", inline=True, className="radio",
                                 options=[{"label": "Semua polis", "value": "all"},
                                          {"label": "Belum dihubungi saja", "value": "uncontacted"}])], className="ctl"),
        html.Div([html.Button("Unduh CSV", id="r-dl-btn", n_clicks=0, className="btn-primary"),
                  dcc.Download(id="r-dl")], className="ctl ctl-btn"),
    ]),
    html.Div(id="r-kpis", className="grid g4"),
    card("Daftar polis berisiko tinggi", html.Div(id="r-table-wrap"),
         "Premi terancam = probabilitas lapse × premi tahunan. Klik judul kolom untuk mengurutkan, atau ketik di baris filter "
         "tabel untuk mencari. 'Faktor risiko' adalah indikator berbasis aturan, bukan atribusi model."),
])

tab_sim = html.Div(className="tab-body", children=[
    html.Div(className="controls-row", children=[
        html.Div([label("Persentase polis yang dihubungi"),
                  dcc.Slider(id="s-pct", min=1, max=60, step=1, value=20,
                             marks={1: "1%", 10: "10%", 20: "20%", 30: "30%", 40: "40%", 50: "50%", 60: "60%"},
                             tooltip={"placement": "bottom", "template": "{value}%"})], className="ctl wide"),
        html.Div([label(f"Tingkat keberhasilan retensi (estimasi data: {pct(M['contact_effect'], 0)})"),
                  dcc.Slider(id="s-save", min=5, max=60, step=1, value=int(round(M["contact_effect"] * 100)),
                             marks={5: "5%", 20: "20%", 32: "32%", 45: "45%", 60: "60%"},
                             tooltip={"placement": "bottom", "template": "{value}%"})], className="ctl wide"),
    ]),
    html.Div(className="controls-row", children=[
        html.Div([label("Biaya per kontak (Rp, termasuk insentif & waktu agen)"),
                  dcc.Input(id="s-cost", type="number", value=250000, min=0, step=10000, debounce=True, className="num-input")],
                 className="ctl"),
        html.Div([label("Urutkan target berdasarkan"),
                  dcc.RadioItems(id="s-rank", value="prob", inline=True, className="radio",
                                 options=[{"label": "Probabilitas lapse", "value": "prob"},
                                          {"label": "Premium at risk (nilai)", "value": "par"}])], className="ctl"),
        html.Div([label("Cakupan polis"),
                  dcc.RadioItems(id="s-scope", value="all", inline=True, className="radio",
                                 options=[{"label": "Semua polis", "value": "all"},
                                          {"label": "Belum dihubungi saja", "value": "uncontacted"}])], className="ctl"),
    ]),
    html.Div(id="s-summary", className="callout"),
    html.Div(id="s-kpis", className="grid g3"),
    html.Div(className="grid g2", children=[
        card("Kurva gain", graph("g-gain", 360)),
        card("Net benefit", graph("g-net", 360),
             "Net benefit memperhitungkan biaya kontak. Titik optimal adalah jumlah polis tempat menambah kontak tidak lagi menguntungkan."),
    ]),
    card("Rincian premi terselamatkan", [
        html.Div([label("Rincian berdasarkan"),
                  dcc.RadioItems(id="s-dim", value="channel", inline=True, className="radio",
                                 options=[{"label": v, "value": k} for k, v in SEG_OPTIONS.items()])], className="ctl"),
        graph("g-saved", 340),
    ]),
    html.P(f"Asumsi: tingkat keberhasilan retensi = persentase polis yang sebenarnya akan lapse tetapi berhasil dipertahankan setelah dihubungi. "
           f"Nilai awal ({pct(M['contact_effect'], 0)}) adalah estimasi dari data historis (penurunan relatif probabilitas lapse pada polis "
           f"yang dihubungi), bersifat observasional, bukan hasil uji coba terkontrol, sehingga sebaiknya divalidasi lewat pilot. "
           f"Biaya per kontak (default Rp 250.000, mencakup waktu agen dan insentif) adalah asumsi yang dapat diubah.", className="foot-note"),
])

app.layout = html.Div(className="page", children=[
    header,
    filters,
    html.Div(id="scope-caption", className="caption"),
    html.Div(id="kpi-row", className="grid g4 kpi-row"),
    dcc.Tabs(id="tabs", value="t-portfolio", className="tabs", children=[
        dcc.Tab(label="Portofolio", value="t-portfolio", className="tab", selected_className="tab--selected", children=tab_portfolio),
        dcc.Tab(label="Leaderboard agen", value="t-agents", className="tab", selected_className="tab--selected", children=tab_agents),
        dcc.Tab(label="Model prediksi lapse", value="t-model", className="tab", selected_className="tab--selected", children=tab_model),
        dcc.Tab(label="Polis berisiko tinggi", value="t-risk", className="tab", selected_className="tab--selected", children=tab_risk),
        dcc.Tab(label="Simulasi retensi", value="t-sim", className="tab", selected_className="tab--selected", children=tab_sim),
    ]),
    html.Div(className="footer", children=[
        html.Details([
            html.Summary("Definisi metrik"),
            html.Ul([
                html.Li([html.B("Renewal rate: "), "persentase polis yang diperpanjang dari seluruh polis yang jatuh tempo."]),
                html.Li([html.B("Premium at risk: "), "jumlah (probabilitas lapse × premi tahunan) seluruh polis, yaitu perkiraan premi yang hilang "
                         "menurut model. Premi lapse aktual ditampilkan sebagai pembanding."]),
                html.Li([html.B("Polis berisiko tinggi: "), "20% polis dengan probabilitas lapse tertinggi di seluruh portofolio "
                         f"(probabilitas ≥ {pct(M['cutoff_high'], 1)})."]),
                html.Li([html.B("Channel Digital "), "tidak memiliki agen, sehingga tidak muncul pada leaderboard agen."]),
            ]),
        ]),
        html.P(f"Dashboard retensi polis · {AUTHOR} · Data: proyek1_retention.csv "
               f"({idn(M['n_policies'])} polis, jatuh tempo {MIN_DATE:%b %Y} – {MAX_DATE:%b %Y}) · model dilatih {M['trained_at']}"),
    ]),
])


# --------------------------------------------------------------------------------------
# Callback
# --------------------------------------------------------------------------------------
@app.callback(
    [Output("f-product", "value"), Output("f-region", "value"), Output("f-channel", "value"),
     Output("f-date", "start_date"), Output("f-date", "end_date")],
    Input("f-reset", "n_clicks"),
    prevent_initial_call=True,
)
def reset_filters(_):
    return None, None, None, MIN_DATE, MAX_DATE


@app.callback([Output("kpi-row", "children"), Output("scope-caption", "children")], FILTER_INPUTS)
def update_kpis(products, regions, channels, start, end):
    d = filter_df(products, regions, channels, start, end)
    if d.empty:
        return [kpi_card(t, "–", "Tidak ada data") for t in
                ["Jumlah polis", "Total premi", "Renewal rate", "Premium at risk"]], "Tidak ada polis yang cocok dengan filter."
    total_prem = d["annual_premium"].sum()
    rr = d["renewed"].mean()
    rr_w = d["renewed_premium"].sum() / total_prem
    par = d["premium_at_risk"].sum()
    lapsed = d["lapsed_premium"].sum()
    cards = [
        kpi_card("Jumlah polis", idn(len(d)), f"{idn(int(d['renewed'].sum()))} diperpanjang · {idn(int(d['lapse'].sum()))} lapse", BLUE),
        kpi_card("Total premi", rp(total_prem), f"Rata-rata {rp(d['annual_premium'].mean())} per polis", BLUE),
        kpi_card("Renewal rate", pct(rr), f"Berbobot premi {pct(rr_w)}", BLUE),
        kpi_card("Premium at risk", rp(par), f"{pct(par / total_prem)} dari total premi · lapse aktual {rp(lapsed)}", ORANGE),
    ]
    caption = f"Menampilkan {idn(len(d))} dari {idn(len(DF))} polis sesuai filter."
    return cards, caption


@app.callback(
    [Output("g-channel", "figure"), Output("g-region", "figure"), Output("g-product", "figure"),
     Output("g-trend", "figure"), Output("g-premchg", "figure"), Output("g-premchg-ch", "figure")],
    FILTER_INPUTS,
)
def update_portfolio(products, regions, channels, start, end):
    d = filter_df(products, regions, channels, start, end)
    return (
        fig_rate_by(d, "channel", "Channel", 300),
        fig_rate_by(d, "region", "Wilayah", 300),
        fig_rate_by(d, "product_line", "Produk", 300),
        fig_trend(d),
        fig_prem_change(d),
        fig_prem_change_channel(d),
    )


@app.callback(
    [Output("a-table-wrap", "children"), Output("g-agent-bars", "figure"),
     Output("g-agent-scatter", "figure"), Output("a-caption", "children")],
    [*FILTER_INPUTS, Input("a-rank", "value"), Input("a-min", "value")],
)
def update_agents(products, regions, channels, start, end, rank_by, min_pol):
    d = filter_df(products, regions, channels, start, end)
    n_digital = int(d["agent_id"].isna().sum())
    g = agent_table(d, rank_by or "renewal_rate", min_pol or 0)
    cap = (f"{idn(n_digital)} polis tanpa agen (channel Digital) tidak masuk leaderboard. "
           f"{idn(len(g))} agen memenuhi minimum {min_pol or 0} polis. Nilai premi pada tabel dalam Rp juta; "
           f"'At risk' = premium at risk (makin kecil makin baik).")
    if g.empty:
        return html.P("Tidak ada agen yang memenuhi filter.", className="empty"), empty_fig(height=440), empty_fig(height=420), cap
    table = dash_table.DataTable(
        id="a-table",
        columns=[
            _num("rank", "#", F_INT),
            {"id": "agent_id", "name": "Agen", "type": "text"},
            _num("policies", "Polis", F_INT),
            _num("premium_jt", "Premi (Rp jt)", F_JT),
            _num("renewal_rate_pct", "Renewal rate", F_PCT1),
            _num("delta_pp", "vs rata-rata", F_PP),
            _num("renewed_premium_jt", "Diperpanjang (Rp jt)", F_JT),
            _num("par_jt", "At risk (Rp jt)", F_JT),
        ],
        data=g[["rank", "agent_id", "policies", "premium_jt", "renewal_rate_pct", "delta_pp",
                "renewed_premium_jt", "par_jt"]].to_dict("records"),
        page_size=22, sort_action="native", page_action="native",
        style_header=TABLE_STYLE["style_header"], style_cell=TABLE_STYLE["style_cell"],
        style_cell_conditional=NUMERIC_ALIGN, style_data_conditional=TABLE_STYLE["style_data_conditional"],
        style_table=TABLE_STYLE["style_table"],
    )
    return table, fig_agent_bars(g, rank_by or "renewal_rate"), fig_agent_scatter(g), cap


@app.callback(Output("g-prob-hist", "figure"), FILTER_INPUTS)
def update_hist(products, regions, channels, start, end):
    return fig_prob_hist(filter_df(products, regions, channels, start, end))


def risk_list(d, thr, scope):
    r = d[d["lapse_prob"] >= thr]
    if scope == "uncontacted":
        r = r[~r["contacted_before_renewal"]]
    return r.sort_values("premium_at_risk", ascending=False)


@app.callback(
    [Output("r-kpis", "children"), Output("r-table-wrap", "children")],
    [*FILTER_INPUTS, Input("r-thr", "value"), Input("r-scope", "value")],
)
def update_risk(products, regions, channels, start, end, thr, scope):
    d = filter_df(products, regions, channels, start, end)
    r = risk_list(d, thr if thr is not None else M["cutoff_high"], scope)
    if r.empty:
        return [kpi_card("Polis berisiko", "0", "Tidak ada yang memenuhi kriteria", ORANGE)], \
            html.P("Tidak ada polis yang memenuhi kriteria.", className="empty")
    tot_par = d["premium_at_risk"].sum()
    kpis = [
        kpi_card("Polis berisiko tinggi", idn(len(r)), f"{pct(len(r) / len(d))} dari polis terfilter", ORANGE),
        kpi_card("Premi terancam", rp(r["premium_at_risk"].sum()),
                 f"{pct(r['premium_at_risk'].sum() / tot_par) if tot_par else '–'} dari total premium at risk", ORANGE),
        kpi_card("Total premi polis ini", rp(r["annual_premium"].sum()), "Premi tahunan sebelum dikalikan probabilitas", BLUE),
        kpi_card("Rata-rata probabilitas lapse", pct(r["lapse_prob"].mean()), f"Lapse aktual {pct(r['lapse'].mean())}", BLUE),
    ]
    cap_rows = 2500
    shown = r.head(cap_rows)
    t = shown.assign(
        lapse_prob_pct=shown["lapse_prob"] * 100,
        contacted=np.where(shown["contacted_before_renewal"], "Ya", "Belum"),
        agent=shown["agent_id"].fillna("–"),
    )
    table = dash_table.DataTable(
        id="r-table",
        columns=[
            {"id": "policy_id", "name": "Polis", "type": "text"},
            {"id": "product_line", "name": "Produk", "type": "text"},
            {"id": "region", "name": "Wilayah", "type": "text"},
            {"id": "channel", "name": "Channel", "type": "text"},
            {"id": "agent", "name": "Agen", "type": "text"},
            _num("annual_premium", "Premi tahunan", F_RP),
            _num("premium_change_pct", "Δ premi (%)", F_PCT_CHG),
            _num("lapse_prob_pct", "Prob. lapse", F_PCT1),
            _num("premium_at_risk", "Premi terancam", F_RP),
            {"id": "contacted", "name": "Dihubungi", "type": "text"},
            {"id": "risk_flags", "name": "Faktor risiko", "type": "text"},
        ],
        data=t[["policy_id", "product_line", "region", "channel", "agent", "annual_premium", "premium_change_pct",
                "lapse_prob_pct", "premium_at_risk", "contacted", "risk_flags"]].to_dict("records"),
        page_size=15, sort_action="native", filter_action="native", page_action="native",
        style_header=TABLE_STYLE["style_header"], style_cell=TABLE_STYLE["style_cell"],
        style_cell_conditional=NUMERIC_ALIGN + [{"if": {"column_id": "risk_flags"}, "minWidth": "220px"}],
        style_data_conditional=TABLE_STYLE["style_data_conditional"], style_table=TABLE_STYLE["style_table"],
    )
    note = html.P(f"Menampilkan {idn(len(shown))} polis dengan premi terancam terbesar dari {idn(len(r))}. "
                  "Gunakan Unduh CSV untuk daftar lengkap.", className="card-note") if len(r) > cap_rows else None
    return kpis, html.Div([table] + ([note] if note else []))


@app.callback(
    Output("r-dl", "data"),
    Input("r-dl-btn", "n_clicks"),
    [*[State(i.component_id, i.component_property) for i in FILTER_INPUTS], State("r-thr", "value"), State("r-scope", "value")],
    prevent_initial_call=True,
)
def download_risk(_, products, regions, channels, start, end, thr, scope):
    d = filter_df(products, regions, channels, start, end)
    r = risk_list(d, thr if thr is not None else M["cutoff_high"], scope)
    cols = ["policy_id", "renewal_date", "product_line", "region", "channel", "agent_id", "annual_premium",
            "premium_change_pct", "lapse_prob", "premium_at_risk", "risk_tier", "contacted_before_renewal", "risk_flags"]
    return dcc.send_data_frame(r[cols].to_csv, "polis_berisiko_tinggi.csv", index=False)


@app.callback(
    [Output("s-kpis", "children"), Output("s-summary", "children"), Output("g-gain", "figure"),
     Output("g-net", "figure"), Output("g-saved", "figure")],
    [*FILTER_INPUTS, Input("s-pct", "value"), Input("s-save", "value"), Input("s-cost", "value"),
     Input("s-rank", "value"), Input("s-scope", "value"), Input("s-dim", "value")],
)
def update_sim(products, regions, channels, start, end, pct_c, save, cost, rank_by, scope, dim):
    d = filter_df(products, regions, channels, start, end)
    pct_c = pct_c or 20
    save_rate = (save if save is not None else 32) / 100
    cost = cost if cost is not None else 0  # kosong = 0
    s = sim_calc(d, pct_c, save_rate, cost, scope or "all", rank_by or "prob") if not d.empty else None
    if s is None:
        e = empty_fig()
        return [], "Tidak ada polis pada cakupan ini.", e, e, e
    capture = s["act_target"] / s["act_pool"] if s["act_pool"] else 0
    kpis = [
        kpi_card("Polis dihubungi", idn(s["n"]), f"{pct(s['n'] / s['N'], 0)} dari {idn(s['N'])} polis dalam cakupan", BLUE),
        kpi_card("Premium at risk pada target", rp(s["par_target"]),
                 f"{pct(s['par_target'] / s['par_pool'], 0)} dari seluruh premium at risk cakupan", ORANGE),
        kpi_card("Premi terselamatkan (estimasi)", rp(s["saved"]), f"{pct(save_rate, 0)} × premium at risk target", BLUE),
        kpi_card("Biaya kampanye", rp(s["spend"]), f"{idn(s['n'])} kontak × {rp(cost)}", BLUE),
        kpi_card("Net benefit", rp(s["net"]),
                 f"ROI {idn(s['roi'], 1)}×" if np.isfinite(s["roi"]) else "ROI –", BLUE if s["net"] >= 0 else ORANGE),
        kpi_card("Lift vs target acak", f"{idn(s['lift'], 2)}×",
                 f"Target acak hanya menyelamatkan {rp(s['saved_random'])}", BLUE),
    ]
    summary = [
        html.Strong(f"Jika menghubungi {pct(s['n'] / s['N'], 0)} polis berisiko tertinggi ({idn(s['n'])} polis), "),
        f"diperkirakan {rp(s['saved'])} premi terselamatkan (net {rp(s['net'])} setelah biaya). ",
        f"Backtest historis: target ini memuat {pct(capture, 0)} dari premi yang benar-benar lapse ({rp(s['act_target'])} dari {rp(s['act_pool'])}).",
    ]
    return kpis, summary, fig_gain(s), fig_net_curve(s), fig_saved_by(s, save_rate, dim or "channel")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
