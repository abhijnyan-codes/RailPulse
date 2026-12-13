"""
dashboard/pages/1_Train_Analysis.py

Individual train analysis: search a train, see its KPIs, and explore it with
a chart builder. Reads only the `trains`, `journeys`, `stops` tables and the
`arrivals` view from schema.sql (no materialized-view columns are assumed).
"""
import html
from decimal import Decimal

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database.connection import get_connection
from src.ui.comparison import render_comparison

ACCENT, INK, MUTED, LINE = "#B3262E", "#1F2933", "#5B6573", "#E2E6EB"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CATS = ["Early", "On time (0-15)", "Minor (16-60)", "Major (61-180)", "Severe (180+)"]
BANDS = ["On time or early", "1-15 min late", "16-60 min late", "Over 60 min late"]
ORDERS = {"weekday": WEEKDAYS, "category": CATS, "band": BANDS}

DIMS = {"Month": "month", "Weekday": "weekday", "Hour": "hour", "Stop number": "seq",
        "Station": "station_code", "Delay category": "category", "Origin delay band": "band"}
TYPES = ["Line", "Bar", "Horizontal bar", "Scatter", "Box plot", "Histogram"]
PRESETS = {
    "1. Monthly punctuality trend": ("Month", "Punctuality, all stops (%)", "Line"),
    "2. Monthly average delay": ("Month", "Average delay (min)", "Bar"),
    "3. Punctuality by weekday": ("Weekday", "Punctuality, all stops (%)", "Bar"),
    "4. Punctuality by scheduled arrival hour": ("Hour", "Punctuality, all stops (%)", "Bar"),
    "5. Average delay along the route": ("Stop number", "Average delay (min)", "Line"),
    "6. Station comparison": ("Station", "Average delay (min)", "Horizontal bar"),
    "7. Delay category split": ("Delay category", "Arrivals", "Bar"),
    "8. Delay distribution": ("Arrival delay (min)", "Arrivals", "Histogram"),
    "9. Destination punctuality by origin delay": ("Origin delay band", "Destination punctuality (%)", "Bar"),
    "10. Delay spread by month": ("Month", "Arrival delay (min)", "Box plot"),
}

st.set_page_config(page_title="Train analysis | RailPulse", layout="wide")
st.markdown(f"""<style>
.stApp {{background:#F6F7F9}}
.kpi {{background:#fff;border:1px solid {LINE};border-radius:4px;padding:10px 12px}}
.kpi .l {{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:{MUTED}}}
.kpi .v {{font-size:24px;font-weight:700;color:{INK}}}
.kpi .s {{font-size:12px;color:{MUTED}}}
.badge {{display:inline-block;padding:2px 8px;border-radius:3px;font-size:12px;font-weight:700;border:1px solid {LINE}}}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner="Loading...")
def q(sql, params=None):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    finally:
        conn.close()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = pd.to_numeric(df[c])
    return df


def go_compare(train_number):
    st.session_state.update(mode="Multi-train comparison", compare=[train_number])


def apply_preset():
    x, y, t = PRESETS[st.session_state.preset]
    st.session_state.update(xvar=x, yvar=y, ctype=t)


def x_options(ctype):
    if ctype == "Histogram":
        return ["Arrival delay (min)"]
    return [d for d in DIMS if not (ctype == "Box plot" and d == "Delay category")]


def y_options(ctype, x):
    if ctype == "Histogram":
        return ["Arrivals"]
    if ctype == "Box plot":
        return ["Arrival delay (min)"]
    if x == "Delay category":
        return ["Arrivals", "Share of arrivals (%)"]
    ys = ["Punctuality, all stops (%)", "Average delay (min)", "Median delay (min)",
          "P90 delay (min)", "Arrivals"]
    if x in ("Month", "Weekday", "Hour", "Origin delay band"):
        ys.insert(1, "Destination punctuality (%)")
    if x in ("Month", "Weekday", "Origin delay band"):
        ys.append("Journeys")
    return ys


def aggregate(d, col, metric):
    if metric == "Destination punctuality (%)":
        d = d[d.is_final_stop]
    g = d.groupby(col, observed=True)
    delay = g["arrival_delay_min"]
    out = pd.DataFrame({"arrivals": delay.size()})
    if "unctuality" in metric:
        out["value"] = 100 * g["is_punctual"].mean()
    elif metric == "Average delay (min)":
        out["value"] = delay.mean()
    elif metric == "Median delay (min)":
        out["value"] = delay.median()
    elif metric == "P90 delay (min)":
        out["value"] = delay.quantile(0.9)
    elif metric == "Journeys":
        out["value"] = g["journey_id"].nunique()
    elif metric == "Share of arrivals (%)":
        out["value"] = 100 * out["arrivals"] / out["arrivals"].sum()
    else:
        out["value"] = out["arrivals"]
    return out.reset_index()


# ---------------------------------------------------------------- sidebar
trains = q("""SELECT t.train_number, t.train_name, t.category, count(*) AS journeys
              FROM trains t JOIN journeys j USING (train_number)
              GROUP BY 1, 2, 3 ORDER BY journeys DESC""")
bench = q("""SELECT 100 * avg(is_punctual::int) AS p,
                    100 * avg(is_punctual::int) FILTER (WHERE is_final_stop) AS d,
                    avg(arrival_delay_min) AS a FROM arrivals""").iloc[0]

with st.sidebar:
    st.markdown("**RailPulse India**")
    st.radio("Mode", ["Individual train analysis", "Multi-train comparison"], key="mode")

if st.session_state.mode == "Multi-train comparison":
    render_comparison(trains, q)
    st.stop()

with st.sidebar:
    text = st.text_input("Find a train", placeholder="Number or name")
    cats = ["All categories"] + sorted(trains.category.unique())
    cat = st.selectbox("Category", cats)
    f = trains if cat == cats[0] else trains[trains.category == cat]
    if text:
        f = f[f.train_number.str.contains(text, case=False, regex=False)
              | f.train_name.str.contains(text, case=False, regex=False)]
    st.caption(f"{len(f)} trains")
    if f.empty:
        st.warning("No trains match.")
        st.stop()
    labels = {r.train_number: f"{r.train_number} · {r.train_name} · {r.journeys}j"
              for r in f.itertuples()}
    with st.container(height=320):
        tn = st.radio("Trains", list(labels), format_func=labels.get,
                      label_visibility="collapsed")

# ---------------------------------------------------------------- data
meta = trains[trains.train_number == tn].iloc[0]
runs = q("""SELECT j.journey_id, j.start_date, j.origin_station, j.destination_station,
                   j.n_stops, s.departure_delay_min AS origin_delay
            FROM journeys j JOIN stops s ON s.journey_id = j.journey_id AND s.seq = 1
            WHERE j.train_number = %s""", (tn,))
arr = q("""SELECT journey_id, seq, station_code, scheduled_arrival, arrival_delay_min,
                  is_final_stop, is_punctual FROM arrivals WHERE train_number = %s""", (tn,))
if arr.empty:
    st.warning("No arrival data for this train.")
    st.stop()

arr = arr.merge(runs[["journey_id", "start_date", "origin_delay"]], on="journey_id")
arr["start_date"] = pd.to_datetime(arr["start_date"])
sched = pd.to_datetime(arr["scheduled_arrival"], utc=True).dt.tz_convert("Asia/Kolkata")
arr["month"] = arr["start_date"].dt.strftime("%Y-%m")
arr["weekday"] = sched.dt.day_name()
arr["hour"] = sched.dt.hour
arr["category"] = pd.cut(arr["arrival_delay_min"], [-float("inf"), -1, 15, 60, 180, float("inf")],
                         labels=CATS).astype(str)
arr["band"] = pd.cut(arr["origin_delay"], [-float("inf"), 0, 15, 60, float("inf")],
                     labels=BANDS).astype(str)

# ---------------------------------------------------------------- header + KPIs
with st.container(border=True):
    a, b = st.columns([5, 1])
    route = f"{runs.origin_station.mode()[0]} → {runs.destination_station.mode()[0]} · {int(runs.n_stops.max())} stops"
    a.markdown(
        f"<span class='badge' style='background:{ACCENT};color:#fff;border-color:{ACCENT}'>{html.escape(tn)}</span> "
        f"<span class='badge'>{html.escape(meta.category)}</span> "
        f"<span style='color:{MUTED};font-size:12px'>{html.escape(route)}</span>",
        unsafe_allow_html=True)
    a.subheader(meta.train_name)
    a.caption(f"Observed {runs.start_date.min()} to {runs.start_date.max()} · source: PostgreSQL `arrivals` view")
    b.button("Compare this train", on_click=go_compare, args=(tn,))

dest = arr[arr.is_final_stop]
d = arr["arrival_delay_min"]
cards = [
    ("Journeys", f"{runs.shape[0]:,}", "Recorded runs"),
    ("Arrivals", f"{len(arr):,}", "Observations"),
    ("Overall punct.", f"{100 * arr.is_punctual.mean():.1f}%", f"Sample {bench.p:.1f}%"),
    ("Dest. punct.", f"{100 * dest.is_punctual.mean():.1f}%", f"Sample {bench.d:.1f}%"),
    ("Avg delay", f"{d.mean():+.1f} min", f"Sample {bench.a:+.1f} min"),
    ("Median delay", f"{d.median():.0f} min", "50th percentile"),
    ("P90 delay", f"{d.quantile(0.9):.0f} min", "90th percentile"),
]
for col, (label, value, sub) in zip(st.columns(7), cards):
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)
if runs.shape[0] < 30:
    st.warning("Fewer than 30 journeys: treat these figures as indicative only.")

# ---------------------------------------------------------------- graph explorer
for k, v in (("xvar", "Month"), ("yvar", "Punctuality, all stops (%)"), ("ctype", "Line")):
    st.session_state.setdefault(k, v)

with st.container(border=True):
    st.subheader("Interactive graph explorer")
    r1, r2 = st.columns(3), st.columns(3)
    r1[0].selectbox("Analysis view", list(PRESETS), key="preset", on_change=apply_preset)
    ctype = r2[0].selectbox("Chart type", TYPES, key="ctype")

    xs = x_options(ctype)
    if st.session_state.xvar not in xs:
        st.session_state.xvar = xs[0]
    xvar = r1[1].selectbox("X variable", xs, key="xvar")

    ys = y_options(ctype, xvar)
    if st.session_state.yvar not in ys:
        st.session_state.yvar = ys[0]
    yvar = r1[2].selectbox("Y metric", ys, key="yvar")

    period = r2[1].selectbox("Date range", [
        "Full period", "Complete months (Mar 2025 - Jan 2026)", "Last 6 months", "Last 3 months"])
    stations = arr.groupby("station_code")["seq"].median().sort_values().index.tolist()
    station = r2[2].selectbox("Station filter", [f"All route stations ({len(stations)})"] + stations)
    st.caption("Only valid X, Y and chart combinations are offered.")

    v = arr
    if period.startswith("Complete"):
        v = v[(v.start_date >= pd.Timestamp("2025-03-01")) & (v.start_date <= pd.Timestamp("2026-01-31"))]
    elif period.startswith("Last"):
        v = v[v.start_date > v.start_date.max() - pd.DateOffset(months=int(period.split()[1]))]
    if not station.startswith("All"):
        v = v[v.station_code == station]
    if v.empty:
        st.info("No data for this selection.")
        st.stop()

    col = DIMS.get(xvar)
    style = dict(color_discrete_sequence=[ACCENT], category_orders=ORDERS)
    if ctype == "Histogram":
        fig = px.histogram(v, x="arrival_delay_min", nbins=40, **style)
        fig.update_layout(xaxis_title="Arrival delay (min)", yaxis_title="Arrivals")
    elif ctype == "Box plot":
        fig = px.box(v, x=col, y="arrival_delay_min", **style)
        fig.update_layout(xaxis_title=xvar, yaxis_title="Arrival delay (min)")
    else:
        t = aggregate(v, col, yvar)
        kw = dict(hover_data={"arrivals": True}, **style)
        if ctype == "Horizontal bar":
            fig = px.bar(t.sort_values("value"), x="value", y=col, orientation="h", **kw)
            fig.update_layout(xaxis_title=yvar, yaxis_title=xvar)
        else:
            plot = {"Line": px.line, "Bar": px.bar, "Scatter": px.scatter}[ctype]
            extra = {"markers": True} if ctype == "Line" else {}
            fig = plot(t, x=col, y="value", **extra, **kw)
            fig.update_layout(xaxis_title=xvar, yaxis_title=yvar)
        fig.update_layout(title=f"{yvar} by {xvar.lower()}")
    if xvar == "Hour" and ctype != "Horizontal bar":
        fig.update_xaxes(dtick=1)
    fig.update_layout(template="simple_white", height=420, showlegend=False,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{v.journey_id.nunique():,} journeys · {len(v):,} arrival observations in this view. "
               "Arrival delays accumulate along a journey and do not show that a station caused them. "
               "Sample of 300 trains, not all-India statistics.")