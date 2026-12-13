import pandas as pd
import plotly.express as px
import streamlit as st

COLORS = ["#B3262E", "#1F4E79", "#4A5568", "#C2703D", "#4C8C5A"]
CATS = ["Early", "On time (0-15)", "Minor (16-60)", "Major (61-180)", "Severe (180+)"]
CAT_COLORS = ["#7FA6C9", "#1F5A8C", "#D9A441", "#C0652E", "#9E2B2B"]
MAX_TRAINS = 5
METRICS = {
    "Punctuality (%)": "punct", "Destination punctuality (%)": "dest",
    "Average delay (min)": "avg", "Median delay (min)": "med",
    "P90 delay (min)": "p90", "Arrivals": "arrivals", "Journeys": "journeys",
}
VIZ = ["Bar chart", "Horizontal bar", "Monthly trend (line)", "Delay category split",
       "Delay distribution (box plot)", "Delay histogram (overlay)"]
METRIC_VIZ = VIZ[:3]
RANGES = ["Full period", "Complete months (Mar 2025 - Jan 2026)", "Last 6 months", "Last 3 months"]


def add_train(tn):
    if tn not in st.session_state.compare and len(st.session_state.compare) < MAX_TRAINS:
        st.session_state.compare = st.session_state.compare + [tn]


def remove_train(tn):
    st.session_state.compare = [t for t in st.session_state.compare if t != tn]


def compute(d, keys, key):
    if key == "dest":
        d = d[d.is_final_stop]
    g = d.groupby(keys, observed=True)
    delay = g["arrival_delay_min"]
    s = {"punct": lambda: 100 * g["is_punctual"].mean(), "dest": lambda: 100 * g["is_punctual"].mean(),
         "avg": delay.mean, "med": delay.median, "p90": lambda: delay.quantile(0.9),
         "arrivals": g.size, "journeys": lambda: g["journey_id"].nunique()}[key]()
    return s.rename("value").reset_index()


def render_comparison(trains, q):
    st.session_state.setdefault("compare", [])
    meta = trains.set_index("train_number")
    cohort = [t for t in st.session_state.compare if t in meta.index]

    # ------------------------------------------------------------ sidebar
    with st.sidebar:
        st.markdown("**Add trains to cohort**")
        text = st.text_input("Search", placeholder="Train number or name", key="cmp_text")
        cats = ["All categories"] + sorted(trains.category.unique())
        cat = st.selectbox("Category filter", cats, key="cmp_cat")
        minj = st.selectbox("Minimum journey count", ["Any sample size", "30+", "100+", "200+"], key="cmp_min")
        f = trains[~trains.train_number.isin(cohort)]
        if cat != cats[0]:
            f = f[f.category == cat]
        if minj != "Any sample size":
            f = f[f.journeys >= int(minj.rstrip("+"))]
        if text:
            f = f[f.train_number.str.contains(text, case=False, regex=False)
                  | f.train_name.str.contains(text, case=False, regex=False)]
        with st.container(height=260):
            for r in f.head(40).itertuples():
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{r.train_number}** {r.train_name}  \n{r.category} · {r.journeys}j")
                c2.button("Add", key=f"add_{r.train_number}", on_click=add_train,
                          args=(r.train_number,), disabled=len(cohort) >= MAX_TRAINS)
        st.markdown(f"**Selected cohort** ({len(cohort)}/{MAX_TRAINS})")
        for i, tn in enumerate(cohort):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"<span style='color:{COLORS[i]}'>■</span> **{tn}** {meta.loc[tn, 'train_name']}",
                        unsafe_allow_html=True)
            c2.button("×", key=f"rm_{tn}", on_click=remove_train, args=(tn,))

    # ------------------------------------------------------------ header
    with st.container(border=True):
        a, b = st.columns([4, 1])
        a.subheader("Multi-train comparison")
        a.caption("Side-by-side reliability benchmarking across selected trains.")
        b.caption("Minimum 2 trains required")
    if len(cohort) < 2:
        st.info("Select at least 2 trains in the sidebar to start comparing.")
        return

    warn_slot = st.container()
    explorer = st.container(border=True)
    with explorer:
        st.subheader("Comparison graph explorer")
        c1, c2, c3 = st.columns(3)
        viz = c1.selectbox("Visualization type", VIZ)
        metric = c2.selectbox("Comparison metric", list(METRICS), disabled=viz not in METRIC_VIZ)
        period = c3.selectbox("Date range", RANGES, key="cmp_period")

    # ------------------------------------------------------------ data
    d = q("""SELECT train_number, journey_id, start_date, arrival_delay_min, is_final_stop, is_punctual
             FROM arrivals WHERE train_number = ANY(%s)""", (cohort,))
    stops = q("SELECT train_number, max(n_stops) AS stops FROM journeys "
              "WHERE train_number = ANY(%s) GROUP BY 1", (cohort,)).set_index("train_number")["stops"]
    d["start_date"] = pd.to_datetime(d["start_date"])
    if period.startswith("Complete"):
        d = d[(d.start_date >= pd.Timestamp("2025-03-01")) & (d.start_date <= pd.Timestamp("2026-01-31"))]
    elif period.startswith("Last"):
        d = d[d.start_date > d.start_date.max() - pd.DateOffset(months=int(period.split()[1]))]
    if d.empty:
        st.info("No data for this selection.")
        return

    summary = pd.DataFrame({k: compute(d, "train_number", k).set_index("train_number")["value"]
                            for k in METRICS.values()})
    summary = summary.reindex([t for t in cohort if t in summary.index])
    summary["label"] = [f"{t} (n={int(j)})" for t, j in zip(summary.index, summary.journeys)]
    cmap = dict(zip(summary.label, COLORS))
    d = d[d.train_number.isin(summary.index)].copy()
    d["label"] = d.train_number.map(summary.label)
    d["month"] = d.start_date.dt.strftime("%Y-%m")
    d["category"] = pd.cut(d["arrival_delay_min"], [-float("inf"), -1, 15, 60, 180, float("inf")],
                           labels=CATS).astype(str)
    missing = [t for t in cohort if t not in summary.index]

    # ------------------------------------------------------------ comparability warning
    j, s = summary.journeys, stops.reindex(summary.index)
    with warn_slot:
        st.warning(
            f"Sample size and route comparability: journey counts range from n={int(j.min())} to "
            f"n={int(j.max())} ({100 * (j.max() - j.min()) / j.max():.0f}% difference) and route stops "
            f"from {int(s.min())} to {int(s.max())}. Trains with more stops have more chances to be "
            "late, so compare destination punctuality, median and P90 delay, not raw averages alone.")
        if j.min() < 30:
            st.warning("At least one train has fewer than 30 journeys: its figures are indicative only.")
        if missing:
            st.caption(f"No data in this date range for: {', '.join(missing)}")

    # ------------------------------------------------------------ chart
    key = METRICS[metric]
    common = dict(color="label", color_discrete_map=cmap)
    legend = False
    if viz == "Bar chart":
        fig = px.bar(summary, x="label", y=key, **common)
        fig.update_layout(xaxis_title="Train (journeys)", yaxis_title=metric)
    elif viz == "Horizontal bar":
        fig = px.bar(summary.sort_values(key), x=key, y="label", orientation="h", **common)
        fig.update_layout(xaxis_title=metric, yaxis_title="Train (journeys)")
    elif viz == "Monthly trend (line)":
        fig = px.line(compute(d, ["label", "month"], key), x="month", y="value", markers=True, **common)
        fig.update_layout(xaxis_title="Month (journey start)", yaxis_title=metric)
        legend = True
    elif viz == "Delay category split":
        c = d.groupby(["label", "category"]).size().rename("n").reset_index()
        c["share"] = 100 * c.n / c.groupby("label").n.transform("sum")
        fig = px.bar(c, x="share", y="label", color="category", orientation="h",
                     category_orders={"category": CATS}, color_discrete_sequence=CAT_COLORS)
        fig.update_layout(xaxis_title="Share of arrivals (%)", yaxis_title="Train (journeys)")
        legend = True
    elif viz == "Delay distribution (box plot)":
        fig = px.box(d, x="label", y="arrival_delay_min", **common)
        fig.update_layout(xaxis_title="Train (journeys)", yaxis_title="Arrival delay (min)")
    else:
        fig = px.histogram(d, x="arrival_delay_min", barmode="overlay", opacity=0.55,
                           histnorm="percent", nbins=60, range_x=[-30, 300], **common)
        fig.update_layout(xaxis_title="Arrival delay (min), axis capped at 300", yaxis_title="% of arrivals")
        legend = True
    fig.update_layout(template="simple_white", height=420, showlegend=legend, legend_title_text="",
                      margin=dict(l=10, r=10, t=30, b=10))
    with explorer:
        st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------ table
    st.subheader("Cohort reliability breakdown")
    tbl = pd.DataFrame({
        "Train": [f"{t} · {meta.loc[t, 'train_name']}" for t in summary.index],
        "Category": [meta.loc[t, "category"] for t in summary.index],
        "Stops": s.values, "Journeys": j.values, "Arrivals": summary.arrivals.values,
        "Punctuality %": summary.punct.values, "Dest. punct. %": summary.dest.values,
        "Avg delay (min)": summary.avg.values, "Median (min)": summary.med.values,
        "P90 (min)": summary.p90.values,
    }).round(1)
    st.dataframe(tbl, hide_index=True, width="stretch")
    st.download_button("Download CSV", tbl.to_csv(index=False), "train_comparison.csv", "text/csv")
    st.caption("Sample of 300 trains, not all-India statistics. Arrival delays accumulate along a journey.")