import logging
from decimal import Decimal

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database.connection import get_connection

logger = logging.getLogger(__name__)

st.set_page_config(page_title="RailPulse India", page_icon="🚆", layout="wide")


# ---------------------------------------------------------------
# Data access
# ---------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner="Loading data...")
def run_query(sql: str) -> pd.DataFrame:
    """Run a read-only query, close the connection, return a DataFrame.

    Cached for an hour, so Streamlit reruns (every click) do not hit the
    database again.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            columns = [c.name for c in cur.description]
            df = pd.DataFrame(cur.fetchall(), columns=columns)
    finally:
        conn.close()

    # PostgreSQL NUMERIC arrives as Decimal objects; convert for Plotly
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, Decimal)).any():
            df[col] = pd.to_numeric(df[col])
    return df


OVERVIEW_SQL = """
SELECT (SELECT count(*) FROM trains)                                 AS trains,
       (SELECT count(*) FROM journeys)                               AS journeys,
       count(*)                                                      AS arrivals,
       100.0 * avg(is_punctual::int)                                 AS punctuality_pct,
       100.0 * avg(is_punctual::int) FILTER (WHERE is_final_stop)    AS destination_punctuality_pct,
       avg(arrival_delay_min)                                        AS avg_delay_min
FROM arrivals
"""

MONTHLY_SQL = """
SELECT month, punctuality_pct, destination_punctuality_pct
FROM mv_monthly_reliability
ORDER BY month
"""


def load(sql: str) -> pd.DataFrame:
    """Load data; on failure show a generic message (details go to the log,
    not to the page, so a public app never leaks connection details)."""
    try:
        return run_query(sql)
    except Exception:
        logger.exception("Query failed")
        st.error("Could not load data. Please check the database connection.")
        st.stop()


# ---------------------------------------------------------------
# Page
# ---------------------------------------------------------------

st.title("🚆 RailPulse India")
st.caption(
    "Indian Railways — delay and arrival reliability analytics "
    "(300 selected trains, 8 Feb 2025 – 7 Feb 2026)"
)

overview = load(OVERVIEW_SQL).iloc[0]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Trains", f"{int(overview['trains']):,}")
c2.metric("Journeys", f"{int(overview['journeys']):,}")
c3.metric("Punctuality, all stops", f"{overview['punctuality_pct']:.1f}%")
c4.metric("Punctuality, destination", f"{overview['destination_punctuality_pct']:.1f}%")
c5.metric("Average arrival delay", f"{overview['avg_delay_min']:.1f} min")
st.caption("Punctual = arrival delay of 15 minutes or less, early arrivals included.")

st.divider()
st.subheader("Monthly punctuality")

monthly = load(MONTHLY_SQL)
monthly["month"] = pd.to_datetime(monthly["month"])

zoom = st.toggle("Zoom the y-axis to the data range", value=False)

fig = px.line(
    monthly,
    x="month",
    y=["punctuality_pct", "destination_punctuality_pct"],
    markers=True,
    labels={"month": "Month", "value": "Punctuality (%)", "variable": "Metric"},
)
fig.update_layout(legend_title_text="", hovermode="x unified")
if not zoom:
    fig.update_yaxes(range=[0, 100])

st.plotly_chart(fig, width="stretch")

st.caption(
    "Sample of 300 trains, not the whole network. "
    "Journeys with missing arrival times were excluded."
)