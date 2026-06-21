"""
UAC Program — Care Capacity Analytics Dashboard
Phase 3 deliverable: Streamlit Web Application

Run with:  streamlit run app.py
Expects:  data/uac_clean_daily.csv  (output of Phase 1 notebook)
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ----------------------------------------------------------------------------
# Page config & light theming
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="UAC Care Capacity Monitor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#2A6F77"        # deep teal — calm, institutional, not alarmist
ACCENT_WARN = "#C75D3A"   # muted terracotta for stress signals
ACCENT_RELIEF = "#5B8C5A" # muted sage for relief signals
NEUTRAL_TEXT = "#2E2E2E"
GRID = "#080458"


st.markdown(f"""
<style>
.main {{ background-color: #FAFAF7; }}
h1, h2, h3 {{ color: {NEUTRAL_TEXT}; font-family: 'Georgia', serif; }}
[data-testid="stMetricValue"] {{ font-size: 1.7rem; color: {ACCENT}; }}
[data-testid="stMetricLabel"] {{ font-size: 0.85rem; color: #6B6B66; text-transform: uppercase; letter-spacing: 0.04em;}}
.block-container {{ padding-top: 2rem; }}
div[data-testid="stSidebarContent"] {{ background-color: #080458; }}
.flag-banner {{
    background-color: #FCEFE9; border-left: 4px solid {ACCENT_WARN};
    padding: 0.6rem 1rem; border-radius: 4px; font-size: 0.85rem; color: #5A3A2A;
}}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_data(path="data/uac_clean_daily.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Could not find `data/uac_clean_daily.csv`. Run the Phase 1 notebook first, "
        "and make sure this app is launched from a folder containing a `data/` subfolder "
        "with that file in it."
    )
    st.stop()

# ----------------------------------------------------------------------------
# Sidebar — user controls
# ----------------------------------------------------------------------------
st.sidebar.title("UAC Care Capacity Monitor")
st.sidebar.caption("HHS / CBP unaccompanied children care pipeline")

st.sidebar.markdown("### Date Range")
min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Select reporting window",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

st.sidebar.markdown("### Time Granularity")
granularity = st.sidebar.radio("Aggregate by", ["Daily", "Weekly", "Monthly"], horizontal=False)

st.sidebar.markdown("### Metric Toggles")
show_cbp = st.sidebar.checkbox("CBP Custody", value=True)
show_hhs = st.sidebar.checkbox("HHS Care", value=True)
show_total = st.sidebar.checkbox("Total System Load", value=True)
show_rolling = st.sidebar.checkbox("Show 7d / 14d rolling averages", value=True)
show_unreported = st.sidebar.checkbox("Highlight reconstructed (interpolated) days", value=False)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data quality note: ~33% of calendar days in this dataset are reconstructed via "
    "interpolation due to irregular underlying reporting cadence. See the **Data Quality** "
    "tab for details."
)

# ----------------------------------------------------------------------------
# Filter to selected window
# ----------------------------------------------------------------------------
mask = (df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)
view = df.loc[mask].copy()

GRAN_MAP = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}
freq = GRAN_MAP[granularity]

agg_cols = [
    "Children apprehended and placed in CBP custody",
    "Children in CBP custody",
    "Children transferred out of CBP custody",
    "Children in HHS Care",
    "Children discharged from HHS Care",
    "Total System Load",
    "Net Daily Intake",
]
if freq != "D":
    agg = view.set_index("Date")[agg_cols].resample(freq).mean().reset_index()
else:
    agg = view[["Date"] + agg_cols].copy()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("Care Capacity Monitor")
st.caption(
    f"Unaccompanied Alien Children (UAC) Program · {start_date:%b %d, %Y} – {end_date:%b %d, %Y} "
    f"· {granularity.lower()} view"
)

# ----------------------------------------------------------------------------
# KPI Summary Cards
# ----------------------------------------------------------------------------
latest = view.iloc[-1] if len(view) else None
prev = view.iloc[-2] if len(view) > 1 else None

def delta_str(curr, prior):
    if prior is None or pd.isna(curr) or pd.isna(prior):
        return None
    diff = curr - prior
    return f"{diff:+.0f}"

if latest is not None:
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Children Under Care",
        f"{latest['Total System Load']:,.0f}",
        delta_str(latest["Total System Load"], prev["Total System Load"]) if prev is not None else None,
    )
    c2.metric(
        "Net Intake Pressure",
        f"{latest['Net Daily Intake']:+,.0f}" if pd.notna(latest["Net Daily Intake"]) else "—",
        help="Transfers into HHS minus Discharges from HHS, most recent reported day",
    )
    vol = latest.get("Care Load Volatility Index", np.nan)
    c3.metric(
        "Care Load Volatility Index",
        f"{vol:,.0f}" if pd.notna(vol) else "—",
        help="7-day rolling standard deviation of Total System Load",
    )
    streak = latest.get("positive_intake_streak", np.nan)
    c4.metric(
        "Backlog Accumulation",
        f"{int(streak)} day(s)" if pd.notna(streak) else "—",
        help="Consecutive days of positive Net Daily Intake. 3+=early warning, 7+=sustained, 14+=severe",
    )
    dor = latest.get("Discharge Offset Ratio", np.nan)
    c5.metric(
        "Discharge Offset Ratio",
        f"{dor:.2f}" if pd.notna(dor) else "—",
        help="Discharges from HHS ÷ Transfers into HHS — ability to relieve load",
    )

    if pd.notna(streak) and streak >= 7:
        st.markdown(
            f'<div class="flag-banner">⚠ Sustained backlog: {int(streak)} consecutive days of '
            f'positive net intake pressure as of the most recent report.</div>',
            unsafe_allow_html=True,
        )
    elif pd.notna(streak) and streak >= 3:
        st.markdown(
            f'<div class="flag-banner">Early warning: {int(streak)} consecutive days of '
            f'positive net intake pressure.</div>',
            unsafe_allow_html=True,
        )
else:
    st.warning("No data in the selected date range.")

st.markdown("---")

# ----------------------------------------------------------------------------
# Tabs = Core Modules
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "System Load Overview",
    "CBP vs HHS Comparison",
    "Net Intake & Backlog",
    "Data Quality",
])

# --- Tab 1: System Load Overview -------------------------------------------
with tab1:
    fig = go.Figure()
    if show_total:
        fig.add_trace(go.Scatter(
            x=agg["Date"], y=agg["Total System Load"],
            name="Total System Load", line=dict(color=ACCENT, width=2),
        ))
    if show_rolling and freq == "D":
        view_sorted = view.sort_values("Date")
        fig.add_trace(go.Scatter(
            x=view_sorted["Date"], y=view_sorted["Total System Load (7d avg)"],
            name="7-day avg", line=dict(color="#A8763E", width=1.5, dash="dot"),
        ))
        fig.add_trace(go.Scatter(
            x=view_sorted["Date"], y=view_sorted["Total System Load (14d avg)"],
            name="14-day avg", line=dict(color="#6B8E9C", width=1.5, dash="dash"),
        ))
    if show_unreported and freq == "D":
        gaps = view[~view["is_reported"]]
        fig.add_trace(go.Scatter(
            x=gaps["Date"], y=gaps["Total System Load"],
            name="Reconstructed day", mode="markers",
            marker=dict(color=ACCENT_WARN, size=4, opacity=0.6),
        ))
    fig.update_layout(
        height=440, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08),
        yaxis_title="Children under care", xaxis_title=None,
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Total System Load = Children in CBP Custody + Children in HHS Care. "
        "Use the granularity control in the sidebar to smooth daily reporting noise."
    )

# --- Tab 2: CBP vs HHS Comparison -------------------------------------------
with tab2:
    fig2 = go.Figure()
    if show_cbp:
        fig2.add_trace(go.Scatter(
            x=agg["Date"], y=agg["Children in CBP custody"],
            name="CBP Custody", line=dict(color=ACCENT_WARN, width=2),
        ))
    if show_hhs:
        fig2.add_trace(go.Scatter(
            x=agg["Date"], y=agg["Children in HHS Care"],
            name="HHS Care", line=dict(color=ACCENT, width=2),
        ))
    fig2.update_layout(
        height=420, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08),
        yaxis_title="Children",
    )
    fig2.update_xaxes(gridcolor=GRID)
    fig2.update_yaxes(gridcolor=GRID)
    st.plotly_chart(fig2, use_container_width=True)

    avg_cbp_share = (view["Children in CBP custody"] / view["Total System Load"]).mean()
    avg_hhs_share = (view["Children in HHS Care"] / view["Total System Load"]).mean()
    colA, colB = st.columns(2)
    colA.metric("Avg. share of load — CBP Custody", f"{avg_cbp_share:.1%}")
    colB.metric("Avg. share of load — HHS Care", f"{avg_hhs_share:.1%}")
    st.caption(
        "HHS Care typically carries the larger share of total load, consistent with its role "
        "as the longer-dwell-time stage of the pipeline (medical/psychological screening, "
        "sponsor vetting), versus CBP custody's intended role as a short transient stage."
    )

# --- Tab 3: Net Intake & Backlog --------------------------------------------
with tab3:
    fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45],
                          vertical_spacing=0.08)

    colors = [ACCENT_WARN if v >= 0 else ACCENT_RELIEF for v in agg["Net Daily Intake"].fillna(0)]
    fig3.add_trace(go.Bar(x=agg["Date"], y=agg["Net Daily Intake"], marker_color=colors,
                           name="Net Daily Intake"), row=1, col=1)

    streak_view = view.sort_values("Date")
    fig3.add_trace(go.Scatter(
        x=streak_view["Date"], y=streak_view["positive_intake_streak"],
        name="Positive-intake streak (days)", line=dict(color=ACCENT, width=1.5),
        fill="tozeroy",
    ), row=2, col=1)
    fig3.add_hline(y=3, line_dash="dot", line_color="#999", row=2, col=1,
                    annotation_text="early warning (3d)")
    fig3.add_hline(y=7, line_dash="dot", line_color=ACCENT_WARN, row=2, col=1,
                    annotation_text="sustained (7d)")

    fig3.update_layout(
        height=560, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
    )
    fig3.update_yaxes(title_text="Net daily intake", row=1, col=1, gridcolor=GRID)
    fig3.update_yaxes(title_text="Streak (days)", row=2, col=1, gridcolor=GRID)
    fig3.update_xaxes(gridcolor=GRID)
    st.plotly_chart(fig3, use_container_width=True)

    st.caption(
        "Net Daily Intake = Transfers into HHS − Discharges from HHS. Terracotta bars = pressure "
        "building; sage bars = system relieving. Backlog thresholds (analyst-defined): "
        "3+ consecutive days = early warning, 7+ = sustained backlog, 14+ = severe backlog."
    )

# --- Tab 4: Data Quality -----------------------------------------------------
with tab4:
    st.subheader("Transparency on data limitations")

    total_days = len(view)
    reported_days = int(view["is_reported"].sum())
    recon_days = total_days - reported_days
    breach_days = int(view["flag_transfer_exceeds_cbp"].fillna(False).sum())

    q1, q2, q3 = st.columns(3)
    q1.metric("Days in selected window", f"{total_days:,}")
    q2.metric("Originally reported", f"{reported_days:,}", f"{reported_days/total_days:.0%}" if total_days else None)
    q3.metric("Reconstructed (interpolated)", f"{recon_days:,}", f"{recon_days/total_days:.0%}" if total_days else None)

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=view["Date"], y=[1] * len(view),
        mode="markers",
        marker=dict(
            color=np.where(view["is_reported"], ACCENT, ACCENT_WARN),
            size=6, symbol="line-ns", line=dict(width=2, color=np.where(view["is_reported"], ACCENT, ACCENT_WARN)),
        ),
        showlegend=False,
    ))
    fig4.update_layout(
        height=140, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(visible=False), xaxis_title=None,
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("Teal = originally reported day. Terracotta = reconstructed via interpolation (stock variables only).")

    st.markdown("##### Logical constraint violations")
    st.write(
        f"On **{breach_days}** of {reported_days} originally-reported days "
        f"(**{breach_days/reported_days:.1%}**), Transfers Out of CBP Custody exceeded the "
        f"reported CBP Custody figure for that day. This is treated as a known limitation of "
        f"independently-reported counters — not corrected — and is preserved here for transparency."
    )
    if breach_days:
        breach_tbl = view.loc[view["flag_transfer_exceeds_cbp"] == True,
                               ["Date", "Children in CBP custody", "Children transferred out of CBP custody",
                                "breach_transfer_cbp"]].rename(columns={
            "Children in CBP custody": "CBP Custody",
            "Children transferred out of CBP custody": "Transfers Out",
            "breach_transfer_cbp": "Breach size",
        })
        st.dataframe(breach_tbl, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption(
    "UAC Care Capacity Analytics · Built on HHS-reported program data, 2023–2025 · "
    "Diagnostic/monitoring dashboard — not a predictive forecasting tool."
)
