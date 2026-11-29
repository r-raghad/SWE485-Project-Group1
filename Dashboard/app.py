"""
SWE485 - Group 1
Executive Credit Risk Decision-Support Dashboard (Phase 2 - Part C)

Brings together the work of the whole project in one interface:
  - Phase 1  : Random Forest default predictions        (Supervised_Learning/)
  - Phase 2A : K-Means customer segments                 (Unsupervised_Learning/)
  - Phase 2B : Gemini decision memos, prompt PT-02       (Generative_AI/)

Run from the repository root:
    streamlit run Dashboard/app.py

Optional (live AI memos): put a Gemini API key in .streamlit/secrets.toml
    GEMINI_API_KEY = "your-key"
The key is never stored in the repository.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Paths (relative to the repository root, so the app works locally and online)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Dataset"
SUP_DIR = ROOT / "Supervised_Learning"
UNSUP_DIR = ROOT / "Unsupervised_Learning" / "clustering_results"
GENAI_DIR = ROOT / "Generative_AI"

TARGET = "default.payment.next.month"
THRESHOLD = 0.5  # decision threshold used by the Random Forest in Phase 1
GEMINI_MODEL = "gemini-3.5-flash"  # same model used in Phase2_Generative_AI.ipynb

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
MONTHS = ["September", "August", "July", "June", "May", "April"]  # PAY_0 = September

# Same colors everywhere
NAVY, TEAL, INK, MUTED, LINE = "#0B1F3A", "#0E7C86", "#1F2A37", "#6B7785", "#E3E8EF"
RISK_COLORS = {"Low": "#2A9D8F", "Medium": "#E9B949", "High": "#E05D44"}
ACTION_COLORS = {
    "Standard monitoring": "#2A9D8F",
    "Enhanced monitoring": "#E9B949",
    "Manual review": "#F08A4B",
    "Urgent intervention": "#E05D44",
}

# Same text as MODEL_DRIVERS in Phase2_Generative_AI.ipynb (used by prompt PT-02)
MODEL_DRIVERS = """\
- The two strongest drivers are the most recent repayment status (PAY_0)
  and the number of late months in the last 6 months (MONTHS_LATE).
- Next come utilization (latest bill / credit limit) and the repayment
  status of earlier months (PAY_2, PAY_3).
- Bill and payment amounts have a smaller effect.
- Demographics (age, education) have almost no influence on the model."""

st.set_page_config(page_title="Credit Risk Executive Dashboard", page_icon="💳", layout="wide")

# ---------------------------------------------------------------------------
# Visual identity: one font, a navy/teal palette and the same chart style everywhere
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stMetric, button, input, label {{
    font-family: 'IBM Plex Sans', sans-serif !important;
}}
.block-container {{ padding-top: 3.2rem; }}

/* Header banner */
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #123A5E 60%, {TEAL} 100%);
         color: white; padding: 26px 32px; border-radius: 14px; margin-bottom: 18px; }}
.hero h1 {{ color: white; font-size: 2rem; font-weight: 700; margin: 0; padding: 0; }}
.hero p {{ color: #C9D6E3; margin: 6px 0 0 0; font-size: 0.95rem; }}

/* Tabs */
.stTabs [role="tablist"] {{ gap: 6px; }}
.stTabs [role="tab"] {{ background: #F3F6F9; border-radius: 8px 8px 0 0; padding: 8px 18px !important;
                        font-weight: 600; color: {MUTED}; border-bottom: none !important; box-shadow: none !important; }}
.stTabs [role="tab"]::after, .stTabs [role="tab"]::before {{ display: none !important; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {NAVY} !important; color: white !important; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: white !important; }}
.stTabs .react-aria-SelectionIndicator {{ background: {TEAL} !important; }}

/* KPI cards */
[data-testid="stMetric"] {{ background: white; border: 1px solid {LINE};
    border-left: 5px solid {TEAL}; border-radius: 10px; padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(11,31,58,0.06); }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.8rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.04em; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 700; font-size: 1.6rem; }}

/* Section titles */
h2, h3 {{ color: {NAVY} !important; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: #F3F6F9; border-right: 1px solid {LINE}; }}
span[data-tag] {{ background: {NAVY} !important; }}

/* Sliders and buttons in the dashboard colors instead of the default red */
[data-testid="stSlider"] div[data-orientation="horizontal"][data-rac] > div:first-child {{ filter: grayscale(1) brightness(0.7); }}
[data-testid="stSlider"] div[style*="translate(-50%, -50%)"] {{ background-color: {TEAL} !important; }}
[data-testid="stSliderThumbValue"] p {{ color: {TEAL} !important; }}
button[kind="primary"] {{ background: {TEAL} !important; border-color: {TEAL} !important; }}

/* Custom tables */
table.exec {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9rem;
              border: 1px solid {LINE}; border-radius: 10px; overflow: hidden; }}
table.exec thead th {{ background: {NAVY}; color: white; text-align: left; font-weight: 600;
                       padding: 10px 12px; font-size: 0.8rem; text-transform: uppercase;
                       letter-spacing: 0.04em; }}
table.exec td {{ padding: 9px 12px; border-top: 1px solid {LINE}; color: {INK}; vertical-align: middle; }}
table.exec tbody tr:nth-child(even) td {{ background: #F8FAFC; }}
table.exec tbody tr:hover td {{ background: #EAF4F5; }}
table.exec td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.pbar {{ display: flex; align-items: center; gap: 8px; }}
.pbar .track {{ flex: 1; height: 8px; background: {LINE}; border-radius: 4px; overflow: hidden; }}
.pbar .fill {{ height: 100%; border-radius: 4px; }}
.pbar .val {{ width: 44px; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }}
.pill {{ color: white; padding: 3px 10px; border-radius: 12px; font-weight: 600;
         font-size: 0.8rem; white-space: nowrap; }}
</style>
""", unsafe_allow_html=True)

# Plotly template used by every chart
pio.templates["exec"] = go.layout.Template(layout=dict(
    font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
    paper_bgcolor="white", plot_bgcolor="white",
    xaxis=dict(gridcolor=LINE, zeroline=False, linecolor=LINE),
    yaxis=dict(gridcolor=LINE, zeroline=False, linecolor=LINE),
    colorway=[TEAL, NAVY, "#E9B949", "#E05D44"],
    margin=dict(t=30, b=40, l=10, r=10),
    hoverlabel=dict(bgcolor=NAVY, font_color="white"),
))
pio.templates.default = "plotly_white+exec"


# ===========================================================================
# Loading (cached so files are read only once)
# ===========================================================================
@st.cache_resource
def load_models():
    rf = joblib.load(SUP_DIR / "models" / "rf_model.joblib")
    kmeans = joblib.load(UNSUP_DIR / "models" / "kmeans_model.joblib")
    return rf, kmeans


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_portfolio():
    """
    One table for the 6,000 test clients (never seen by the model in training):
    raw values (readable NT$ amounts) + RF prediction + K-Means segment.
    Using the test set keeps the numbers honest.
    """
    raw = pd.read_csv(DATA_DIR / "raw_kaggle_data.csv")
    clusters = pd.read_csv(
        DATA_DIR / "clustered_data.csv",
        usecols=["ID", "split", "kmeans_cluster", "segment_name", "risk_level"],
    )
    preds = pd.read_csv(SUP_DIR / "evaluation_results" / "rf_test_predictions.csv")

    df = (
        preds.merge(clusters[clusters["split"] == "test"], on="ID")
        .merge(raw, on="ID")
        .rename(columns={"y_proba": "default_probability", "y_pred": "predicted_default"})
    )
    df["MONTHS_LATE"] = (df[PAY_STATUS_COLS] > 0).sum(axis=1)
    df["UTILIZATION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    return df


rf_model, kmeans_model = load_models()
segment_assigner = load_json(UNSUP_DIR / "models" / "segment_assigner.json")
cluster_profiles = load_json(UNSUP_DIR / "cluster_profiles.json")
rf_metrics = load_json(SUP_DIR / "evaluation_results" / "rf_test_metrics.json")
ai_memos = load_json(GENAI_DIR / "dashboard_ai_outputs.json")
portfolio = load_portfolio()
raw_by_id = pd.read_csv(DATA_DIR / "raw_kaggle_data.csv").set_index("ID")


# ===========================================================================
# Helpers: turn one raw client into model input (same steps as Phase 1)
# ===========================================================================
def preprocess(client: pd.Series) -> pd.DataFrame:
    """
    Raw client values -> the 29 features the Random Forest was trained on.
    Reuses the exact log + standard-scaling parameters saved in
    segment_assigner.json, plus the EDUCATION one-hot encoding.
    """
    c = client.copy()
    c["MONTHS_LATE"] = int((c[PAY_STATUS_COLS] > 0).sum())
    c["UTILIZATION"] = c["BILL_AMT1"] / c["LIMIT_BAL"]

    features = {f"EDUCATION_{i}": float(c["EDUCATION"] == i) for i in range(7)}
    for name, p in segment_assigner["preprocessing"].items():
        x = float(c[name])
        if p["transform"] == "log1p":
            x = np.log1p(x)
        elif p["transform"] == "signed_log":
            x = np.sign(x) * np.log1p(abs(x))
        features[name] = (x - p["mean"]) / p["std"]

    return pd.DataFrame([features])[rf_model.feature_names_in_]


def predict(client: pd.Series) -> dict:
    """Default probability, tree agreement and K-Means segment for one client."""
    X = preprocess(client)
    probability = float(rf_model.predict_proba(X)[0, 1])
    prediction = int(probability >= THRESHOLD)

    # Confidence: share of the 100 trees that vote for the final prediction
    votes = np.array([t.predict(X.values)[0] for t in rf_model.estimators_])
    agreement = float((votes == prediction).mean())

    cluster = int(kmeans_model.predict(X[segment_assigner["features"]])[0])
    return {"probability": probability, "prediction": prediction,
            "agreement": agreement, "cluster": cluster}


def action_level(probability: float) -> str:
    """Decision policy used in prompt PT-02."""
    pct = probability * 100
    if pct < 35:
        return "Standard monitoring"
    if pct < 50:
        return "Enhanced monitoring"
    if pct < 65:
        return "Manual review"
    return "Urgent intervention"


def describe_status(code) -> str:
    """Repayment status code in plain words (same wording as the GenAI notebook)."""
    code = int(code)
    if code == -2:
        return "no card use"
    if code == -1:
        return "paid in full"
    if code == 0:
        return "paid the minimum (revolving credit)"
    return f"{code} month{'s' if code > 1 else ''} late"


def badge(text: str, color: str) -> str:
    return f"<span class='pill' style='background:{color}'>{text}</span>"


def prob_bar(p: float) -> str:
    """Small colored bar for a probability (color follows the decision policy)."""
    color = ACTION_COLORS[action_level(p)]
    return (f"<div class='pbar'><div class='track'><div class='fill' "
            f"style='width:{p * 100:.0f}%;background:{color}'></div></div>"
            f"<span class='val'>{p:.0%}</span></div>")


def html_table(df: pd.DataFrame, numeric=()):
    """Render a small DataFrame as a styled HTML table (cells may contain HTML)."""
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for _, r in df.iterrows():
        rows += "<tr>" + "".join(
            f"<td class='{'num' if c in numeric else ''}'>{r[c]}</td>" for c in df.columns) + "</tr>"
    st.markdown(f"<table class='exec'><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>",
                unsafe_allow_html=True)


def render_memo(memo: dict):
    """Show one PT-02 decision memo (JSON) in a readable executive layout."""
    action = memo.get("action_level", "-")
    st.markdown(badge(action, ACTION_COLORS.get(action, "#555")), unsafe_allow_html=True)
    st.markdown(f"#### {memo.get('headline', '')}")

    evidence = pd.DataFrame(memo.get("evidence", []))
    if not evidence.empty:
        evidence["effect"] = evidence["effect"].map(
            lambda e: badge("▲ " + e, RISK_COLORS["High"]) if "raise" in str(e)
            else badge("▼ " + e, RISK_COLORS["Low"]))
        html_table(evidence[["fact", "source_field", "effect"]].rename(columns={
            "fact": "Evidence", "source_field": "Source field", "effect": "Effect"}))
        st.write("")

    c1, c2 = st.columns(2)
    c1.markdown(f"**Segment context**  \n{memo.get('segment_context', '-')}")
    c2.markdown(f"**Uncertainty**  \n{memo.get('uncertainty', '-')}")

    st.markdown("**Recommended next steps**")
    for step in memo.get("next_steps", []):
        st.markdown(f"- {step}")

    if memo.get("human_review_required"):
        st.warning("Human review required before any decision on this account.")
    else:
        st.success("No mandatory human review under the decision policy.")


# ===========================================================================
# Header + sidebar filters
# ===========================================================================
st.markdown("""<div class='hero'><h1>Credit Risk Executive Dashboard</h1>
<p>Decision support for credit card default risk · Random Forest predictions ·
K-Means customer segments · Gemini decision memos</p></div>""", unsafe_allow_html=True)

st.sidebar.header("Portfolio filters")
st.sidebar.caption("Apply to the Portfolio Overview tab.")
segment_options = [cluster_profiles[k]["segment_name"] for k in sorted(cluster_profiles)]
selected_segments = st.sidebar.multiselect("Customer segment", segment_options, default=segment_options)
risk_options = ["Low", "Medium", "High"]
selected_risks = st.sidebar.multiselect("Segment risk level", risk_options, default=risk_options)
prob_range = st.sidebar.slider("Predicted default probability", 0.0, 1.0, (0.0, 1.0), step=0.05)

filtered = portfolio[
    portfolio["segment_name"].isin(selected_segments)
    & portfolio["risk_level"].isin(selected_risks)
    & portfolio["default_probability"].between(*prob_range)
]
st.sidebar.caption(f"Showing {len(filtered):,} of {len(portfolio):,} test clients")

tab_overview, tab_segments, tab_scenario, tab_ai = st.tabs(
    ["📊 Portfolio Overview", "👥 Customer Segments", "🎚️ Scenario Analysis", "🤖 AI Insights"])


# ===========================================================================
# Section 1 - Portfolio Overview (executive KPIs)
# ===========================================================================
with tab_overview:
    if filtered.empty:
        st.warning("No clients match the selected filters.")
    else:
        n_clients = len(filtered)
        n_flagged = int(filtered["predicted_default"].sum())
        exposure = filtered.loc[filtered["predicted_default"] == 1, "LIMIT_BAL"].sum()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Clients", f"{n_clients:,}")
        k2.metric("Flagged default", f"{n_flagged:,}", f"{n_flagged / n_clients:.0%} of clients",
                  delta_color="off", delta_arrow="off")
        k3.metric("Avg. probability", f"{filtered['default_probability'].mean():.1%}")
        k4.metric("Actual default", f"{filtered[TARGET].mean():.1%}")
        k5.metric("Limit at risk", f"NT${exposure / 1e6:,.1f}M",
                  help="Total credit limit of clients the model flags as likely to default.")

        st.caption(f"Model quality on these unseen clients: ROC-AUC {rf_metrics['roc_auc']:.2f} · "
                   f"Recall {rf_metrics['recall']:.0%} · Precision {rf_metrics['precision']:.0%} · "
                   f"decision threshold {THRESHOLD:.0%}")
        st.divider()

        left, right = st.columns(2)
        with left:
            st.subheader("How risky is the portfolio?")
            fig = px.histogram(
                filtered, x="default_probability", nbins=40, color="risk_level",
                color_discrete_map=RISK_COLORS, category_orders={"risk_level": risk_options},
                labels={"default_probability": "Predicted default probability",
                        "risk_level": "Segment risk"})
            fig.add_vline(x=THRESHOLD, line_dash="dash", annotation_text="Decision threshold")
            fig.update_layout(yaxis_title="Clients", bargap=0.05, height=380)
            st.plotly_chart(fig, width="stretch")

        with right:
            st.subheader("Where is the risk concentrated?")
            by_segment = (filtered.groupby(["segment_name", "risk_level"])
                          .agg(clients=("ID", "count"), flagged=("predicted_default", "sum"))
                          .reset_index())
            by_segment["flagged_pct"] = by_segment["flagged"] / by_segment["clients"]
            by_segment = by_segment.sort_values("flagged_pct")
            fig = px.bar(by_segment, x="flagged_pct", y="segment_name", color="risk_level",
                         color_discrete_map=RISK_COLORS, orientation="h",
                         text=by_segment["flagged_pct"].map("{:.0%}".format),
                         labels={"flagged_pct": "Share of clients flagged", "segment_name": ""})
            fig.update_layout(xaxis_tickformat=".0%", height=380, showlegend=False)
            st.plotly_chart(fig, width="stretch")

        st.subheader("Top 10 clients to review")
        top = (filtered.sort_values("default_probability", ascending=False).head(10)
               [["ID", "default_probability", "segment_name", "risk_level", "LIMIT_BAL", "MONTHS_LATE", "UTILIZATION"]])
        top_view = pd.DataFrame({
            "Client ID": top["ID"],
            "Default probability": top["default_probability"].map(prob_bar),
            "Segment": [badge(n, RISK_COLORS[r]) for n, r in zip(top["segment_name"], top["risk_level"])],
            "Credit limit (NT$)": top["LIMIT_BAL"].map("{:,.0f}".format),
            "Late months (of 6)": top["MONTHS_LATE"],
            "Utilization": top["UTILIZATION"].map("{:.0%}".format),
        })
        html_table(top_view, numeric=("Credit limit (NT$)", "Late months (of 6)", "Utilization"))


# ===========================================================================
# Section 2 - Customer Segments (K-Means results)
# ===========================================================================
@st.cache_data
def pca_projection():
    """2D PCA of the test clients using the 22 clustering features."""
    pre = pd.read_csv(DATA_DIR / "clustered_data.csv")
    pre = pre[pre["split"] == "test"].sample(3000, random_state=42)
    coords = PCA(n_components=2, random_state=42).fit_transform(pre[segment_assigner["features"]])
    return pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                         "Segment": pre["segment_name"].values, "Risk": pre["risk_level"].values})


with tab_segments:
    st.subheader("Three customer segments found by K-Means (k = 3)")
    st.caption("Clustering was done without the default label. Each segment gets its own action.")

    cols = st.columns(3)
    for col, key in zip(cols, sorted(cluster_profiles)):
        p = cluster_profiles[key]
        with col, st.container(border=True):
            st.markdown(badge(f"{p['risk_level']} risk", RISK_COLORS[p["risk_level"]]),
                        unsafe_allow_html=True)
            st.markdown(f"### {p['segment_name']}")
            st.markdown(
                f"<div style='display:flex;gap:28px;margin:4px 0 6px 0'>"
                f"<div><div style='color:{MUTED};font-size:0.75rem;font-weight:600'>SHARE OF CLIENTS</div>"
                f"<div style='color:{NAVY};font-size:1.6rem;font-weight:700'>{p['share_pct']:.1f}%</div></div>"
                f"<div><div style='color:{MUTED};font-size:0.75rem;font-weight:600'>DEFAULT RATE</div>"
                f"<div style='color:{RISK_COLORS[p['risk_level']]};font-size:1.6rem;font-weight:700'>"
                f"{p['default_rate_test_pct']:.1f}%</div></div></div>",
                unsafe_allow_html=True)
            st.caption(f"{p['risk_vs_average']:.2f}× the portfolio average default rate")
            st.write(p["description"])
            st.markdown(f"**Recommended action:** {p['recommended_action']}")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Segments in 2D (PCA projection)")
        fig = px.scatter(pca_projection(), x="PC1", y="PC2", color="Risk", opacity=0.55,
                         color_discrete_map=RISK_COLORS, hover_data=["Segment"])
        fig.update_traces(marker_size=5)
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("What defines each segment?")
        centers = pd.DataFrame(kmeans_model.cluster_centers_, columns=segment_assigner["features"],
                               index=[cluster_profiles[k]["segment_name"] for k in sorted(cluster_profiles)])
        show = ["LIMIT_BAL", "UTILIZATION", "MONTHS_LATE", "PAY_0", "PAY_2",
                "BILL_AMT1", "PAY_AMT1", "AGE"]
        fig = px.imshow(centers[show], color_continuous_scale=[[0, TEAL], [0.5, "#F5F7FA"], [1, RISK_COLORS["High"]]], zmin=-2, zmax=2,
                        text_auto=".1f", aspect="auto",
                        labels={"color": "Std. from average"})
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption("Cluster centers in standard deviations from the portfolio average "
                   "(red = above average, blue = below).")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Why K-Means over GMM?")
        evaluation = pd.read_csv(UNSUP_DIR / "clustering_evaluation_summary.csv", index_col=0)
        evaluation = evaluation.reset_index()
        evaluation.columns = ["Metric"] + list(evaluation.columns[1:])
        for col in ["K-Means", "GMM"]:
            evaluation[col] = evaluation[col].map("{:,.3f}".format)
        evaluation["Better"] = evaluation["Better"].map(lambda b: badge(b, TEAL))
        html_table(evaluation, numeric=("K-Means", "GMM"))
        st.caption("K-Means is better on every metric (↑ higher is better, ↓ lower is better).")
    with right:
        st.subheader("How well does the model work per segment?")
        per_seg = pd.read_csv(UNSUP_DIR / "rf_performance_per_segment.csv")
        seg_view = pd.DataFrame({
            "Segment": per_seg["Segment"],
            "Clients": per_seg["Clients"].map("{:,}".format),
            "Actual default": per_seg["Actual default %"].map("{:.1f}%".format),
            "Predicted default": per_seg["Predicted default %"].map("{:.1f}%".format),
            "Recall": per_seg["Recall"].map("{:.0%}".format),
            "Missed defaulters": per_seg["Missed defaulters"],
        })
        html_table(seg_view, numeric=("Clients", "Actual default", "Predicted default",
                                      "Recall", "Missed defaulters"))
        st.caption("Most missed defaulters are in the low-risk segment: low segment risk "
                   "does not mean zero risk for an individual client.")


# ===========================================================================
# Section 3 - Scenario Analysis (what-if sliders + live prediction)
# ===========================================================================
def driver_contributions(client: pd.Series, base_probability: float) -> pd.DataFrame:
    """
    Key drivers for THIS client: replace one group of inputs with the value of a
    typical client (portfolio median) and measure how much the probability moves.
    Positive = this factor raises the client's risk.
    """
    typical = portfolio[PAY_STATUS_COLS + BILL_COLS + PAY_AMT_COLS + ["LIMIT_BAL", "AGE"]].median()
    groups = {
        "September repayment status": ["PAY_0"],
        "Repayment history (Apr–Aug)": PAY_STATUS_COLS[1:],
        "Bill amounts": BILL_COLS,
        "Payment amounts": PAY_AMT_COLS,
        "Credit limit": ["LIMIT_BAL"],
        "Age": ["AGE"],
    }
    rows = []
    for name, cols in groups.items():
        changed = client.copy()
        changed[cols] = typical[cols].round()
        p = float(rf_model.predict_proba(preprocess(changed))[0, 1])
        rows.append({"Factor": name, "Impact": base_probability - p})
    return pd.DataFrame(rows).sort_values("Impact")


def build_customer_facts(client: pd.Series) -> str:
    """Same fact sheet as build_customer_facts() in the GenAI notebook (no demographics)."""
    months_late = int((client[PAY_STATUS_COLS] > 0).sum())
    utilization = client["BILL_AMT1"] / client["LIMIT_BAL"] * 100
    total_billed = client[BILL_COLS].clip(lower=0).sum()
    total_paid = client[PAY_AMT_COLS].sum()

    lines = [f"- Credit limit: NT${client['LIMIT_BAL']:,.0f}", "- Monthly history (most recent first):"]
    for month, s, b, p in zip(MONTHS, PAY_STATUS_COLS, BILL_COLS, PAY_AMT_COLS):
        lines.append(f"  - {month}: status = {describe_status(client[s])}; "
                     f"bill = NT${client[b]:,.0f}; payment = NT${client[p]:,.0f}")
    lines.append(f"- Months late (last 6 months): {months_late} of 6")
    lines.append(f"- Utilization (latest bill / limit): {utilization:.1f}%")
    if total_billed > 0:
        lines.append(f"- Payment ratio (paid / billed, 6 months): {total_paid / total_billed * 100:.1f}%")
    else:
        lines.append("- Payment ratio: not applicable (nothing billed)")
    return "\n".join(lines)


def get_gemini_key():
    """API key from Streamlit secrets or an environment variable (never from the code)."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


def generate_memo(customer_id: str, client: pd.Series, result: dict) -> dict:
    """Live PT-02 memo from Gemini. Shown on screen only - nothing is written to disk."""
    from google import genai
    from google.genai import types

    template = (GENAI_DIR / "prompts" / "PT-02_customer_risk_decision_memo.txt").read_text(encoding="utf-8")
    profile = cluster_profiles[str(result["cluster"])]
    prompt = template.format(
        customer_id=customer_id,
        prediction="Default" if result["prediction"] == 1 else "No Default",
        default_probability=round(result["probability"] * 100, 2),
        model_drivers=MODEL_DRIVERS,
        customer_facts=build_customer_facts(client),
        segment_name=profile["segment_name"],
        risk_level=profile["risk_level"],
        segment_default_rate=profile["default_rate_train_pct"],
        recommended_action=profile["recommended_action"],
    )
    client_ai = genai.Client(api_key=get_gemini_key())
    response = client_ai.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"))
    return json.loads(response.text)


STATUS_OPTIONS = list(range(-2, 9))

with tab_scenario:
    st.subheader("What happens to a client's risk if their situation changes?")
    st.caption("Pick a starting client, then move the sliders. The prediction, segment and "
               "recommended action update instantly.")

    quick_picks = [int(m["customer_id"]) for m in ai_memos]
    pick_col, id_col = st.columns([2, 1])
    choice = pick_col.selectbox(
        "Starting client",
        ["Clients with an AI memo"] + ["Any test client (enter ID)"],
    )
    if choice == "Clients with an AI memo":
        base_id = id_col.selectbox("Client ID", quick_picks)
    else:
        base_id = int(id_col.number_input("Client ID", min_value=1, max_value=30000, value=1, step=1))
        if base_id not in set(portfolio["ID"]):
            id_col.caption("Note: this client was in the training set.")

    base = raw_by_id.loc[base_id].copy()
    base_result = predict(base)

    # Widget keys include the client ID so the sliders reset when the client changes
    k = f"_{base_id}"
    controls, results = st.columns([1, 1.3], gap="large")

    with controls:
        st.markdown("**Credit and spending**")
        limit = st.slider("Credit limit (NT$)", 10_000, 1_000_000,
                          int(round(base["LIMIT_BAL"], -4)), step=10_000, key="limit" + k)
        bill = st.slider("Latest bill – September (NT$)", 0, 1_000_000,
                         int(min(max(base["BILL_AMT1"], 0), 1_000_000)), step=1_000, key="bill" + k)
        payment = st.slider("Latest payment – September (NT$)", 0, 500_000,
                            int(min(base["PAY_AMT1"], 500_000)), step=500, key="pay" + k)

        st.markdown("**Repayment status**")
        statuses = {}
        statuses["PAY_0"] = st.select_slider(
            "September (most recent)", STATUS_OPTIONS, value=int(base["PAY_0"]),
            format_func=describe_status, key="PAY_0" + k)
        with st.expander("Earlier months (April – August)"):
            for col, month in zip(PAY_STATUS_COLS[1:], MONTHS[1:]):
                statuses[col] = st.select_slider(month, STATUS_OPTIONS, value=int(base[col]),
                                                 format_func=describe_status, key=col + k)
        with st.expander("Demographics (very small effect on the model)"):
            age = st.slider("Age", 21, 79, int(base["AGE"]), key="age" + k)

    scenario = base.copy()
    scenario["LIMIT_BAL"], scenario["BILL_AMT1"], scenario["PAY_AMT1"] = limit, bill, payment
    scenario["AGE"] = age
    for col, value in statuses.items():
        scenario[col] = value
    result = predict(scenario)
    profile = cluster_profiles[str(result["cluster"])]
    action = action_level(result["probability"])

    with results:
        r1, r2, r3 = st.columns(3)
        change = (result["probability"] - base_result["probability"]) * 100
        r1.metric("Default probability", f"{result['probability']:.1%}",
                  f"{change:+.1f} pts vs. original" if abs(change) >= 0.05 else None,
                  delta_color="inverse")
        r2.metric("Prediction", "Default" if result["prediction"] else "No default")
        r3.metric("Confidence", f"{result['agreement']:.0%}",
                  help="Share of the 100 decision trees that agree with this prediction.")

        st.markdown(
            f"**Recommended action:** {badge(action, ACTION_COLORS[action])} &nbsp; "
            f"**Segment:** {badge(profile['segment_name'], RISK_COLORS[profile['risk_level']])}",
            unsafe_allow_html=True)
        if abs(result["probability"] - THRESHOLD) < 0.05:
            st.info("Close to the 50% decision threshold - treat this prediction with caution.")

        # Gauge with the decision-policy bands
        gauge = go.Figure(go.Indicator(
            mode="gauge", value=result["probability"] * 100,
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
                   "steps": [{"range": [0, 35], "color": "#CDEBE7"},
                             {"range": [35, 50], "color": "#FAEBC4"},
                             {"range": [50, 65], "color": "#FCD9C3"},
                             {"range": [65, 100], "color": "#F6CBC2"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
        gauge.update_layout(height=220, margin=dict(t=30, b=10, l=40, r=40))
        st.plotly_chart(gauge, width="stretch")
        st.caption("Bands follow the decision policy: <35% standard · 35–50% enhanced "
                   "monitoring · 50–65% manual review · ≥65% urgent intervention.")

        st.markdown("**Key drivers for this client** (compared with a typical client)")
        drivers = driver_contributions(scenario, result["probability"])
        fig = px.bar(drivers, x="Impact", y="Factor", orientation="h",
                     color=drivers["Impact"] > 0,
                     color_discrete_map={True: RISK_COLORS["High"], False: RISK_COLORS["Low"]},
                     text=drivers["Impact"].map(lambda v: f"{v * 100:+.1f} pts"))
        fig.update_layout(height=300, showlegend=False, xaxis_tickformat="+.0%",
                          xaxis_title="Effect on default probability", yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    # --- Live AI memo for the current scenario (optional) ---
    st.divider()
    st.subheader("🤖 AI decision memo for this scenario")
    if get_gemini_key():
        st.caption(f"Generated live by {GEMINI_MODEL} with prompt PT-02 (the template selected "
                   "in the Generative AI notebook). Shown here only - nothing is saved.")
        if st.button("Generate memo", type="primary"):
            with st.spinner("Asking Gemini..."):
                try:
                    st.session_state["live_memo"] = generate_memo(
                        f"SCENARIO-{base_id}", scenario, result)
                    st.session_state["live_memo_for"] = (base_id, result["probability"])
                except Exception as error:
                    st.error(f"Could not generate the memo: {error}")
        saved = st.session_state.get("live_memo_for")
        if saved and saved[0] == base_id and abs(saved[1] - result["probability"]) < 1e-9:
            render_memo(st.session_state["live_memo"])
        elif saved:
            st.caption("Inputs changed since the last memo - click Generate memo again.")
    else:
        st.info("Live AI generation is not available (no Gemini API key configured). "
                "Pre-generated memos are in the AI Insights tab.")


# ===========================================================================
# Section 4 - AI Insights (pre-generated Gemini outputs from Generative_AI/)
# ===========================================================================
with tab_ai:
    st.subheader("AI executive insights")

    # Summary row: all memos side by side
    summary = pd.DataFrame([{
        "Client ID": m["customer_id"],
        "Action level": m["action_level"],
        "Human review": "Yes" if m["human_review_required"] else "No",
        "Headline": m["headline"],
    } for m in ai_memos])
    summary["Action level"] = summary["Action level"].map(lambda a: badge(a, ACTION_COLORS[a]))
    html_table(summary)
    st.write("")

    selected = st.selectbox("Open memo for client", [m["customer_id"] for m in ai_memos])
    memo = next(m for m in ai_memos if m["customer_id"] == selected)
    row = portfolio.loc[portfolio["ID"] == int(selected)].iloc[0]

    info, memo_col = st.columns([1, 2.2], gap="large")
    with info:
        with st.container(border=True):
            st.markdown("**Model inputs to the memo**")
            st.metric("RF default probability", f"{row['default_probability']:.1%}")
            st.markdown(badge(row["segment_name"], RISK_COLORS[row["risk_level"]]),
                        unsafe_allow_html=True)
            st.write("")
            st.write(f"Credit limit: NT${row['LIMIT_BAL']:,.0f}")
            st.write(f"Late months: {row['MONTHS_LATE']} of 6")
            st.write(f"Utilization: {row['UTILIZATION']:.1%}")
            st.caption(f"Actual outcome: {'defaulted' if row[TARGET] else 'did not default'}")

    with memo_col:
        memo_tab, briefing_tab = st.tabs(["Decision memo (PT-02 - selected)",
                                          "Executive briefing (PT-01)"])
        with memo_tab:
            render_memo(memo)
        with briefing_tab:
            briefing = next((GENAI_DIR / "example_outputs").glob(f"PT-01_*customer{selected}.md"), None)
            if briefing:
                st.markdown(briefing.read_text(encoding="utf-8"))
            else:
                st.info("No PT-01 briefing saved for this client.")
