"""
app.py — Forensic AI Dashboard
Streamlit-based dashboard for the digital forensic AI system.
Loads model from ../ai_model/model.pkl and preprocessing logic from ../ai_model/predict.py.
"""

import sys
import os
import time
import importlib.util
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

# ── Path configuration ──────────────────────────────────────────────────────
AI_MODEL_DIR = Path(__file__).resolve().parent.parent / "AI Model"
MODEL_PATH   = AI_MODEL_DIR / "Model" / "model.pkl"
PREDICT_PATH = AI_MODEL_DIR / "predict.py"

sys.path.insert(0, str(AI_MODEL_DIR))

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="ForensicAI — Threat Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Syne:wght@400;600;700;800&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #090c10;
    --surface:   #0d1117;
    --surface2:  #161b22;
    --border:    #21262d;
    --accent:    #00ff88;
    --accent2:   #00c4ff;
    --danger:    #ff3b5c;
    --warning:   #ffb800;
    --muted:     #8b949e;
    --text:      #e6edf3;
    --mono:      'JetBrains Mono', monospace;
    --display:   'Syne', sans-serif;
}

/* ── Global reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
}

[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

/* ── Header bar ── */
.dash-header {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 24px 0 20px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 28px;
}
.dash-header .logo {
    width: 42px; height: 42px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}
.dash-header h1 {
    font-family: var(--display) !important;
    font-size: 1.6rem !important;
    font-weight: 800 !important;
    color: var(--text) !important;
    margin: 0 !important; padding: 0 !important;
    letter-spacing: -0.02em;
}
.dash-header .subtitle {
    font-size: 0.72rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.live-dot {
    width: 8px; height: 8px;
    background: var(--accent);
    border-radius: 50%;
    animation: pulse 1.8s infinite;
    margin-left: auto;
    margin-right: 6px;
}
.live-label {
    font-size: 0.7rem;
    color: var(--accent);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(0,255,136,0.6); }
    50%       { box-shadow: 0 0 0 6px rgba(0,255,136,0); }
}

/* ── Metric cards ── */
.metric-row { display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 140px;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    position: relative; overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
}
.metric-card.green::before  { background: var(--accent); }
.metric-card.blue::before   { background: var(--accent2); }
.metric-card.red::before    { background: var(--danger); }
.metric-card.yellow::before { background: var(--warning); }
.metric-card .label {
    font-size: 0.65rem; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 8px;
}
.metric-card .value {
    font-family: var(--display);
    font-size: 2rem; font-weight: 800;
    line-height: 1; color: var(--text);
}
.metric-card .delta {
    font-size: 0.7rem; color: var(--muted); margin-top: 4px;
}

/* ── Section headers ── */
.section-header {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 0 12px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
}
.section-header .tag {
    font-size: 0.6rem; letter-spacing: 0.15em; text-transform: uppercase;
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 4px; padding: 3px 8px; color: var(--muted);
}
.section-header h2 {
    font-family: var(--display) !important;
    font-size: 1.05rem !important; font-weight: 700 !important;
    color: var(--text) !important;
    margin: 0 !important; padding: 0 !important;
}

/* ── Alert cards ── */
.alert-card {
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
    border-left: 4px solid;
    font-size: 0.82rem;
    line-height: 1.6;
}
.alert-critical {
    background: rgba(255,59,92,0.08);
    border-color: var(--danger);
    color: #ffb3be;
}
.alert-warning {
    background: rgba(255,184,0,0.08);
    border-color: var(--warning);
    color: #ffe599;
}
.alert-info {
    background: rgba(0,196,255,0.08);
    border-color: var(--accent2);
    color: #99e5ff;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 10px !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s;
}
.stButton > button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

/* ── Selectbox / slider ── */
[data-testid="stSelectbox"] > div,
[data-testid="stSlider"] {
    color: var(--text) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }

/* ── Tag badges ── */
.badge {
    display: inline-block; border-radius: 4px;
    padding: 2px 8px; font-size: 0.68rem;
    font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
}
.badge-green  { background: rgba(0,255,136,0.12); color: #00ff88; }
.badge-red    { background: rgba(255,59,92,0.15);  color: #ff3b5c; }
.badge-yellow { background: rgba(255,184,0,0.12);  color: #ffb800; }
.badge-blue   { background: rgba(0,196,255,0.12);  color: #00c4ff; }

/* ── Confidence bar ── */
.conf-bar-wrap { background: var(--surface2); border-radius: 4px; height: 6px; margin-top: 4px; }
.conf-bar { height: 100%; border-radius: 4px; transition: width 0.4s ease; }

/* ── Info panel ── */
.info-panel {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 20px; font-size: 0.8rem;
    color: var(--muted); line-height: 1.7;
}

/* streamlit elements overrides */
div[data-testid="metric-container"] {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

LABEL_NAMES   = {0: "normal", 1: "anomaly"}
STATUS_VALUES = {"success", "failure", "failed"}

CHART_COLORS = {
    "normal":  "#00ff88",
    "anomaly": "#ff3b5c",
    "unknown": "#8b949e",
}

matplotlib_style = {
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#0d1117",
    "axes.edgecolor":   "#21262d",
    "axes.labelcolor":  "#8b949e",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "grid.color":       "#21262d",
    "text.color":       "#e6edf3",
    "font.family":      "monospace",
    "font.size":        9,
}


@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    """Load model bundle from disk, cached across reruns."""
    if not path.exists():
        return None, {}
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"], bundle.get("meta", {})
    return bundle, {}


def ip_to_int(ip_str: str) -> int:
    try:
        parts = str(ip_str).strip().split(".")
        if len(parts) != 4:
            return 0
        octets = [int(p) for p in parts]
        if any(o < 0 or o > 255 for o in octets):
            return 0
        return (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]
    except Exception:
        return 0


def encode_col(series: pd.Series, known_classes: list) -> pd.Series:
    mapping = {cls: idx for idx, cls in enumerate(known_classes)}
    return (
        series.astype(str).str.strip().str.lower()
              .map(mapping).fillna(-1).astype(int)
    )


def preprocess(df_raw: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Mirror the preprocessing from preprocess.py / predict.py."""
    df = df_raw.copy()
    df.columns = df.columns.str.strip().str.lower()

    # timestamp → hour_of_day
    df["ts_parsed"]   = pd.to_datetime(df["timestamp"], errors="coerce")
    df["hour_of_day"] = df["ts_parsed"].dt.hour.fillna(-1).astype(int)

    # event / user encoding
    df["event_encoded"] = encode_col(df["event"], meta.get("event_classes", []))
    df["user_encoded"]  = encode_col(df["user"],  meta.get("user_classes",  []))

    # ip → int
    df["ip_int"] = df["ip"].apply(ip_to_int)

    # status flags — handle both "failed" and "failure"
    status_norm = df["status"].astype(str).str.strip().str.lower()
    df["failed_login_flag"]  = status_norm.isin(["failed", "failure"]).astype(int)
    df["success_login_flag"] = (status_norm == "success").astype(int)

    features = [
        "hour_of_day", "event_encoded", "user_encoded",
        "ip_int", "failed_login_flag", "success_login_flag",
    ]
    return df[features]


def run_predictions(df_raw: pd.DataFrame, clf, meta: dict) -> pd.DataFrame:
    """Run model on uploaded logs and return enriched dataframe."""
    X = preprocess(df_raw, meta)
    preds  = clf.predict(X)
    probas = clf.predict_proba(X)
    conf   = probas[np.arange(len(preds)), preds.astype(int)]

    out = df_raw.copy()
    out.columns = out.columns.str.strip().str.lower()
    out["prediction"]       = preds
    out["prediction_label"] = [LABEL_NAMES.get(p, "unknown") for p in preds]
    out["confidence"]       = np.round(conf, 4)
    return out


def badge_html(label: str) -> str:
    cls = {"normal": "green", "anomaly": "red"}.get(label, "blue")
    return f'<span class="badge badge-{cls}">{label}</span>'


def conf_bar_html(conf: float, label: str) -> str:
    pct  = int(conf * 100)
    col  = "#00ff88" if label == "normal" else "#ff3b5c"
    return (
        f'<div class="conf-bar-wrap">'
        f'<div class="conf-bar" style="width:{pct}%;background:{col};"></div>'
        f'</div><span style="font-size:0.7rem;color:#8b949e;">{pct}%</span>'
    )


# ── Matplotlib charts ─────────────────────────────────────────────────────────

def chart_prediction_dist(df: pd.DataFrame):
    counts = df["prediction_label"].value_counts()
    labels = list(counts.index)
    sizes  = list(counts.values)
    colors = [CHART_COLORS.get(l, "#8b949e") for l in labels]

    with plt.rc_context(matplotlib_style):
        fig, ax = plt.subplots(figsize=(3.8, 3.8))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=None, colors=colors,
            autopct="%1.0f%%", startangle=140,
            pctdistance=0.75, wedgeprops={"linewidth": 0},
        )
        for at in autotexts:
            at.set_color("#e6edf3"); at.set_fontsize(9)
        ax.set_title("Prediction Distribution", color="#e6edf3",
                     fontsize=10, pad=12, fontweight="bold")
        patches = [mpatches.Patch(color=colors[i], label=labels[i]) for i in range(len(labels))]
        ax.legend(handles=patches, loc="lower center", ncol=len(labels),
                  bbox_to_anchor=(0.5, -0.08), frameon=False,
                  labelcolor="#8b949e", fontsize=8)
        fig.tight_layout()
    return fig


def chart_confidence_hist(df: pd.DataFrame):
    with plt.rc_context(matplotlib_style):
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        normal_conf  = df[df["prediction_label"] == "normal"]["confidence"]
        anomaly_conf = df[df["prediction_label"] == "anomaly"]["confidence"]

        bins = np.linspace(0, 1, 21)
        if len(normal_conf):
            ax.hist(normal_conf,  bins=bins, color="#00ff88", alpha=0.75,
                    label="Normal",  edgecolor="none")
        if len(anomaly_conf):
            ax.hist(anomaly_conf, bins=bins, color="#ff3b5c", alpha=0.75,
                    label="Anomaly", edgecolor="none")

        ax.set_xlabel("Confidence Score", labelpad=6)
        ax.set_ylabel("Count", labelpad=6)
        ax.set_title("Confidence Distribution", color="#e6edf3",
                     fontsize=10, fontweight="bold")
        ax.legend(frameon=False, labelcolor="#8b949e", fontsize=8)
        ax.grid(True, axis="y", linewidth=0.5, alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    return fig


def chart_timeline(df: pd.DataFrame):
    df2 = df.copy()
    df2["ts"] = pd.to_datetime(df2["timestamp"], errors="coerce")
    df2 = df2.dropna(subset=["ts"]).sort_values("ts")
    if df2.empty:
        return None

    df2["hour"] = df2["ts"].dt.floor("h")
    hourly = df2.groupby(["hour", "prediction_label"]).size().unstack(fill_value=0)

    with plt.rc_context(matplotlib_style):
        fig, ax = plt.subplots(figsize=(8, 3.2))
        for col, color in CHART_COLORS.items():
            if col in hourly.columns:
                ax.fill_between(hourly.index, hourly[col], alpha=0.25, color=color)
                ax.plot(hourly.index, hourly[col], color=color, linewidth=1.5,
                        label=col.capitalize())
        ax.set_ylabel("Events", labelpad=6)
        ax.set_title("Event Timeline (hourly)", color="#e6edf3",
                     fontsize=10, fontweight="bold")
        ax.legend(frameon=False, labelcolor="#8b949e", fontsize=8)
        ax.grid(True, linewidth=0.5, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        fig.autofmt_xdate(rotation=30, ha="right")
        fig.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 8px;">
        <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:800;
                    color:#e6edf3;letter-spacing:-0.02em;">ForensicAI</div>
        <div style="font-size:0.65rem;color:#8b949e;letter-spacing:0.1em;
                    text-transform:uppercase;margin-top:2px;">Threat Intelligence</div>
    </div>
    <hr style="border-color:#21262d;margin:8px 0 16px;">
    """, unsafe_allow_html=True)

    # Model status
    clf, meta = load_model(MODEL_PATH)
    if clf is not None:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:8px;
                    background:#0d1117;border:1px solid #21262d;
                    border-radius:8px;padding:10px 14px;margin-bottom:16px;">
            <div style="width:8px;height:8px;background:#00ff88;border-radius:50%;"></div>
            <div>
                <div style="font-size:0.7rem;color:#00ff88;font-weight:600;">MODEL LOADED</div>
                <div style="font-size:0.65rem;color:#8b949e;margin-top:1px;">RandomForest · model.pkl</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:8px;
                    background:#0d1117;border:1px solid #ff3b5c;
                    border-radius:8px;padding:10px 14px;margin-bottom:16px;">
            <div style="width:8px;height:8px;background:#ff3b5c;border-radius:50%;"></div>
            <div>
                <div style="font-size:0.7rem;color:#ff3b5c;font-weight:600;">MODEL NOT FOUND</div>
                <div style="font-size:0.65rem;color:#8b949e;margin-top:1px;">Check ../ai_model/model.pkl</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div style="font-size:0.65rem;color:#8b949e;letter-spacing:0.1em;'
                'text-transform:uppercase;margin-bottom:8px;">Navigation</div>',
                unsafe_allow_html=True)

    nav = st.radio("Navigation", [
        "📤  Upload Log File",
        "📋  Raw Log Data",
        "🤖  AI Predictions",
        "🚨  Anomaly Alerts",
    ], label_visibility="collapsed")

    st.markdown("<hr style='border-color:#21262d;margin:16px 0;'>", unsafe_allow_html=True)

    # Auto-refresh
    auto_refresh = st.toggle("Auto-refresh", value=False)
    if auto_refresh:
        refresh_interval = st.slider("Interval (seconds)", 5, 60, 15)
    else:
        refresh_interval = None

    # Confidence threshold
    conf_threshold = st.slider("Alert confidence threshold", 0.50, 1.00, 0.75, 0.01)

    st.markdown("<hr style='border-color:#21262d;margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.65rem;color:#8b949e;line-height:1.8;">
        <div>Model path:</div>
        <div style="color:#e6edf3;word-break:break-all;">{MODEL_PATH}</div>
        <div style="margin-top:8px;">Last refresh:</div>
        <div style="color:#e6edf3;">{datetime.now().strftime("%H:%M:%S")}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
if "results_df" not in st.session_state:
    st.session_state.results_df = None
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dash-header">
    <div class="logo">🛡️</div>
    <div>
        <h1>Forensic AI Dashboard</h1>
        <div class="subtitle">Digital Threat Intelligence · Analysis Layer</div>
    </div>
    <div class="live-dot"></div>
    <div class="live-label">Live</div>
</div>
""", unsafe_allow_html=True)


# ── Summary metric cards (shown when data available) ──────────────────────────
if st.session_state.results_df is not None:
    df_res = st.session_state.results_df
    total    = len(df_res)
    n_normal = (df_res["prediction_label"] == "normal").sum()
    n_anom   = (df_res["prediction_label"] == "anomaly").sum()
    avg_conf = df_res["confidence"].mean()
    high_risk = (
        (df_res["prediction_label"] == "anomaly") &
        (df_res["confidence"] >= conf_threshold)
    ).sum()

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card blue">
            <div class="label">Total Events</div>
            <div class="value">{total:,}</div>
            <div class="delta">Processed this session</div>
        </div>
        <div class="metric-card green">
            <div class="label">Normal</div>
            <div class="value">{n_normal:,}</div>
            <div class="delta">{n_normal/total*100:.1f}% of traffic</div>
        </div>
        <div class="metric-card red">
            <div class="label">Anomalies</div>
            <div class="value">{n_anom:,}</div>
            <div class="delta">{n_anom/total*100:.1f}% of traffic</div>
        </div>
        <div class="metric-card yellow">
            <div class="label">High-Risk Alerts</div>
            <div class="value">{high_risk:,}</div>
            <div class="delta">Confidence ≥ {conf_threshold:.0%}</div>
        </div>
        <div class="metric-card blue">
            <div class="label">Avg Confidence</div>
            <div class="value">{avg_conf:.2f}</div>
            <div class="delta">Model certainty</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="info-panel" style="margin-bottom:24px;">
        ⬆&nbsp; Upload a log CSV file using the <strong>Upload Log File</strong> section to begin analysis.
        The model expects columns: <code>timestamp, event, user, ip, status</code>.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Upload Log File
# ═══════════════════════════════════════════════════════════════════════════════
if "Upload" in nav:
    st.markdown("""
    <div class="section-header">
        <span class="tag">01</span>
        <h2>Upload Log File</h2>
    </div>
    """, unsafe_allow_html=True)

    if clf is None:
        st.error("⚠️ Model not found at `../ai_model/model.pkl`. Train the model first.")
    else:
        uploaded = st.file_uploader(
            "Drop your CSV log file here",
            type=["csv"],
            help="Required columns: timestamp, event, user, ip, status",
        )

        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
                raw_df.columns = raw_df.columns.str.strip().str.lower()

                required = {"timestamp", "event", "user", "ip", "status"}
                missing  = required - set(raw_df.columns)

                if missing:
                    st.error(f"Missing required columns: `{missing}`")
                else:
                    st.session_state.raw_df = raw_df

                    with st.spinner("Running AI analysis…"):
                        results = run_predictions(raw_df, clf, meta)
                        st.session_state.results_df = results

                    n_anom = (results["prediction_label"] == "anomaly").sum()
                    st.success(
                        f"✅  Analysed **{len(results):,}** events — "
                        f"**{n_anom}** anomalies detected."
                    )

                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**File info**")
                        st.markdown(f"""
                        <div class="info-panel">
                            Filename : {uploaded.name}<br>
                            Rows     : {len(raw_df):,}<br>
                            Columns  : {list(raw_df.columns)}<br>
                            Date range : {raw_df['timestamp'].iloc[0]} → {raw_df['timestamp'].iloc[-1]}
                        </div>
                        """, unsafe_allow_html=True)
                    with col2:
                        st.markdown("**Quick preview**")
                        st.dataframe(
                            raw_df.head(5),
                            use_container_width=True,
                            hide_index=True,
                        )

            except Exception as e:
                st.error(f"Failed to process file: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Raw Log Data
# ═══════════════════════════════════════════════════════════════════════════════
elif "Raw" in nav:
    st.markdown("""
    <div class="section-header">
        <span class="tag">02</span>
        <h2>Raw Log Data</h2>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.raw_df is None:
        st.markdown('<div class="info-panel">No data loaded yet. Upload a log file first.</div>',
                    unsafe_allow_html=True)
    else:
        raw = st.session_state.raw_df

        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            users = ["All"] + sorted(raw["user"].dropna().unique().tolist())
            sel_user = st.selectbox("Filter by user", users)
        with col2:
            statuses = ["All"] + sorted(raw["status"].dropna().unique().tolist())
            sel_status = st.selectbox("Filter by status", statuses)
        with col3:
            events_list = ["All"] + sorted(raw["event"].dropna().unique().tolist())
            sel_event = st.selectbox("Filter by event", events_list)

        filtered = raw.copy()
        if sel_user   != "All": filtered = filtered[filtered["user"]   == sel_user]
        if sel_status != "All": filtered = filtered[filtered["status"] == sel_status]
        if sel_event  != "All": filtered = filtered[filtered["event"]  == sel_event]

        st.markdown(f'<div style="font-size:0.75rem;color:#8b949e;margin-bottom:8px;">'
                    f'Showing {len(filtered):,} of {len(raw):,} records</div>',
                    unsafe_allow_html=True)

        st.dataframe(filtered, use_container_width=True, hide_index=True, height=460)

        csv_bytes = filtered.to_csv(index=False).encode()
        st.download_button(
            "⬇ Export filtered CSV",
            data=csv_bytes,
            file_name="filtered_logs.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — AI Predictions
# ═══════════════════════════════════════════════════════════════════════════════
elif "Predictions" in nav:
    st.markdown("""
    <div class="section-header">
        <span class="tag">03</span>
        <h2>AI Predictions</h2>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.results_df is None:
        st.markdown('<div class="info-panel">No predictions yet. Upload a log file first.</div>',
                    unsafe_allow_html=True)
    else:
        df_res = st.session_state.results_df

        # Charts row
        c1, c2, c3 = st.columns([1, 1.5, 2.5])
        with c1:
            fig_pie = chart_prediction_dist(df_res)
            st.pyplot(fig_pie, use_container_width=True)
            plt.close(fig_pie)
        with c2:
            fig_hist = chart_confidence_hist(df_res)
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)
        with c3:
            fig_tl = chart_timeline(df_res)
            if fig_tl:
                st.pyplot(fig_tl, use_container_width=True)
                plt.close(fig_tl)

        st.markdown("<br>", unsafe_allow_html=True)

        # Filter + prediction table
        col1, col2 = st.columns(2)
        with col1:
            pred_filter = st.selectbox(
                "Filter predictions",
                ["All", "normal", "anomaly"],
            )
        with col2:
            min_conf = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.01)

        view = df_res.copy()
        if pred_filter != "All":
            view = view[view["prediction_label"] == pred_filter]
        view = view[view["confidence"] >= min_conf]

        st.markdown(
            f'<div style="font-size:0.75rem;color:#8b949e;margin-bottom:8px;">'
            f'Showing {len(view):,} records</div>',
            unsafe_allow_html=True
        )

        # Styled table with highlight — paginated to avoid Styler cell limit
        PAGE_SIZE = 500
        total_records = len(view)
        total_pages   = max(1, (total_records - 1) // PAGE_SIZE + 1)

        page = st.number_input(
            f"Page (1 – {total_pages})",
            min_value=1, max_value=total_pages, value=1, step=1
        )
        start = (page - 1) * PAGE_SIZE
        end   = min(start + PAGE_SIZE, total_records)

        st.markdown(
            f'<div style="font-size:0.7rem;color:#8b949e;margin-bottom:6px;">'
            f'Page {page} of {total_pages} &nbsp;·&nbsp; rows {start+1}–{end} of {total_records:,}</div>',
            unsafe_allow_html=True
        )

        display_cols = [c for c in
                        ["timestamp", "event", "user", "ip", "status",
                         "prediction_label", "confidence"]
                        if c in view.columns]

        page_df = view[display_cols].iloc[start:end]

        def row_style(row):
            if row["prediction_label"] == "anomaly":
                return ["background-color: rgba(255,59,92,0.07); color: #ffb3be"] * len(row)
            return [""] * len(row)

        styled = (
            page_df
            .style
            .apply(row_style, axis=1)
            .format({"confidence": "{:.2%}"})
            .set_properties(**{
                "font-size": "0.78rem",
                "font-family": "JetBrains Mono, monospace",
            })
        )
        st.dataframe(styled, use_container_width=True, hide_index=True, height=440)

        csv_bytes = view.to_csv(index=False).encode()
        st.download_button(
            "⬇ Export predictions CSV",
            data=csv_bytes,
            file_name="ai_predictions.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Anomaly Alerts
# ═══════════════════════════════════════════════════════════════════════════════
elif "Alerts" in nav:
    st.markdown("""
    <div class="section-header">
        <span class="tag">04</span>
        <h2>Anomaly Alerts</h2>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.results_df is None:
        st.markdown('<div class="info-panel">No data loaded yet. Upload a log file first.</div>',
                    unsafe_allow_html=True)
    else:
        df_res = st.session_state.results_df

        anomalies = df_res[
            (df_res["prediction_label"] == "anomaly") &
            (df_res["confidence"] >= conf_threshold)
        ].sort_values("confidence", ascending=False)

        if anomalies.empty:
            st.markdown(f"""
            <div class="alert-info">
                ✅  No high-confidence anomalies detected above the
                <strong>{conf_threshold:.0%}</strong> threshold.<br>
                Lower the threshold in the sidebar to see more alerts.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div style="font-size:0.8rem;color:#ff3b5c;font-weight:600;'
                f'margin-bottom:14px;">🚨 {len(anomalies)} high-risk events detected</div>',
                unsafe_allow_html=True,
            )

            for _, row in anomalies.head(50).iterrows():
                conf_pct = int(row["confidence"] * 100)
                severity = "CRITICAL" if conf_pct >= 90 else "HIGH"
                sev_color = "#ff3b5c" if severity == "CRITICAL" else "#ffb800"

                status_col = str(row.get("status", "")).lower()
                status_icon = "✗" if "fail" in status_col else "✓"

                st.markdown(f"""
                <div class="alert-card alert-critical" style="position:relative;">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:6px;">
                        <div>
                            <span style="color:{sev_color};font-weight:700;font-size:0.7rem;
                                         letter-spacing:0.1em;">{severity}</span>
                            &nbsp;·&nbsp;
                            <span style="color:#8b949e;font-size:0.7rem;">{row.get('timestamp','—')}</span>
                        </div>
                        <span style="font-size:0.72rem;color:#ff3b5c;font-weight:600;">{conf_pct}% confidence</span>
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;font-size:0.78rem;">
                        <div><span style="color:#8b949e;">User&nbsp;</span><strong>{row.get('user','—')}</strong></div>
                        <div><span style="color:#8b949e;">IP&nbsp;</span><strong>{row.get('ip','—')}</strong></div>
                        <div><span style="color:#8b949e;">Event&nbsp;</span><strong>{str(row.get('event','—'))[:40]}</strong></div>
                    </div>
                    <div style="margin-top:8px;">
                        <div class="conf-bar-wrap">
                            <div class="conf-bar" style="width:{conf_pct}%;background:#ff3b5c;"></div>
                        </div>
                    </div>
                    <div style="position:absolute;top:14px;right:14px;font-size:1.1rem;opacity:0.15;">⚠</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Summary table of top offenders
            st.markdown("""
            <div class="section-header" style="margin-top:8px;">
                <span class="tag">IP</span>
                <h2>Top Offending IPs</h2>
            </div>
            """, unsafe_allow_html=True)

            if "ip" in anomalies.columns:
                ip_counts = (
                    anomalies.groupby("ip")
                    .agg(events=("ip", "count"), avg_conf=("confidence", "mean"))
                    .sort_values("events", ascending=False)
                    .head(10)
                    .reset_index()
                )
                ip_counts["avg_conf"] = ip_counts["avg_conf"].map("{:.2%}".format)
                st.dataframe(ip_counts, use_container_width=True, hide_index=True)

            csv_bytes = anomalies.to_csv(index=False).encode()
            st.download_button(
                "⬇ Export anomaly alerts CSV",
                data=csv_bytes,
                file_name="anomaly_alerts.csv",
                mime="text/csv",
            )


# ── Auto-refresh ──────────────────────────────────────────────────────────────
if auto_refresh and refresh_interval:
    time.sleep(refresh_interval)
    st.rerun()