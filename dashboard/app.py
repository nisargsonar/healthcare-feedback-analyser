"""
=============================================================================
 Healthcare Feedback Analyzer — Streamlit Dashboard
=============================================================================
Professional interactive dashboard with 5 tabs:
  1. Overview — KPIs, rating distribution, department scores
  2. Sentiment Analysis — pie charts, word clouds, dept breakdown
  3. Topic Modeling — topic clusters, keyword charts
  4. Predictive Model — accuracy, confusion matrix, feature importance
  5. AI Review Analyzer — Live Claude API integration

Run:
    streamlit run dashboard/app.py
=============================================================================
"""

import sys
import os

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO

# ══════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & STYLING
# ══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Healthcare Feedback Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional look
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
    }

    /* Metric cards */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #00d4ff;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        color: #a0a0c0;
    }

    /* Headers */
    h1 {
        color: #00d4ff !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
    }
    h2, h3 {
        color: #e0e0ff !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #0d0d2b 100%);
        border-right: 1px solid rgba(0,212,255,0.15);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #a0a0c0;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d4ff20, #7c3aed20) !important;
        color: #00d4ff !important;
    }

    /* Cards */
    .css-1r6slb0, [data-testid="stExpander"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
    }

    /* Hide streamlit branding */
    #MainMenu, footer, header {visibility: hidden;}

    /* Custom KPI card */
    .kpi-card {
        background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(124,58,237,0.08));
        border: 1px solid rgba(0,212,255,0.15);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,212,255,0.15);
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #00d4ff;
        margin: 0;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #a0a0c0;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
#  DATA LOADING (cached)
# ══════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data():
    """Load the final enriched dataset."""
    final_path = os.path.join(PROJECT_ROOT, "outputs", "reviews_final.csv")
    if os.path.exists(final_path):
        df = pd.read_csv(final_path)
    else:
        # Fallback: load raw + run minimal processing
        raw_path = os.path.join(PROJECT_ROOT, "data", "patient_reviews.csv")
        df = pd.read_csv(raw_path)
        df["review_text_clean"] = df["review_text"].str.lower()
        df["word_count"] = df["review_text"].str.split().str.len()
        df["review_length"] = df["review_text"].str.len()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        if "year" not in df.columns:
            df["year"] = df["date"].dt.year
        if "month" not in df.columns:
            df["month"] = df["date"].dt.month
    return df


@st.cache_resource
def load_model():
    """Load the trained prediction model."""
    model_path = os.path.join(PROJECT_ROOT, "models", "nps_predictor.pkl")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None


# ══════════════════════════════════════════════════════════════════════════
#  SIDEBAR FILTERS
# ══════════════════════════════════════════════════════════════════════════

def render_sidebar(df):
    """Render sidebar filters and return filtered dataframe."""
    with st.sidebar:
        st.markdown("## 🏥 Filters")
        st.markdown("---")

        # Department filter
        departments = ["All Departments"] + sorted(df["department"].unique().tolist())
        selected_dept = st.selectbox("🏢 Department", departments)

        # Date range filter
        if "date" in df.columns and df["date"].notna().any():
            min_date = df["date"].min().date()
            max_date = df["date"].max().date()
            date_range = st.date_input(
                "📅 Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
        else:
            date_range = None

        # Rating filter
        rating_range = st.slider("⭐ Rating Range", 1, 5, (1, 5))

        # Sentiment filter
        if "sentiment_label" in df.columns:
            sentiments = ["All"] + sorted(df["sentiment_label"].unique().tolist())
            selected_sentiment = st.selectbox("💬 Sentiment", sentiments)
        else:
            selected_sentiment = "All"

        st.markdown("---")
        st.markdown(
            "<div style='text-align:center; color:#666; font-size:0.8rem;'>"
            "Healthcare Feedback Analyzer<br>Built for Data Science Interview</div>",
            unsafe_allow_html=True,
        )

    # Apply filters
    filtered = df.copy()
    if selected_dept != "All Departments":
        filtered = filtered[filtered["department"] == selected_dept]
    if date_range and len(date_range) == 2:
        filtered = filtered[
            (filtered["date"].dt.date >= date_range[0]) &
            (filtered["date"].dt.date <= date_range[1])
        ]
    filtered = filtered[
        (filtered["rating"] >= rating_range[0]) &
        (filtered["rating"] <= rating_range[1])
    ]
    if selected_sentiment != "All" and "sentiment_label" in filtered.columns:
        filtered = filtered[filtered["sentiment_label"] == selected_sentiment]

    return filtered


# ══════════════════════════════════════════════════════════════════════════
#  HELPER: Plotly theme
# ══════════════════════════════════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e0e0ff"),
    margin=dict(l=40, r=40, t=50, b=40),
)

SENTIMENT_COLORS = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}
RATING_COLORS = {1: "#e74c3c", 2: "#e67e22", 3: "#f1c40f", 4: "#2ecc71", 5: "#27ae60"}


# ══════════════════════════════════════════════════════════════════════════
#  TAB 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════

def render_overview(df):
    st.markdown("## 📊 Dashboard Overview")

    # ── KPI Row ────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{len(df):,}</p>
            <p class="kpi-label">Total Reviews</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{df['rating'].mean():.2f}</p>
            <p class="kpi-label">Avg Rating</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        positive_pct = (df["sentiment_label"] == "Positive").mean() * 100 if "sentiment_label" in df.columns else 0
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{positive_pct:.1f}%</p>
            <p class="kpi-label">Positive Sentiment</p>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{df['department'].nunique()}</p>
            <p class="kpi-label">Departments</p>
        </div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""<div class="kpi-card">
            <p class="kpi-value">{df['hospital_name'].nunique()}</p>
            <p class="kpi-label">Hospitals</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row ─────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        # Rating distribution
        counts = df["rating"].value_counts().sort_index()
        fig = go.Figure(go.Bar(
            x=counts.index, y=counts.values,
            marker_color=[RATING_COLORS.get(r, "#3498db") for r in counts.index],
            text=counts.values, textposition="outside",
        ))
        fig.update_layout(
            title="Rating Distribution", xaxis_title="Rating",
            yaxis_title="Reviews", **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Department average ratings
        dept_avg = df.groupby("department")["rating"].mean().sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            y=dept_avg.index, x=dept_avg.values,
            orientation="h",
            marker_color=px.colors.sequential.Tealgrn,
            text=[f"{v:.2f}" for v in dept_avg.values],
            textposition="outside",
        ))
        fig.update_layout(
            title="Avg Rating by Department",
            xaxis_title="Average Rating", xaxis_range=[0, 5.5],
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Trend Chart ────────────────────────────────────────────────────
    if "date" in df.columns:
        monthly = df.set_index("date").resample("ME")["rating"].mean().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["date"], y=monthly["rating"],
            mode="lines+markers", line=dict(color="#00d4ff", width=2.5),
            marker=dict(size=5), fill="tozeroy",
            fillcolor="rgba(0,212,255,0.08)",
        ))
        fig.update_layout(
            title="Patient Satisfaction Trend Over Time",
            xaxis_title="Date", yaxis_title="Avg Rating",
            yaxis_range=[1, 5], **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  TAB 2: SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def render_sentiment(df):
    st.markdown("## 💬 Sentiment Analysis")

    if "sentiment_label" not in df.columns:
        st.warning("Sentiment data not available. Run the pipeline first.")
        return

    col1, col2 = st.columns(2)

    with col1:
        # Sentiment pie chart
        counts = df["sentiment_label"].value_counts()
        fig = go.Figure(go.Pie(
            labels=counts.index, values=counts.values,
            marker_colors=[SENTIMENT_COLORS.get(l, "#999") for l in counts.index],
            hole=0.5, textinfo="label+percent",
            textfont_size=13,
        ))
        fig.update_layout(title="Sentiment Distribution", **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Sentiment by department stacked bar
        ct = pd.crosstab(df["department"], df["sentiment_label"], normalize="index") * 100
        ct = ct.reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
        fig = go.Figure()
        for sentiment in ["Positive", "Neutral", "Negative"]:
            if sentiment in ct.columns:
                fig.add_trace(go.Bar(
                    y=ct.index, x=ct[sentiment], name=sentiment,
                    orientation="h",
                    marker_color=SENTIMENT_COLORS[sentiment],
                ))
        fig.update_layout(
            barmode="stack", title="Sentiment by Department",
            xaxis_title="Percentage (%)", **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Word Clouds ────────────────────────────────────────────────────
    st.markdown("### ☁️ Word Clouds")
    wc_col1, wc_col2 = st.columns(2)

    for col, sentiment, color in [
        (wc_col1, "Positive", "Greens"),
        (wc_col2, "Negative", "Reds"),
    ]:
        with col:
            subset = df[df["sentiment_label"] == sentiment]["review_text_clean"]
            text = " ".join(subset.dropna().tolist())
            if text.strip():
                wc = WordCloud(
                    width=600, height=400,
                    background_color="#0f0f23",
                    colormap=color,
                    max_words=80,
                    contour_width=1,
                    contour_color="#333",
                ).generate(text)
                fig_wc, ax = plt.subplots(figsize=(8, 5))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title(f"{sentiment} Reviews", color="white", fontsize=14, fontweight="bold")
                fig_wc.patch.set_facecolor("#0f0f23")
                st.pyplot(fig_wc)
                plt.close(fig_wc)

    # ── Score Distribution ─────────────────────────────────────────────
    if "vader_score" in df.columns:
        st.markdown("### 📈 Sentiment Score Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df["vader_score"], name="VADER", opacity=0.7,
            marker_color="#00d4ff", nbinsx=50,
        ))
        if "textblob_score" in df.columns:
            fig.add_trace(go.Histogram(
                x=df["textblob_score"], name="TextBlob", opacity=0.7,
                marker_color="#7c3aed", nbinsx=50,
            ))
        fig.update_layout(
            barmode="overlay", title="VADER vs TextBlob Score Distribution",
            xaxis_title="Score", yaxis_title="Count", **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  TAB 3: TOPIC MODELING
# ══════════════════════════════════════════════════════════════════════════

def render_topics(df):
    st.markdown("## 🔍 Topic Modeling")

    if "dominant_topic" not in df.columns:
        st.warning("Topic data not available. Run the pipeline first.")
        return

    col1, col2 = st.columns(2)

    with col1:
        # Topic distribution pie
        if "topic_label" in df.columns:
            counts = df["topic_label"].value_counts()
        else:
            counts = df["dominant_topic"].value_counts().sort_index()
        fig = go.Figure(go.Pie(
            labels=counts.index, values=counts.values,
            hole=0.4, textinfo="label+percent",
            marker_colors=px.colors.qualitative.Set2,
        ))
        fig.update_layout(title="Topic Distribution", **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Topic vs Rating
        if "topic_label" in df.columns:
            topic_rating = df.groupby("topic_label")["rating"].mean().sort_values(ascending=True)
        else:
            topic_rating = df.groupby("dominant_topic")["rating"].mean().sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            y=topic_rating.index.astype(str), x=topic_rating.values,
            orientation="h",
            marker_color=px.colors.qualitative.Set2[:len(topic_rating)],
            text=[f"{v:.2f}" for v in topic_rating.values],
            textposition="outside",
        ))
        fig.update_layout(
            title="Average Rating by Topic",
            xaxis_title="Average Rating", xaxis_range=[0, 5.5],
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Topic Keywords Table ───────────────────────────────────────────
    keywords_path = os.path.join(PROJECT_ROOT, "outputs", "topic_keywords.csv")
    if os.path.exists(keywords_path):
        st.markdown("### 📝 Top Keywords per Topic")
        kw_df = pd.read_csv(keywords_path)
        topic_names = kw_df["topic_label"].unique()

        for topic in topic_names:
            topic_kw = kw_df[kw_df["topic_label"] == topic].head(8)
            words = ", ".join(topic_kw["keyword"].tolist())
            st.markdown(f"**{topic}**: {words}")

    # ── Topic Image ────────────────────────────────────────────────────
    topic_img = os.path.join(PROJECT_ROOT, "outputs", "charts", "topic_keywords.png")
    if os.path.exists(topic_img):
        st.markdown("### 📊 Topic Keyword Weights")
        st.image(topic_img, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  TAB 4: PREDICTIVE MODEL
# ══════════════════════════════════════════════════════════════════════════

def render_predictor(df):
    st.markdown("## 🤖 Rating Prediction Model")
    st.markdown("*TF-IDF + Random Forest Classifier — predicts patient rating (1-5) from review text*")

    # ── Metrics ────────────────────────────────────────────────────────
    metrics_path = os.path.join(PROJECT_ROOT, "models", "metrics.txt")
    if os.path.exists(metrics_path):
        metrics = {}
        with open(metrics_path) as f:
            for line in f:
                k, v = line.strip().split("=")
                metrics[k] = v

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f"""<div class="kpi-card">
                <p class="kpi-value">{float(metrics.get('accuracy',0))*100:.1f}%</p>
                <p class="kpi-label">Accuracy</p>
            </div>""", unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""<div class="kpi-card">
                <p class="kpi-value">{float(metrics.get('f1_weighted',0))*100:.1f}%</p>
                <p class="kpi-label">F1 Score (Weighted)</p>
            </div>""", unsafe_allow_html=True)
        with mc3:
            st.markdown(f"""<div class="kpi-card">
                <p class="kpi-value">{metrics.get('n_train','—')}</p>
                <p class="kpi-label">Training Samples</p>
            </div>""", unsafe_allow_html=True)
        with mc4:
            st.markdown(f"""<div class="kpi-card">
                <p class="kpi-value">{metrics.get('n_test','—')}</p>
                <p class="kpi-label">Test Samples</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts ─────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    cm_path = os.path.join(PROJECT_ROOT, "outputs", "charts", "confusion_matrix.png")
    fi_path = os.path.join(PROJECT_ROOT, "outputs", "charts", "feature_importance.png")

    with col1:
        st.markdown("### Confusion Matrix")
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.info("Run the pipeline to generate the confusion matrix.")

    with col2:
        st.markdown("### Feature Importance")
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
        else:
            st.info("Run the pipeline to generate feature importance chart.")

    # ── Try-it-out Predictor ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🎯 Predict a Rating")
    model_data = load_model()
    if model_data:
        review_input = st.text_area(
            "Paste a patient review to predict its rating:",
            placeholder="The doctor was very attentive and the wait time was reasonable...",
            height=100,
        )
        if st.button("🔮 Predict Rating", type="primary"):
            if review_input.strip():
                X_input = model_data["vectorizer"].transform([review_input.lower()])
                prediction = model_data["model"].predict(X_input)[0]
                proba = model_data["model"].predict_proba(X_input)[0]

                stars = "⭐" * int(prediction)
                st.success(f"**Predicted Rating: {prediction}/5** {stars}")

                # Show probability breakdown
                fig = go.Figure(go.Bar(
                    x=[f"Rating {i+1}" for i in range(len(proba))],
                    y=proba,
                    marker_color=[RATING_COLORS.get(i+1, "#3498db") for i in range(len(proba))],
                    text=[f"{p:.1%}" for p in proba],
                    textposition="outside",
                ))
                fig.update_layout(
                    title="Prediction Confidence",
                    yaxis_title="Probability",
                    yaxis_range=[0, 1], **PLOTLY_LAYOUT,
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Model not found. Run `python run_pipeline.py` first.")


# ══════════════════════════════════════════════════════════════════════════
#  TAB 5: CLAUDE AI LIVE ANALYZER
# ══════════════════════════════════════════════════════════════════════════

def render_ai_analyzer():
    st.markdown("## 🧠 AI-Powered Review Analyzer")
    st.markdown("*Powered by Claude AI (claude-sonnet-4-20250514) — Enter any patient review for instant analysis*")

    # Check for API key
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        api_key = st.text_input(
            "🔑 Enter your Anthropic API Key:",
            type="password",
            help="Get your key at https://console.anthropic.com",
        )
        if not api_key:
            st.info("Enter your Anthropic API key above to use the AI analyzer.")
            return

    review_text = st.text_area(
        "📝 Paste a patient review for AI analysis:",
        placeholder="Example: I went to the emergency department and had to wait 3 hours before anyone saw me. The nurses were apologetic but the doctor was dismissive and barely examined me. The billing was outrageous and no one explained the charges. The only positive was the clean restrooms.",
        height=150,
    )

    if st.button("🚀 Analyze with Claude AI", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a review to analyze.")
            return

        with st.spinner("🤔 Claude is analyzing..."):
            try:
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)

                prompt = f"""You are a healthcare analytics expert. Analyze the following patient review and provide a structured analysis.

PATIENT REVIEW:
\"{review_text}\"

Provide your analysis in the following exact format:

## 😊 Sentiment Analysis
**Overall Sentiment:** [Positive/Negative/Neutral]
**Sentiment Score:** [1-10, where 1=Very Negative, 10=Very Positive]
**Explanation:** [Brief explanation of sentiment]

## 🏷️ Key Themes Extracted
- [Theme 1]
- [Theme 2]
- [Theme 3]
(List all relevant themes found)

## 🏥 Suggested Hospital Improvements
1. [Specific, actionable improvement based on the review]
2. [Another improvement]
3. [Another improvement]

## 📊 Predicted NPS Impact
**NPS Category:** [Promoter (9-10) / Passive (7-8) / Detractor (0-6)]
**Predicted Score:** [0-10]
**Impact Analysis:** [How this type of feedback affects overall NPS]

## 🎯 Priority Actions
**Urgency Level:** [High/Medium/Low]
**Department Focus:** [Which department should act]
**Key Action:** [Single most important action to take]"""

                message = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )

                response = message.content[0].text

                # Display in a nice container
                st.markdown("---")
                st.markdown("### 📋 AI Analysis Results")
                st.markdown(response)

            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.info("Make sure your API key is valid and you have sufficient credits.")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════

def main():
    # ── Header ─────────────────────────────────────────────────────────
    st.markdown(
        "<h1 style='text-align:center; margin-bottom:0;'>🏥 Healthcare Patient Feedback Analyzer</h1>"
        "<p style='text-align:center; color:#a0a0c0; font-size:1.1rem; margin-top:0;'>"
        "AI-Powered Patient Experience Analytics Platform</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── Load Data ──────────────────────────────────────────────────────
    df = load_data()
    filtered_df = render_sidebar(df)

    # ── Display filtered count ─────────────────────────────────────────
    if len(filtered_df) < len(df):
        st.caption(f"Showing {len(filtered_df):,} of {len(df):,} reviews (filtered)")

    # ── Tabs ───────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "💬 Sentiment",
        "🔍 Topics",
        "🤖 Prediction",
        "🧠 AI Analyzer",
    ])

    with tab1:
        render_overview(filtered_df)
    with tab2:
        render_sentiment(filtered_df)
    with tab3:
        render_topics(filtered_df)
    with tab4:
        render_predictor(filtered_df)
    with tab5:
        render_ai_analyzer()


if __name__ == "__main__":
    main()
