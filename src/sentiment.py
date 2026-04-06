"""
=============================================================================
 Sentiment Analysis Module
=============================================================================
Performs sentiment analysis on patient reviews using two methods:
  1. VADER (rule-based, tuned for social media / short text)
  2. TextBlob (pattern-based polarity)

Combines both scores to assign a final sentiment label:
  Positive / Neutral / Negative

Generates:
  - Sentiment distribution charts
  - Sentiment by department heatmap
  - Saves enriched CSV with sentiment columns

Usage:
    from src.sentiment import run_sentiment_analysis
    df = run_sentiment_analysis(df)
=============================================================================
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import nltk

# Ensure VADER lexicon is available
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

CHART_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "charts")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")


def _save(fig, filename):
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   📊 Saved: {filename}")
    return path


def compute_vader_sentiment(text):
    """Compute VADER compound sentiment score for a text."""
    analyzer = SentimentIntensityAnalyzer()
    return analyzer.polarity_scores(str(text))["compound"]


def compute_textblob_sentiment(text):
    """Compute TextBlob polarity score (-1 to 1)."""
    return TextBlob(str(text)).sentiment.polarity


def assign_label(compound_score):
    """
    Map a compound score to a categorical label.
    Thresholds: > 0.05 = Positive, < -0.05 = Negative, else Neutral
    """
    if compound_score > 0.05:
        return "Positive"
    elif compound_score < -0.05:
        return "Negative"
    else:
        return "Neutral"


def plot_sentiment_distribution(df):
    """Pie chart of overall sentiment distribution."""
    fig, ax = plt.subplots(figsize=(7, 7))
    counts = df["sentiment_label"].value_counts()
    colors = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}
    color_list = [colors.get(label, "#95a5a6") for label in counts.index]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        colors=color_list, startangle=90, pctdistance=0.85,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2)
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title("Overall Sentiment Distribution", fontsize=14, fontweight="bold")
    return _save(fig, "sentiment_distribution.png")


def plot_sentiment_by_department(df):
    """Grouped bar chart of sentiment by department."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ct = pd.crosstab(df["department"], df["sentiment_label"], normalize="index") * 100
    ct = ct.reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    ct.plot(kind="bar", ax=ax, color=["#2ecc71", "#f39c12", "#e74c3c"],
            edgecolor="white", width=0.8)
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title("Sentiment Distribution by Department", fontsize=14, fontweight="bold")
    ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    sns.despine()
    return _save(fig, "sentiment_by_department.png")


def plot_sentiment_vs_rating(df):
    """Heatmap of sentiment label counts vs rating."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ct = pd.crosstab(df["sentiment_label"], df["rating"])
    ct = ct.reindex(index=["Positive", "Neutral", "Negative"], fill_value=0)
    ct = ct.fillna(0).astype(int)
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_title("Sentiment Label vs Rating", fontsize=14, fontweight="bold")
    ax.set_ylabel("Sentiment")
    ax.set_xlabel("Rating")
    return _save(fig, "sentiment_vs_rating.png")


def run_sentiment_analysis(df):
    """
    Run full sentiment analysis pipeline.

    Steps:
    1. Compute VADER compound score for each review
    2. Compute TextBlob polarity for each review
    3. Average both scores for a combined sentiment score
    4. Assign Positive / Neutral / Negative label
    5. Generate visualizations
    6. Save enriched CSV

    Returns:
        pd.DataFrame with added sentiment columns
    """
    print("\n💬 Running Sentiment Analysis...")

    # ── Compute Scores ─────────────────────────────────────────────────
    print("   Computing VADER scores...")
    df["vader_score"] = df["review_text_clean"].apply(compute_vader_sentiment)

    print("   Computing TextBlob scores...")
    df["textblob_score"] = df["review_text_clean"].apply(compute_textblob_sentiment)

    # Combined score: average of VADER and TextBlob
    df["sentiment_score"] = (df["vader_score"] + df["textblob_score"]) / 2
    df["sentiment_label"] = df["sentiment_score"].apply(assign_label)

    # ── Summary Stats ──────────────────────────────────────────────────
    label_counts = df["sentiment_label"].value_counts()
    print(f"\n── Sentiment Summary ──")
    for label, count in label_counts.items():
        pct = count / len(df) * 100
        print(f"   {label}: {count} ({pct:.1f}%)")

    # ── Generate Charts ────────────────────────────────────────────────
    plot_sentiment_distribution(df)
    plot_sentiment_by_department(df)
    plot_sentiment_vs_rating(df)

    # ── Save enriched data ─────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    enriched_path = os.path.join(OUTPUT_DIR, "reviews_with_sentiment.csv")
    df.to_csv(enriched_path, index=False)
    print(f"   💾 Saved enriched CSV: {enriched_path}")
    print("✅ Sentiment analysis complete!")

    return df


if __name__ == "__main__":
    from src.data_loader import load_and_clean_data
    df = load_and_clean_data()
    df = run_sentiment_analysis(df)
