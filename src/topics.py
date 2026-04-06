"""
=============================================================================
 Topic Modeling Module
=============================================================================
Uses Latent Dirichlet Allocation (LDA) via scikit-learn to discover latent
topics in patient reviews. Topics reveal common themes in patient feedback
such as wait times, staff behavior, billing issues, and facility cleanliness.

Generates:
  - Top words per topic bar chart
  - Topic distribution chart
  - Saves topic assignments to CSV

Usage:
    from src.topics import run_topic_modeling
    df, topic_info = run_topic_modeling(df)
=============================================================================
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

CHART_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "charts")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")

# Number of topics to extract
N_TOPICS = 8
N_TOP_WORDS = 10


def _save(fig, filename):
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   📊 Saved: {filename}")
    return path


def build_lda_model(texts, n_topics=N_TOPICS):
    """
    Build an LDA topic model.

    Steps:
    1. Vectorize text using CountVectorizer (bag-of-words)
    2. Fit LDA model with n_topics
    3. Return model, vectorizer, and document-topic matrix

    Args:
        texts: iterable of cleaned review strings
        n_topics: number of topics to discover

    Returns:
        lda_model, vectorizer, doc_topic_matrix
    """
    # CountVectorizer with stop words removal and frequency filtering
    vectorizer = CountVectorizer(
        max_df=0.90,       # Ignore terms appearing in >90% of docs
        min_df=5,          # Ignore terms appearing in <5 docs
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)  # Unigrams and bigrams
    )

    doc_term_matrix = vectorizer.fit_transform(texts)

    # Fit LDA model
    lda_model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=15,
        learning_method="online",
        random_state=42,
        n_jobs=-1,
    )

    doc_topic_matrix = lda_model.fit_transform(doc_term_matrix)

    return lda_model, vectorizer, doc_topic_matrix


def get_topic_keywords(lda_model, vectorizer, n_words=N_TOP_WORDS):
    """
    Extract top keywords for each topic.

    Returns:
        dict: {topic_id: [(word, weight), ...]}
    """
    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    for idx, topic_weights in enumerate(lda_model.components_):
        top_indices = topic_weights.argsort()[-n_words:][::-1]
        top_words = [(feature_names[i], topic_weights[i]) for i in top_indices]
        topics[idx] = top_words
    return topics


# ── Human-readable topic labels based on common healthcare themes ──────
TOPIC_LABELS = {
    0: "Wait Times & Scheduling",
    1: "Staff & Nursing Care",
    2: "Doctor Communication",
    3: "Facility & Cleanliness",
    4: "Billing & Insurance",
    5: "Treatment Quality",
    6: "Overall Experience",
    7: "Follow-up & Discharge",
}


def plot_topic_keywords(topic_keywords):
    """Bar chart showing top keywords for each topic."""
    n_topics = len(topic_keywords)
    cols = 2
    rows = (n_topics + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3.5))
    axes = axes.flatten()

    colors = plt.cm.Set2(np.linspace(0, 1, n_topics))

    for idx in range(n_topics):
        ax = axes[idx]
        words = [w for w, _ in topic_keywords[idx]]
        weights = [w for _, w in topic_keywords[idx]]
        label = TOPIC_LABELS.get(idx, f"Topic {idx}")
        ax.barh(range(len(words)), weights, color=colors[idx],
                edgecolor="white", height=0.7)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"Topic {idx}: {label}", fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8)
        sns.despine(ax=ax)

    # Hide extra subplots if odd number of topics
    for idx in range(n_topics, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("LDA Topic Keywords", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    return _save(fig, "topic_keywords.png")


def plot_topic_distribution(df):
    """Pie chart of dominant topic distribution across reviews."""
    fig, ax = plt.subplots(figsize=(8, 8))
    topic_counts = df["dominant_topic"].value_counts().sort_index()
    labels = [TOPIC_LABELS.get(i, f"Topic {i}") for i in topic_counts.index]
    colors = plt.cm.Set2(np.linspace(0, 1, len(topic_counts)))
    ax.pie(topic_counts.values, labels=labels, autopct="%1.1f%%",
           colors=colors, startangle=90, pctdistance=0.85,
           wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2))
    ax.set_title("Topic Distribution Across Reviews",
                 fontsize=14, fontweight="bold")
    return _save(fig, "topic_distribution.png")


def run_topic_modeling(df, n_topics=N_TOPICS):
    """
    Run the full topic modeling pipeline.

    Steps:
    1. Build LDA model from cleaned review text
    2. Extract top keywords per topic
    3. Assign dominant topic to each review
    4. Generate visualizations
    5. Save results

    Returns:
        df (with topic columns), topic_keywords dict
    """
    print("\n🔍 Running Topic Modeling (LDA)...")

    texts = df["review_text_clean"].fillna("").tolist()

    # ── Build Model ────────────────────────────────────────────────────
    print("   Fitting LDA model...")
    lda_model, vectorizer, doc_topic_matrix = build_lda_model(texts, n_topics)

    # ── Extract Keywords ───────────────────────────────────────────────
    topic_keywords = get_topic_keywords(lda_model, vectorizer)
    print(f"\n── Top {N_TOP_WORDS} Keywords per Topic ──")
    for idx, words in topic_keywords.items():
        label = TOPIC_LABELS.get(idx, f"Topic {idx}")
        word_str = ", ".join([w for w, _ in words[:5]])
        print(f"   Topic {idx} ({label}): {word_str}")

    # ── Assign Topics to Reviews ───────────────────────────────────────
    df["dominant_topic"] = doc_topic_matrix.argmax(axis=1)
    df["topic_confidence"] = doc_topic_matrix.max(axis=1)
    df["topic_label"] = df["dominant_topic"].map(
        lambda x: TOPIC_LABELS.get(x, f"Topic {x}")
    )

    # ── Generate Charts ────────────────────────────────────────────────
    plot_topic_keywords(topic_keywords)
    plot_topic_distribution(df)

    # ── Save Results ───────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    topic_info_path = os.path.join(OUTPUT_DIR, "topic_keywords.csv")
    rows = []
    for idx, words in topic_keywords.items():
        for word, weight in words:
            rows.append({
                "topic_id": idx,
                "topic_label": TOPIC_LABELS.get(idx, f"Topic {idx}"),
                "keyword": word,
                "weight": weight,
            })
    pd.DataFrame(rows).to_csv(topic_info_path, index=False)
    print(f"   💾 Saved topic keywords: {topic_info_path}")

    enriched_path = os.path.join(OUTPUT_DIR, "reviews_with_topics.csv")
    df.to_csv(enriched_path, index=False)
    print(f"   💾 Saved enriched CSV: {enriched_path}")
    print("✅ Topic modeling complete!")

    return df, topic_keywords


if __name__ == "__main__":
    from src.data_loader import load_and_clean_data
    df = load_and_clean_data()
    df, topics = run_topic_modeling(df)
