"""
=============================================================================
 NPS / Rating Prediction Model
=============================================================================
Trains a TF-IDF + Random Forest classifier to predict patient rating (1-5)
from review text. This demonstrates how NLP features can model patient
satisfaction.

Produces:
  - Accuracy score & classification report
  - Confusion matrix heatmap
  - Feature importance chart
  - Saved model (pickle) for dashboard integration

Usage:
    from src.predictor import train_predictor
    model_info = train_predictor(df)
=============================================================================
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score,
)

CHART_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "charts")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def _save(fig, filename):
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   📊 Saved: {filename}")
    return path


def plot_confusion_matrix(y_true, y_pred, labels):
    """Heatmap of the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="white")
    ax.set_xlabel("Predicted Rating", fontsize=12)
    ax.set_ylabel("Actual Rating", fontsize=12)
    ax.set_title("Confusion Matrix — Rating Prediction", fontsize=14, fontweight="bold")
    return _save(fig, "confusion_matrix.png")


def plot_feature_importance(vectorizer, model, top_n=20):
    """Bar chart of the most important TF-IDF features."""
    feature_names = vectorizer.get_feature_names_out()
    importances = model.feature_importances_

    # Get top N features
    top_indices = importances.argsort()[-top_n:][::-1]
    top_features = [feature_names[i] for i in top_indices]
    top_importances = importances[top_indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    ax.barh(range(top_n), top_importances[::-1], color=colors,
            edgecolor="white", height=0.7)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1], fontsize=10)
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(f"Top {top_n} Most Important Words for Rating Prediction",
                 fontsize=14, fontweight="bold")
    sns.despine()
    return _save(fig, "feature_importance.png")


def train_predictor(df, test_size=0.2, random_state=42):
    """
    Train a TF-IDF + Random Forest model to predict patient ratings.

    Pipeline:
    1. TF-IDF vectorize the cleaned review text
    2. Train/test split (80/20)
    3. Train Random Forest classifier
    4. Evaluate with accuracy, F1, confusion matrix
    5. Extract feature importances
    6. Save model + vectorizer to disk

    Returns:
        dict with model, vectorizer, accuracy, report, and artifact paths
    """
    print("\n🤖 Training Rating Prediction Model...")

    texts = df["review_text_clean"].fillna("").tolist()
    labels = df["rating"].values

    # ── TF-IDF Vectorization ───────────────────────────────────────────
    print("   Building TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
    )
    X = vectorizer.fit_transform(texts)
    y = labels

    # ── Train/Test Split ───────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"   Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    # ── Train Random Forest ────────────────────────────────────────────
    print("   Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred)

    print(f"\n── Model Performance ──")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   Weighted F1: {f1:.4f}")
    print(f"\n{report}")

    # ── Visualizations ─────────────────────────────────────────────────
    rating_labels = sorted(df["rating"].unique())
    plot_confusion_matrix(y_test, y_pred, labels=rating_labels)
    plot_feature_importance(vectorizer, model)

    # ── Save Model ─────────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "nps_predictor.pkl")
    joblib.dump({"model": model, "vectorizer": vectorizer}, model_path)
    print(f"   💾 Saved model: {model_path}")

    # Save metrics to a text file for the dashboard
    metrics_path = os.path.join(MODEL_DIR, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"accuracy={accuracy:.4f}\n")
        f.write(f"f1_weighted={f1:.4f}\n")
        f.write(f"n_train={X_train.shape[0]}\n")
        f.write(f"n_test={X_test.shape[0]}\n")
    print(f"   💾 Saved metrics: {metrics_path}")

    print("✅ Model training complete!")

    return {
        "model": model,
        "vectorizer": vectorizer,
        "accuracy": accuracy,
        "f1": f1,
        "report": report,
    }


if __name__ == "__main__":
    from src.data_loader import load_and_clean_data
    df = load_and_clean_data()
    train_predictor(df)
