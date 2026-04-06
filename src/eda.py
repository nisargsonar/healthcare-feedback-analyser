"""
=============================================================================
 Exploratory Data Analysis (EDA) Module
=============================================================================
Generates comprehensive EDA visualizations and saves them as images.

Charts produced:
  1. Rating distribution (bar chart)
  2. Review length distribution by rating (box plot)
  3. Department-wise average rating (horizontal bar)
  4. Rating trends over time (line chart)
  5. Reviews per department (bar chart)
  6. Age distribution of reviewers (histogram)

Usage:
    from src.eda import run_eda
    run_eda(df)
=============================================================================
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Output directory for charts
CHART_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "charts")


def _save(fig, filename):
    """Save a matplotlib figure to the charts directory."""
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   📊 Saved: {filename}")
    return path


def plot_rating_distribution(df):
    """Bar chart showing count of reviews per rating (1-5)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"]
    counts = df["rating"].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Rating", fontsize=12)
    ax.set_ylabel("Number of Reviews", fontsize=12)
    ax.set_title("Patient Rating Distribution", fontsize=14, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    for i, v in enumerate(counts.values):
        ax.text(counts.index[i], v + 5, str(v), ha="center", fontweight="bold")
    sns.despine()
    return _save(fig, "rating_distribution.png")


def plot_review_length_by_rating(df):
    """Box plot of review length grouped by rating."""
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {"1": "#e74c3c", "2": "#e67e22", "3": "#f1c40f", "4": "#2ecc71", "5": "#27ae60"}
    plot_df = df.copy()
    plot_df["rating_str"] = plot_df["rating"].astype(str)
    sns.boxplot(data=plot_df, x="rating_str", y="word_count", hue="rating_str",
                palette=palette, legend=False, ax=ax)
    ax.set_xlabel("Rating", fontsize=12)
    ax.set_ylabel("Word Count", fontsize=12)
    ax.set_title("Review Length by Rating", fontsize=14, fontweight="bold")
    sns.despine()
    return _save(fig, "review_length_by_rating.png")


def plot_department_ratings(df):
    """Horizontal bar chart of average rating per department."""
    fig, ax = plt.subplots(figsize=(10, 6))
    dept_avg = df.groupby("department")["rating"].mean().sort_values()
    colors = plt.cm.RdYlGn((dept_avg.values - 1) / 4)  # Normalize 1-5 to 0-1
    ax.barh(dept_avg.index, dept_avg.values, color=colors, edgecolor="white", height=0.6)
    ax.set_xlabel("Average Rating", fontsize=12)
    ax.set_title("Average Rating by Department", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 5.5)
    for i, v in enumerate(dept_avg.values):
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontweight="bold")
    sns.despine()
    return _save(fig, "department_ratings.png")


def plot_rating_trend(df):
    """Line chart of average monthly rating over time."""
    if "year_month" not in df.columns:
        print("   ⚠️  Skipping trend chart — no date column")
        return None
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly = df.groupby("year_month")["rating"].mean().reset_index()
    monthly = monthly.sort_values("year_month")
    ax.plot(monthly["year_month"], monthly["rating"], color="#3498db",
            linewidth=2, marker="o", markersize=3)
    ax.fill_between(range(len(monthly)), monthly["rating"].values,
                     alpha=0.15, color="#3498db")
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Average Rating", fontsize=12)
    ax.set_title("Patient Satisfaction Trend Over Time", fontsize=14, fontweight="bold")
    # Show fewer x-tick labels to avoid crowding
    tick_positions = range(0, len(monthly), max(1, len(monthly) // 10))
    ax.set_xticks(list(tick_positions))
    ax.set_xticklabels([monthly["year_month"].iloc[i] for i in tick_positions], rotation=45)
    ax.set_ylim(1, 5)
    sns.despine()
    return _save(fig, "rating_trend.png")


def plot_reviews_per_department(df):
    """Bar chart of total reviews per department."""
    fig, ax = plt.subplots(figsize=(10, 5))
    dept_counts = df["department"].value_counts().sort_values(ascending=True)
    ax.barh(dept_counts.index, dept_counts.values, color="#3498db",
            edgecolor="white", height=0.6)
    ax.set_xlabel("Number of Reviews", fontsize=12)
    ax.set_title("Reviews per Department", fontsize=14, fontweight="bold")
    for i, v in enumerate(dept_counts.values):
        ax.text(v + 2, i, str(v), va="center", fontweight="bold")
    sns.despine()
    return _save(fig, "reviews_per_department.png")


def plot_age_distribution(df):
    """Histogram of reviewer age distribution."""
    if "reviewer_age" not in df.columns:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["reviewer_age"].dropna(), bins=20, color="#9b59b6",
            edgecolor="white", alpha=0.8)
    ax.set_xlabel("Age", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Reviewer Age Distribution", fontsize=14, fontweight="bold")
    sns.despine()
    return _save(fig, "age_distribution.png")


def run_eda(df):
    """
    Run all EDA visualizations and return a summary dict.
    """
    print("\n📈 Running Exploratory Data Analysis...")
    charts = {}
    charts["rating_distribution"] = plot_rating_distribution(df)
    charts["review_length_by_rating"] = plot_review_length_by_rating(df)
    charts["department_ratings"] = plot_department_ratings(df)
    charts["rating_trend"] = plot_rating_trend(df)
    charts["reviews_per_department"] = plot_reviews_per_department(df)
    charts["age_distribution"] = plot_age_distribution(df)

    # Print summary statistics
    print(f"\n── EDA Summary ──")
    print(f"   Total reviews: {len(df)}")
    print(f"   Average rating: {df['rating'].mean():.2f}")
    print(f"   Rating std: {df['rating'].std():.2f}")
    print(f"   Avg word count: {df['word_count'].mean():.0f}")
    print(f"   Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"   Departments: {df['department'].nunique()}")
    print("✅ EDA complete!")

    return charts


if __name__ == "__main__":
    from src.data_loader import load_and_clean_data
    df = load_and_clean_data()
    run_eda(df)
