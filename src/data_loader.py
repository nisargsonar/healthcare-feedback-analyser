"""
=============================================================================
 Data Loading & Cleaning Module
=============================================================================
Loads the patient reviews CSV, handles missing values, cleans text columns,
and adds derived features (review_length, word_count, year, month).

Usage:
    from src.data_loader import load_and_clean_data
    df = load_and_clean_data()
=============================================================================
"""

import os
import re
import pandas as pd
import numpy as np

# Default path (relative to project root)
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "patient_reviews.csv")


def clean_text(text):
    """
    Clean a single review text string:
    - Convert to lowercase
    - Remove HTML tags
    - Remove special characters (keep letters, numbers, spaces, basic punctuation)
    - Collapse multiple spaces
    - Strip leading/trailing whitespace
    """
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)           # Remove HTML tags
    text = re.sub(r"[^a-z0-9\s.,!?;:'\"-]", " ", text)  # Keep basic chars
    text = re.sub(r"\s+", " ", text)                # Collapse whitespace
    return text.strip()


def load_and_clean_data(filepath=None):
    """
    Load the patient reviews CSV and perform cleaning.

    Steps:
    1. Load CSV with pandas
    2. Drop rows where 'review_text' is completely missing
    3. Fill other missing values with sensible defaults
    4. Clean the review text
    5. Add derived features: review_length, word_count, year, month

    Returns:
        pd.DataFrame: Cleaned and enriched dataframe
    """
    if filepath is None:
        filepath = DATA_PATH

    print("📂 Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"   Raw shape: {df.shape}")

    # ── Handle Missing Values ──────────────────────────────────────────
    # Drop rows with no review text (these are useless for analysis)
    initial_len = len(df)
    df = df.dropna(subset=["review_text"])
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"   Dropped {dropped} rows with missing review_text")

    # Fill other missing values
    if "rating" in df.columns:
        df["rating"] = df["rating"].fillna(df["rating"].median())
        df["rating"] = df["rating"].astype(int)

    if "hospital_name" in df.columns:
        df["hospital_name"] = df["hospital_name"].fillna("Unknown Hospital")

    if "department" in df.columns:
        df["department"] = df["department"].fillna("General Medicine")

    if "reviewer_age" in df.columns:
        df["reviewer_age"] = df["reviewer_age"].fillna(df["reviewer_age"].median())

    if "gender" in df.columns:
        df["gender"] = df["gender"].fillna("Prefer not to say")

    # ── Clean Text ─────────────────────────────────────────────────────
    print("🧹 Cleaning review text...")
    df["review_text_clean"] = df["review_text"].apply(clean_text)

    # ── Derived Features ───────────────────────────────────────────────
    df["review_length"] = df["review_text_clean"].str.len()
    df["word_count"] = df["review_text_clean"].str.split().str.len()

    # Parse date and extract year/month for temporal analysis
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["year_month"] = df["date"].dt.to_period("M").astype(str)

    print(f"   Cleaned shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    print("✅ Data loading & cleaning complete!")

    return df


if __name__ == "__main__":
    df = load_and_clean_data()
    print("\n── Sample Data ──")
    print(df.head(3).to_string())
    print(f"\n── Data Types ──\n{df.dtypes}")
