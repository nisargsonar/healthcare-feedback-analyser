"""
=============================================================================
 Healthcare Feedback Analyzer — Full Pipeline
=============================================================================
Single-command script that runs the entire analysis pipeline:
  1. Load and clean data
  2. Exploratory Data Analysis
  3. Sentiment Analysis (VADER + TextBlob)
  4. Topic Modeling (LDA)
  5. Predictive Model (TF-IDF + Random Forest)

Usage:
    python run_pipeline.py
=============================================================================
"""

import sys
import os
import time

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))


def main():
    start = time.time()
    print("=" * 70)
    print("  Healthcare Patient Feedback Analyzer — Full Pipeline")
    print("=" * 70)

    # ── Step 1: Load & Clean Data ──────────────────────────────────────
    from src.data_loader import load_and_clean_data
    df = load_and_clean_data()

    # ── Step 2: Exploratory Data Analysis ──────────────────────────────
    from src.eda import run_eda
    run_eda(df)

    # ── Step 3: Sentiment Analysis ─────────────────────────────────────
    from src.sentiment import run_sentiment_analysis
    df = run_sentiment_analysis(df)

    # ── Step 4: Topic Modeling ─────────────────────────────────────────
    from src.topics import run_topic_modeling
    df, topic_keywords = run_topic_modeling(df)

    # ── Step 5: Predictive Model ───────────────────────────────────────
    from src.predictor import train_predictor
    model_info = train_predictor(df)

    # ── Save final enriched dataset ────────────────────────────────────
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    final_path = os.path.join(output_dir, "reviews_final.csv")
    df.to_csv(final_path, index=False)
    print(f"\n💾 Final enriched dataset saved: {final_path}")

    elapsed = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"  ✅ Pipeline complete in {elapsed:.1f}s")
    print(f"  📊 Charts: outputs/charts/")
    print(f"  🤖 Model:  models/nps_predictor.pkl")
    print(f"  📄 Data:   outputs/reviews_final.csv")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
