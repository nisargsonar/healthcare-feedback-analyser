# 🏥 Healthcare Patient Feedback Analyzer

> **AI-Powered Patient Experience Analytics Platform** — Built for Data Science Interview Showcase

A comprehensive end-to-end healthcare analytics platform that analyzes patient reviews using NLP, machine learning, and Claude AI to deliver actionable insights for hospital operations.

---

## ✨ Features

| Feature | Description |
|---|---|
| **📊 Exploratory Data Analysis** | Rating distributions, review length analysis, department breakdowns, temporal trends |
| **💬 Sentiment Analysis** | Dual-engine analysis with VADER + TextBlob, sentiment distribution charts |
| **🔍 Topic Modeling** | LDA-based topic discovery — identifies themes like wait times, staff behavior, billing |
| **🤖 Rating Prediction** | TF-IDF + Random Forest classifier predicts patient rating from review text |
| **🧠 Claude AI Integration** | Live review analyzer powered by Claude (claude-sonnet-4-20250514) for instant AI insights |
| **📈 Interactive Dashboard** | Professional Streamlit dashboard with filters, charts, word clouds, and live AI analysis |

---

## 🚀 Quick Start (One Command)

```bash
# Clone or navigate to the project directory
cd healthcare-feedback-analyzer

# Run the automated setup (installs everything, runs pipeline, generates notebooks)
chmod +x setup.sh
bash setup.sh
```

That's it! The setup script will:
1. ✅ Create a Python virtual environment
2. ✅ Install all dependencies
3. ✅ Download NLTK data
4. ✅ Generate 2,000 synthetic patient reviews
5. ✅ Run the full analysis pipeline (EDA → Sentiment → Topics → ML Model)
6. ✅ Generate 4 Jupyter notebooks

---

## 📊 Launch the Dashboard

```bash
source venv/bin/activate
streamlit run dashboard/app.py
```

### Enable Claude AI Analyzer (Optional)

```bash
export ANTHROPIC_API_KEY='your-api-key-here'
streamlit run dashboard/app.py
```

Get your API key at [console.anthropic.com](https://console.anthropic.com)

---

## 📁 Project Structure

```
healthcare-feedback-analyzer/
├── data/
│   └── patient_reviews.csv          # 2,000 synthetic patient reviews
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Data loading & cleaning
│   ├── eda.py                       # Exploratory data analysis
│   ├── sentiment.py                 # VADER + TextBlob sentiment
│   ├── topics.py                    # LDA topic modeling
│   └── predictor.py                 # TF-IDF + Random Forest
├── dashboard/
│   └── app.py                       # Streamlit dashboard (5 tabs)
├── notebooks/
│   ├── 1_EDA.ipynb
│   ├── 2_sentiment_analysis.ipynb
│   ├── 3_topic_modeling.ipynb
│   └── 4_predictive_model.ipynb
├── models/
│   ├── nps_predictor.pkl            # Trained model
│   └── metrics.txt                  # Model metrics
├── outputs/
│   ├── charts/                      # All generated visualizations
│   ├── reviews_final.csv            # Enriched dataset
│   └── topic_keywords.csv           # Topic keywords
├── generate_dataset.py              # Synthetic data generator
├── generate_notebooks.py            # Notebook generator
├── run_pipeline.py                  # Full pipeline script
├── setup.sh                         # One-command setup
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Data** | pandas, numpy |
| **NLP / Sentiment** | NLTK, VADER, TextBlob |
| **ML** | scikit-learn (TF-IDF, Random Forest, LDA) |
| **Visualization** | Plotly, Matplotlib, Seaborn, WordCloud |
| **Dashboard** | Streamlit |
| **AI** | Anthropic Claude API (claude-sonnet-4-20250514) |

---

## 📈 Key Insights Generated

1. **Patient Satisfaction Patterns** — Rating distributions reveal that ~60% of reviews are positive (4-5 stars)
2. **Sentiment-Rating Correlation** — NLP sentiment scores strongly correlate with star ratings
3. **Common Themes** — LDA uncovers 8 key topics: wait times, staff behavior, billing, cleanliness, communication, treatment quality, overall experience, and follow-up care
4. **Predictive Power** — Text alone can predict patient ratings with reasonable accuracy using Random Forest
5. **Actionable Improvements** — Claude AI generates specific, actionable recommendations from individual reviews

---

## 🎯 Interview Talking Points

- **End-to-End Pipeline**: Demonstrates full DS workflow from data ingestion to deployment
- **Multiple NLP Techniques**: VADER, TextBlob, TF-IDF, LDA — shows breadth of NLP knowledge
- **ML with Evaluation**: Proper train/test split, confusion matrix, feature importance analysis
- **LLM Integration**: Real-world Claude API usage for production-quality AI insights
- **Interactive Dashboard**: Streamlit app with professional UI, filters, and live AI analysis
- **Automation**: One-command setup shows engineering maturity
- **Code Quality**: Well-documented, modular code with clear separation of concerns

---

## 📋 Requirements

- Python 3.9+
- Anthropic API key (optional — only for the AI Analyzer tab)

---

## 📝 License

This project is built for educational and interview demonstration purposes.
