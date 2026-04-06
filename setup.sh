#!/bin/bash
# =============================================================================
#  Healthcare Feedback Analyzer — One-Command Setup
# =============================================================================
# This script automates the entire setup:
#   1. Creates a Python virtual environment
#   2. Installs all dependencies
#   3. Downloads NLTK data
#   4. Generates the synthetic dataset
#   5. Runs the full analysis pipeline
#   6. Generates Jupyter notebooks
#
# Usage:
#   chmod +x setup.sh
#   bash setup.sh
# =============================================================================

set -e  # Exit on any error

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║   🏥 Healthcare Patient Feedback Analyzer — Setup              ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""

# Navigate to project root
cd "$(dirname "$0")"
PROJECT_DIR=$(pwd)

# ── Step 1: Virtual Environment ───────────────────────────────────────
echo "📦 Step 1/6: Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   ✅ Virtual environment created"
else
    echo "   ✅ Virtual environment already exists"
fi

# Activate venv
source venv/bin/activate

# ── Step 2: Install Dependencies ──────────────────────────────────────
echo ""
echo "📦 Step 2/6: Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "   ✅ All packages installed"

# ── Step 3: NLTK Data ─────────────────────────────────────────────────
echo ""
echo "📦 Step 3/6: Downloading NLTK data..."
python3 -c "
import nltk
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
print('   ✅ NLTK data downloaded')
"

# ── Step 4: Generate Dataset ──────────────────────────────────────────
echo ""
echo "📦 Step 4/6: Generating synthetic patient reviews dataset..."
python3 generate_dataset.py

# ── Step 5: Run Full Pipeline ─────────────────────────────────────────
echo ""
echo "📦 Step 5/6: Running analysis pipeline..."
python3 run_pipeline.py

# ── Step 6: Generate Notebooks ────────────────────────────────────────
echo ""
echo "📦 Step 6/6: Generating Jupyter notebooks..."
python3 generate_notebooks.py

# ── Done! ─────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║   ✅ Setup Complete!                                            ║"
echo "╠══════════════════════════════════════════════════════════════════╣"
echo "║                                                                ║"
echo "║   To start the dashboard:                                      ║"
echo "║     source venv/bin/activate                                    ║"
echo "║     streamlit run dashboard/app.py                              ║"
echo "║                                                                ║"
echo "║   Optional: Set Claude API key for AI analyzer:                 ║"
echo "║     export ANTHROPIC_API_KEY='your-key-here'                    ║"
echo "║                                                                ║"
echo "║   To view notebooks:                                           ║"
echo "║     jupyter notebook notebooks/                                 ║"
echo "║                                                                ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
