# Sentiment Analysis Tool

This package contains a simple sentiment analysis tool using TF-IDF + Logistic Regression,
a sample tweet-style dataset, and a CLI for predictions.

## Files
- `sentiment_tool.py` - Main script. Train or run CLI.
- `tweet_style_100.csv` - Sample dataset (100 tweet-style rows).
- `requirements.txt` - Python dependencies.
- `README.md` - This file.

## Quick Start

1. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate    # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Train model with sample data:
   ```bash
   python sentiment_tool.py --train --sample
   ```

4. Run CLI (after training):
   ```bash
   python sentiment_tool.py --cli
   ```

5. Train with your CSV:
   ```bash
   python sentiment_tool.py --train
   # then enter path to your CSV when prompted
   ```

CSV format must have two columns: `text` and `label` (labels like positive/negative/neutral).

