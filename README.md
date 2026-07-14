# Trader Performance vs Market Sentiment

**Primetrade.ai — Data Science / Analytics Intern, Round-0 Assignment**

This project analyzes how Bitcoin market sentiment (Fear/Greed Index) relates to
trader behavior and performance on Hyperliquid, using historical trade-level data.

## Repo structure

```
├── data/                              # input datasets (as provided)
│   ├── fear_greed_index.csv
│   └── historical_data.csv
├── notebooks/
│   ├── analysis.py                    # analysis script (same logic as notebook)
│   └── trader_sentiment_analysis.ipynb  # executed notebook with all outputs
├── outputs/                           # generated charts and tables
│   ├── chart1_pnl_by_sentiment.png
│   ├── chart2_winrate_by_sentiment.png
│   ├── chart3_tradesize_by_sentiment.png
│   ├── chart4_segment_pnl.png
│   ├── daily_metrics.csv
│   ├── account_profiles.csv
│   ├── q1_performance_by_sentiment.csv
│   ├── q2_behavior_by_sentiment.csv
│   └── q3_segment_performance.csv
└── WRITEUP.md                         # methodology, insights, strategy recommendations
```

## Setup & how to run

Requires Python 3.10+.

```bash
pip install pandas numpy matplotlib jupyter
```

Run as a script:

```bash
cd notebooks
python analysis.py
```

Or open the executed notebook directly to see all outputs inline:

```bash
jupyter notebook notebooks/trader_sentiment_analysis.ipynb
```

All charts and result tables are written to `outputs/`.

## Data

- **Bitcoin Fear/Greed Index**: daily sentiment classification (Fear, Extreme Fear,
  Neutral, Greed, Extreme Greed), 2018–2025, 2644 rows, no missing values.
- **Hyperliquid historical trades**: 211,224 individual fills across 32 accounts,
  covering account, coin, execution price, size, side/direction, closed PnL,
  fees, and timestamps. No missing values or duplicate rows.

Datasets were joined on calendar date (trade timestamp → date, matched to the
sentiment date). Only 6 of 211,224 trades (0.003%) had no matching sentiment date
and were dropped after the join.

See `WRITEUP.md` for full methodology, findings, and strategy recommendations.
