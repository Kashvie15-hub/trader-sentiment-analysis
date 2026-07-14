"""
Trader Performance vs Market Sentiment Analysis
Primetrade.ai - Data Science Intern Round-0 Assignment

This script performs Part A (data prep) and Part B (analysis) of the assignment.
Outputs (charts, tables) are saved to ../outputs/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.width", 140)
OUT = "../outputs/"

# ---------------------------------------------------------------------------
# PART A: DATA PREPARATION
# ---------------------------------------------------------------------------

print("="*70)
print("PART A: DATA PREPARATION")
print("="*70)

sentiment = pd.read_csv("../data/fear_greed_index.csv")
trades = pd.read_csv("../data/historical_data.csv")

print("\n--- Sentiment dataset ---")
print(f"Rows: {sentiment.shape[0]}, Columns: {sentiment.shape[1]}")
print(f"Columns: {list(sentiment.columns)}")
print(f"Missing values:\n{sentiment.isna().sum()}")
print(f"Duplicate rows: {sentiment.duplicated().sum()}")

print("\n--- Trader dataset ---")
print(f"Rows: {trades.shape[0]}, Columns: {trades.shape[1]}")
print(f"Columns: {list(trades.columns)}")
print(f"Missing values:\n{trades.isna().sum()}")
print(f"Duplicate rows: {trades.duplicated().sum()}")

# Drop exact duplicate rows if any
trades = trades.drop_duplicates()
sentiment = sentiment.drop_duplicates()

# --- Align by date ---
sentiment["date"] = pd.to_datetime(sentiment["date"])
trades["date"] = pd.to_datetime(trades["Timestamp IST"], format="%d-%m-%Y %H:%M")
trades["trade_date"] = trades["date"].dt.normalize()

merged = trades.merge(
    sentiment[["date", "classification", "value"]],
    left_on="trade_date", right_on="date", how="left", suffixes=("", "_sent")
)
merged = merged.rename(columns={"classification": "sentiment", "value": "sentiment_score"})
merged = merged.drop(columns=["date_sent"])

missing_sent = merged["sentiment"].isna().sum()
print(f"\nTrades with no matching sentiment date: {missing_sent} ({missing_sent/len(merged):.2%})")
merged = merged.dropna(subset=["sentiment"])

# Simplify sentiment into 2 buckets for the core Fear vs Greed question
def bucket(s):
    if "Fear" in s:
        return "Fear"
    elif "Greed" in s:
        return "Greed"
    return s

merged["sentiment_bucket"] = merged["sentiment"].apply(bucket)

print(f"\nFinal merged dataset: {merged.shape[0]} rows")
print(merged["sentiment_bucket"].value_counts())

# ---------------------------------------------------------------------------
# Build key daily / per-account metrics
# ---------------------------------------------------------------------------

# Per-trade win flag (a "win" = closed PnL > 0, only meaningful for closing trades)
merged["is_win"] = merged["Closed PnL"] > 0
merged["is_close"] = merged["Closed PnL"] != 0  # trades that actually realize PnL

# Daily aggregated metrics (across all accounts) -- for the market-wide view
daily = merged.groupby(["trade_date", "sentiment_bucket"]).agg(
    total_pnl=("Closed PnL", "sum"),
    avg_trade_size=("Size USD", "mean"),
    n_trades=("Closed PnL", "count"),
    n_accounts=("Account", "nunique"),
    long_trades=("Direction", lambda x: (x.isin(["Open Long", "Buy"])).sum()),
    short_trades=("Direction", lambda x: (x.isin(["Open Short", "Sell"])).sum()),
).reset_index()
daily["long_short_ratio"] = daily["long_trades"] / daily["short_trades"].replace(0, np.nan)

# Per-account daily metrics -- for behavior/segment analysis
acct_daily = merged.groupby(["Account", "trade_date", "sentiment_bucket"]).agg(
    daily_pnl=("Closed PnL", "sum"),
    n_trades=("Closed PnL", "count"),
    avg_size=("Size USD", "mean"),
    win_trades=("is_win", "sum"),
    close_trades=("is_close", "sum"),
).reset_index()
acct_daily["win_rate"] = acct_daily["win_trades"] / acct_daily["close_trades"].replace(0, np.nan)

# Per-account overall profile (used for segmentation)
acct_profile = merged.groupby("Account").agg(
    total_pnl=("Closed PnL", "sum"),
    total_trades=("Closed PnL", "count"),
    avg_size_usd=("Size USD", "mean"),
    win_trades=("is_win", "sum"),
    close_trades=("is_close", "sum"),
).reset_index()
acct_profile["win_rate"] = acct_profile["win_trades"] / acct_profile["close_trades"].replace(0, np.nan)
acct_profile["avg_daily_trades"] = acct_profile["total_trades"] / merged.groupby("Account")["trade_date"].nunique().values

print("\nSample of daily market-wide metrics:")
print(daily.head())

daily.to_csv(OUT + "daily_metrics.csv", index=False)
acct_profile.to_csv(OUT + "account_profiles.csv", index=False)

# ---------------------------------------------------------------------------
# PART B: ANALYSIS
# ---------------------------------------------------------------------------

print("\n" + "="*70)
print("PART B: ANALYSIS")
print("="*70)

# Q1: Does performance differ between Fear vs Greed days?
perf_by_sentiment = merged.groupby("sentiment_bucket").agg(
    total_pnl=("Closed PnL", "sum"),
    avg_pnl_per_trade=("Closed PnL", "mean"),
    win_rate=("is_win", lambda x: x[merged.loc[x.index, "is_close"]].mean()),
    n_trades=("Closed PnL", "count"),
).reset_index()
print("\nQ1: Performance by sentiment")
print(perf_by_sentiment)
perf_by_sentiment.to_csv(OUT + "q1_performance_by_sentiment.csv", index=False)

# Drawdown proxy: cumulative pnl per account per day, look at max drop from running peak
merged_sorted = merged.sort_values(["Account", "date"])
merged_sorted["cum_pnl"] = merged_sorted.groupby("Account")["Closed PnL"].cumsum()
merged_sorted["running_peak"] = merged_sorted.groupby("Account")["cum_pnl"].cummax()
merged_sorted["drawdown"] = merged_sorted["cum_pnl"] - merged_sorted["running_peak"]
dd_by_sentiment = merged_sorted.groupby("sentiment_bucket")["drawdown"].mean()
print("\nAvg drawdown proxy by sentiment:")
print(dd_by_sentiment)

# Chart 1: Total PnL by sentiment
fig, ax = plt.subplots(figsize=(6, 4))
perf_by_sentiment.plot(x="sentiment_bucket", y="total_pnl", kind="bar", ax=ax, legend=False, color=["#d62728", "#2ca02c"])
ax.set_title("Total Closed PnL: Fear vs Greed Days")
ax.set_ylabel("Total Closed PnL (USD)")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(OUT + "chart1_pnl_by_sentiment.png", dpi=120)
plt.close()

# Chart 2: Win rate by sentiment
fig, ax = plt.subplots(figsize=(6, 4))
perf_by_sentiment.plot(x="sentiment_bucket", y="win_rate", kind="bar", ax=ax, legend=False, color=["#d62728", "#2ca02c"])
ax.set_title("Win Rate: Fear vs Greed Days")
ax.set_ylabel("Win Rate")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(OUT + "chart2_winrate_by_sentiment.png", dpi=120)
plt.close()

# Q2: Do traders change behavior based on sentiment?
behavior = merged.groupby("sentiment_bucket").agg(
    avg_trade_size=("Size USD", "mean"),
    trades_per_day=("Closed PnL", "count"),
    long_pct=("Direction", lambda x: x.isin(["Open Long", "Buy"]).mean()),
    short_pct=("Direction", lambda x: x.isin(["Open Short", "Sell"]).mean()),
).reset_index()
n_days = merged.groupby("sentiment_bucket")["trade_date"].nunique()
behavior["trades_per_day"] = behavior["trades_per_day"] / behavior["sentiment_bucket"].map(n_days)
print("\nQ2: Behavior by sentiment")
print(behavior)
behavior.to_csv(OUT + "q2_behavior_by_sentiment.csv", index=False)

# Leverage proxy: Size USD / |Start Position| isn't leverage; use Size USD as position sizing proxy
# (dataset has no explicit leverage/margin column, so we use trade size as the sizing proxy)
size_dist = merged.groupby("sentiment_bucket")["Size USD"].describe()
print("\nTrade size distribution by sentiment:")
print(size_dist)

# Chart 3: Avg trade size by sentiment
fig, ax = plt.subplots(figsize=(6, 4))
behavior.plot(x="sentiment_bucket", y="avg_trade_size", kind="bar", ax=ax, legend=False, color=["#d62728", "#2ca02c"])
ax.set_title("Average Trade Size (USD): Fear vs Greed")
ax.set_ylabel("Avg Trade Size (USD)")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(OUT + "chart3_tradesize_by_sentiment.png", dpi=120)
plt.close()

# Q3: Segments
# Segment 1: high vs low avg trade size ("leverage proxy" / position sizing)
median_size = acct_profile["avg_size_usd"].median()
acct_profile["size_segment"] = np.where(acct_profile["avg_size_usd"] >= median_size, "High size", "Low size")

# Segment 2: frequent vs infrequent traders
median_freq = acct_profile["avg_daily_trades"].median()
acct_profile["freq_segment"] = np.where(acct_profile["avg_daily_trades"] >= median_freq, "Frequent", "Infrequent")

# Segment 3: consistent winners vs inconsistent -- based on % of trading DAYS with positive PnL
# (win_rate per trade is a poor discriminator here since most accounts win >85% of individual
# trades but can still lose money overall on the few large losing trades, so we look at day-level
# consistency instead)
day_level = acct_daily.groupby("Account").agg(
    pct_profitable_days=("daily_pnl", lambda x: (x > 0).mean()),
    n_active_days=("daily_pnl", "count"),
).reset_index()
acct_profile = acct_profile.merge(day_level, on="Account", how="left")
qualified = acct_profile[acct_profile["n_active_days"] >= 5].copy()
median_consistency = qualified["pct_profitable_days"].median()
qualified["consistency_segment"] = np.where(
    qualified["pct_profitable_days"] >= median_consistency, "Consistent winner", "Inconsistent"
)

print("\nQ3: Segment counts")
print("Size segment:\n", acct_profile["size_segment"].value_counts())
print("Frequency segment:\n", acct_profile["freq_segment"].value_counts())
print("Consistency segment (>=5 closed trades):\n", qualified["consistency_segment"].value_counts())

# Join segments back to trade-level to see how segments behave in Fear vs Greed
merged2 = merged.merge(acct_profile[["Account", "size_segment", "freq_segment"]], on="Account", how="left")
seg_perf = merged2.groupby(["size_segment", "sentiment_bucket"])["Closed PnL"].mean().unstack()
print("\nAvg PnL per trade -- High vs Low size segment, Fear vs Greed:")
print(seg_perf)
seg_perf.to_csv(OUT + "q3_segment_performance.csv")

freq_perf = merged2.groupby(["freq_segment", "sentiment_bucket"])["Closed PnL"].mean().unstack()
print("\nAvg PnL per trade -- Frequent vs Infrequent segment, Fear vs Greed:")
print(freq_perf)

# Chart 4: segment performance heatmap-style bar
fig, ax = plt.subplots(figsize=(7, 4))
seg_perf.plot(kind="bar", ax=ax)
ax.set_title("Avg PnL per Trade by Size Segment & Sentiment")
ax.set_ylabel("Avg Closed PnL (USD)")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(OUT + "chart4_segment_pnl.png", dpi=120)
plt.close()

print("\nAll outputs saved to", OUT)
