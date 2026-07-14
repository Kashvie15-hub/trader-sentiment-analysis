# Write-up: Trader Performance vs Market Sentiment

## Methodology

1. **Data prep**: Loaded the Fear/Greed index (2,644 daily rows, no missing values/duplicates)
   and the Hyperliquid trade log (211,224 fills, 32 accounts, no missing values/duplicates).
   Parsed `Timestamp IST` into a date and joined trades to the sentiment index on calendar
   date. Only 6 trades (0.003%) had no matching sentiment date and were dropped.
2. **Sentiment buckets**: Collapsed the 5-level index (Extreme Fear/Fear/Neutral/Greed/
   Extreme Greed) into **Fear**, **Greed**, and **Neutral** for a cleaner comparison.
3. **Metrics built**: daily total PnL, per-trade win rate, average trade size, trades/day,
   long/short mix, a drawdown proxy (running peak minus cumulative PnL per account), and
   per-account profiles (total PnL, win rate, avg trade size, avg trades/day, % of profitable
   trading days).
4. **Segments**: accounts were split at the median into High vs Low trade size, Frequent vs
   Infrequent traders, and (for accounts with ≥5 active trading days) Consistent winners vs
   Inconsistent based on the share of trading *days* that were net profitable — day-level
   consistency was used instead of per-trade win rate because most accounts won >80% of
   individual trades but could still lose money overall from a few large losing trades.

## Key insights

1. **Greed days are more profitable in aggregate, but Fear days are "safer" per trade.**
   Total closed PnL was higher on Greed days (~$4.87M vs ~$4.10M on Fear days), but the
   per-trade win rate was actually slightly *higher* during Fear (84.4% vs 82.5% on Greed).
   The average drawdown proxy was also deeper on Greed days than Fear days, suggesting
   Greed periods carry more of the big swings (both up and down).

2. **Traders shrink position size but trade far more often during Fear.** Average trade
   size was ~57% larger on Fear days (~$7,182) than Greed days (~$4,574), yet trade
   frequency was roughly 2.7x higher on Fear days (~793 trades/day vs ~294/day). Direction
   also flips: traders lean long on Fear days (34.7% long vs 22.2% short) and lean short on
   Greed days (27.3% long vs 36.0% short) — consistent with buying dips and fading rallies.

3. **Position size matters far more than sentiment for per-trade profitability.** The
   High-size segment earned $83–$125 average PnL per trade across all sentiment regimes,
   roughly 3–4x the Low-size segment ($9–$29). The gap between Fear and Greed *within* a
   segment is much smaller than the gap *between* segments — account-level sizing
   discipline is a stronger driver of outcomes than the sentiment backdrop itself.

## Strategy recommendations

- **Rule 1 — Size selectively, don't just chase frequency.** Since the High-size segment
  consistently out-earns the Low-size segment per trade regardless of sentiment, the
  Infrequent/larger-size trading style ($75–$93 avg PnL/trade) outperforms the
  Frequent/smaller-size style ($37–$44 avg PnL/trade) in both regimes. Favor fewer,
  better-sized trades over high-frequency small trades.
- **Rule 2 — Treat Greed days as higher-variance, not just higher-return.** Given the
  deeper average drawdown on Greed days, apply tighter risk limits (e.g., smaller max
  position or earlier stop-outs) specifically during Greed regimes, even though aggregate
  PnL is higher — the extra return is coming with extra swing risk.

## Limitations / next steps

The dataset has no explicit leverage/margin field, so trade size (USD) was used as a
sizing proxy rather than true leverage. A predictive model (next-day profitability bucket
from sentiment + behavior features) and a clustering-based archetype analysis are natural
next steps but were left as bonus scope given the 2–3 hour target for this round.
