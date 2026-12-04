# Methodology and known limitations

These notes describe the supplied implementation. Repository preparation did not change the trained-model logic or retroactively repair historical experiments.

## What the evaluation measures

Rank IC is the mean, across dates, of the cross-sectional Spearman correlation between predictions and forward returns. Portfolio diagnostics select stocks separately on each date and average their forward returns. Those holding periods overlap; this is not a cumulative, self-financing backtest or a daily return series.

## Issues to address before reporting new benchmark results

1. **Target / benchmark mismatch.** `features.py` uses a 10-observation target while `evaluate_on_test` uses five observations for the benchmark. Align both before calculating excess returns. `target_5d` is a legacy column name.
2. **Insufficient split gap.** `EMBARGO_DAYS = 5` is shorter than the target horizon of 10. Training labels can overlap validation/test dates. Purge using each row's actual label-end date; stock observations need not coincide with the market calendar when bars are missing.
3. **Expanding validation windows.** `walk_forward_cv` calculates a validation end index but only filters on its start date. Earlier folds therefore include later validation periods. Add an upper bound to obtain the advertised fixed-length folds.
4. **Historical as-of handling.** Submission scripts construct targets from the entire cached price frame before choosing a training cutoff from global trading dates. Missing stock bars can make a label extend past the intended cutoff. Trim raw data to the as-of date and validate label-end dates for robust historical replay.
5. **Universe and adjustment bias.** Downloading today's constituents and adjusted prices cannot reconstruct the historical information set. Record a dated constituent universe and immutable data snapshots.
6. **Different portfolio sizes.** Test diagnostics compare a 30-stock ensemble portfolio against a 50-stock XGBoost portfolio. This mixes selection quality with portfolio construction differences.
7. **Execution assumptions.** No transaction costs, slippage, market-impact, or limit-lock execution model is implemented. The second submission filters zero volume on the prediction date, which does not establish future tradability.
8. **Robustness.** Portfolio builders assume enough eligible stocks for `top_k`; short histories can also break validation indexing or recency-weight normalization. Some return calculations catch broad exceptions and replace failures with NaN.

## Results status

No recorded evaluation outputs or competition results were included. Documentation therefore makes no claim of outperformance. An end-to-end rerun of the unchanged implementation would not resolve the methodological issues above. Any corrected experiment should be distinguished from the original course submissions.
