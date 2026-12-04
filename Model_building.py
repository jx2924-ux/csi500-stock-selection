from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

from features import (
    FEATURE_COLUMNS, TARGET_COLUMN, FORWARD_HORIZON,
    build_features, training_frame, prediction_frame,
)
import xgboost as xgb

DATA_DIR = Path(__file__).parent / "data"
TEST_DAYS = 20    
EMBARGO_DAYS = 5

N_CV_FOLDS = 5
CV_VAL_DAYS = 20
                            
MIN_STOCKS = 30             
MAX_WEIGHT = 0.10          
DEFAULT_TOP_K = 30

def train_lgb(train_df: pd.DataFrame, val_df: pd.DataFrame) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        boosting_type='gbdt',
        objective='huber',
        learning_rate=0.03,
        n_estimators=1000,
        max_depth=6,
        num_leaves=31,          
        min_child_samples=20,   
        feature_fraction=0.8,   
        bagging_fraction=0.8,
        bagging_freq=3,
        reg_alpha=0.1,          
        reg_lambda=0.5,         
        random_state=114514,
        n_jobs=-1,
        verbose=-1
    )
    
    dates_sorted = np.sort(train_df["date"].unique())
    date_to_rank = {d: i for i, d in enumerate(dates_sorted)}
    raw_w = train_df["date"].map(date_to_rank).values.astype(float)
    sample_w = 0.3 + 0.7 * (raw_w - raw_w.min()) / (raw_w.max() - raw_w.min())

    model.fit(
        train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN],
        sample_weight=sample_w,
        eval_set=[(val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN])],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=-1), 
        ],
    )
    return model

def train_my_xgb(train_df: pd.DataFrame, val_df: pd.DataFrame):
    model = xgb.XGBRegressor(
        n_estimators=800,        
        max_depth=6,            
        learning_rate=0.03,   
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,      
        reg_lambda=0.5,       
        reg_alpha=0.1,  
        tree_method="hist",
        n_jobs=-1,
        early_stopping_rounds=40,
    )

    dates_sorted = np.sort(train_df["date"].unique())
    date_to_rank = {d: i for i, d in enumerate(dates_sorted)}
    raw_w = train_df["date"].map(date_to_rank).values.astype(float)
    sample_w = 0.3 + 0.7 * (raw_w - raw_w.min()) / (raw_w.max() - raw_w.min())

    model.fit(
        train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN],
        sample_weight=sample_w,
        eval_set=[(val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN])], # Early stopping: if model's performance becomes worse in the evaluation dataset, stop building
        verbose=False, # Not give any intermediate informations
    )
    return model

def train_xgb(train_df: pd.DataFrame, val_df: pd.DataFrame) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=-1,
        early_stopping_rounds=30,
    )

    model.fit(
        train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN],
        eval_set=[(val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN])],
        verbose=False,
    )
    return model

def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray) -> float:
    """Daily cross-sectional Spearman correlation, averaged over dates."""
    ics = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else float("nan")


def build_portfolio(scores: pd.Series, top_k: int = DEFAULT_TOP_K) -> pd.Series:
    if top_k < MIN_STOCKS:
        raise ValueError(f"top_k must be >= {MIN_STOCKS}")
    chosen = scores.sort_values(ascending=False).head(top_k).copy()
    ranks = np.arange(top_k, 0, -1, dtype=float)
    w = pd.Series(ranks / ranks.sum(), index=chosen.index)

    for _ in range(50): # Through iterations to assure each weight not to exceed 10%
        over = w > MAX_WEIGHT # Return true if w > max_weight
        if not over.any():
            break
        excess = (w[over] - MAX_WEIGHT).sum()
        w[over] = MAX_WEIGHT
        free = ~over
        if not free.any():
            break # If all the boolean value in free is false, it implies that all the stocks' initial weights exceed 10%
                  # and we have reqeighted all of them to 10%, so we should terminate the program.
        w[free] += excess * w[free] / w[free].sum()

    assert abs(w.sum() - 1.0) < 1e-6, f"weights sum to {w.sum()}"
    assert (w <= MAX_WEIGHT + 1e-9).all(), "cap violated"
    assert (w > 0).sum() >= MIN_STOCKS, "too few names"
    return w

# Walk_forward cross-validation: Splitting training dataset into five folds,
# each fold has a train window and a fixed-length validation window.

def walk_forward_cv(
        train_pool: pd.DataFrame,
        n_folds: int = N_CV_FOLDS,
        cv_val_days: int = CV_VAL_DAYS,
        embargo: int = EMBARGO_DAYS,
        compare_xgb: bool = True,
) -> dict:
    all_dates = np.sort(train_pool['date'].unique())
    n_dates = len(all_dates)
    min_needed = 60 + embargo + cv_val_days # minimum requirement for one training-validation cycle
    if n_dates < min_needed + (n_folds - 1) * cv_val_days: # Minimum requirement to run n_folds
        raise RuntimeError(
            f"train_pool only has {n_dates} dates — need at least "
            f"{min_needed + (n_folds-1)*cv_val_days} for {n_folds} CV folds."
        )
    
    ensemble_ics, xgb_ics = [], []
    for fold in range(n_folds):
        val_end_idx = n_dates - fold * cv_val_days - 1
        val_start_idx = val_end_idx - cv_val_days + 1
        train_end_idx = val_start_idx - embargo -1 
        if train_end_idx < 59:
            print(f"fold {n_folds - fold}: skipped (train too short)")
            continue
        val_start = pd.Timestamp(all_dates[val_start_idx])
        train_end = pd.Timestamp(all_dates[train_end_idx])
        # Timestamp is a process for uniform, after it, pd can directly use boolean indexing by this date
        fold_train = train_pool[train_pool['date'] <= train_end]
        fold_val = train_pool[train_pool['date'] >= val_start]

        lgb_model = train_lgb(fold_train, fold_val)
        lgb_pred = lgb_model.predict(fold_val[FEATURE_COLUMNS])
        my_xgb_model = train_my_xgb(fold_train, fold_val)
        my_xgb_pred = my_xgb_model.predict(fold_val[FEATURE_COLUMNS])
        xgb_model = train_xgb(fold_train, fold_val)
        xgb_pred  = xgb_model.predict(fold_val[FEATURE_COLUMNS])

        temp_df = pd.DataFrame({
            'date': fold_val['date'],
            'lgb': lgb_pred,
            'my_xgb': my_xgb_pred
        })

        temp_df['lgb_rank'] = temp_df.groupby('date')['lgb'].rank(pct=True) # pct refers to percentle, it maps the score to range [0,1] to unify different scales among different models.
        temp_df['my_xgb_rank'] = temp_df.groupby('date')['my_xgb'].rank(pct=True)

        fold_val_pred = (temp_df['lgb_rank'] + temp_df['my_xgb_rank']) / 2.0

        ic_ensemble = rank_ic(
                fold_val[TARGET_COLUMN].to_numpy(), fold_val_pred,
                fold_val["date"].to_numpy()
            )
        ensemble_ics.append(ic_ensemble)

        ic_xgb = float('nan')
        if compare_xgb:
            ic_xgb    = rank_ic(
                fold_val[TARGET_COLUMN].to_numpy(), xgb_pred,
                fold_val["date"].to_numpy()
            )
            xgb_ics.append(ic_xgb)
 
        fold_label = n_folds - fold
        print(
            f"   CV fold {fold_label:2d} | train≤{train_end.date()} "
            f"val≥{val_start.date()} | "
            f"Ensemble IC={ic_ensemble:.4f}"
            + (f"  XGB IC={ic_xgb:.4f}" if compare_xgb else "")
        )
    ensemble_ics = ensemble_ics[::-1]
    xgb_ics = xgb_ics[::-1]
    mean_ensemble = float(np.nanmean(ensemble_ics)) if ensemble_ics else float("nan")
    mean_xgb = float(np.nanmean(xgb_ics)) if xgb_ics else float("nan")

    print(f"\n   CV summary | Ensemble mean IC = {mean_ensemble:.4f}", end="")
    if compare_xgb:
        print(f"  |  XGB mean IC = {mean_xgb:.4f}", end="")
    print()
 
    return dict(ensemble_ics=ensemble_ics, xgb_ics=xgb_ics,
                mean_ensemble=mean_ensemble, mean_xgb=mean_xgb)

# Testing
def evaluate_on_test(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    lgb_model = train_lgb(train_df, val_df)
    my_xgb_model = train_my_xgb(train_df, val_df)
    xgb_model = train_xgb(train_df, val_df)
 
    lgb_pred = lgb_model.predict(test_df[FEATURE_COLUMNS])
    my_xgb_pred = my_xgb_model.predict(test_df[FEATURE_COLUMNS])
    xgb_pred = xgb_model.predict(test_df[FEATURE_COLUMNS])

    temp_test_df = pd.DataFrame({
        'date': test_df['date'],
        'lgb': lgb_pred,
        'my_xgb': my_xgb_pred
    })
    
    temp_test_df['lgb_rank'] = temp_test_df.groupby('date')['lgb'].rank(pct=True)
    temp_test_df['my_xgb_rank'] = temp_test_df.groupby('date')['my_xgb'].rank(pct=True)
    ensemble_pred = (temp_test_df['lgb_rank'] + temp_test_df['my_xgb_rank']) / 2.0

    ensemble_ic = rank_ic(test_df[TARGET_COLUMN].to_numpy(), ensemble_pred,
                     test_df["date"].to_numpy())
    xgb_ic = rank_ic(test_df[TARGET_COLUMN].to_numpy(), xgb_pred,
                     test_df["date"].to_numpy())
    
    ensemble_returns, xgb_returns, dates_used = [], [], []
    for d, grp in test_df.groupby('date'):
        if len(grp) < MIN_STOCKS:
            continue
        lgb_scores = pd.Series(
            lgb_model.predict(grp[FEATURE_COLUMNS]), index=grp["stock_code"])
        my_xgb_scores = pd.Series(
            my_xgb_model.predict(grp[FEATURE_COLUMNS]), index=grp["stock_code"])
        xgb_scores = pd.Series(
            xgb_model.predict(grp[FEATURE_COLUMNS]), index=grp["stock_code"])
        ensemble_scores = (lgb_scores.rank(pct=True) + my_xgb_scores.rank(pct=True)) / 2.0
        actual = grp.set_index("stock_code")[TARGET_COLUMN]
        try:
            ensemble_w   = build_portfolio(ensemble_scores, top_k=DEFAULT_TOP_K)
            ensemble_ret = (ensemble_w * actual.reindex(ensemble_w.index).fillna(0)).sum()
        except Exception:
            ensemble_ret = float("nan")
 
        try:
            xgb_w   = build_portfolio(xgb_scores, top_k=50)
            xgb_ret = (xgb_w * actual.reindex(xgb_w.index).fillna(0)).sum()
        except Exception:
            xgb_ret = float("nan")
 
        ensemble_returns.append(ensemble_ret)
        xgb_returns.append(xgb_ret)
        dates_used.append(d)
    
    mean_ensemble_ret = float(np.nanmean(ensemble_returns))
    mean_xgb_ret = float(np.nanmean(xgb_returns))

    index_df = pd.read_parquet(DATA_DIR / "index.parquet")
    index_df["date"] = pd.to_datetime(index_df["date"])
    index_df["target_5d"] = index_df["close"].pct_change(5).shift(-5)

    test_dates = test_df["date"].unique()
    bench_rets = []
    for d in sorted(test_dates):
        row = index_df[index_df["date"] == d]
        if not row.empty and not pd.isna(row["target_5d"].values[0]):
            bench_rets.append(row["target_5d"].values[0])
    bench_ret = float(np.mean(bench_rets)) if bench_rets else float("nan")
 
    print(f"   Test rank IC  — Ensemble: {ensemble_ic:.4f}  |  XGB (baseline): {xgb_ic:.4f}")
    print(f"   Mean daily portfolio return:")
    print(f"     Ensemble (mine):  {mean_ensemble_ret:.4%}")
    print(f"     XGBoost (base):   {mean_xgb_ret:.4%}")
    print(f"     bm:  {bench_ret:.4%}")
    print(f"   Excess vs bm:")
    print(f"     Ensemble excess:  {mean_ensemble_ret - bench_ret:.4%}")
    print(f"     XGB excess:  {mean_xgb_ret - bench_ret:.4%}")
 
    return dict(
        ensemble_test_ic  = ensemble_ic,
        xgb_test_ic  = xgb_ic,
        ensemble_daily_ret = mean_ensemble_ret,
        xgb_daily_ret = mean_xgb_ret,
        bench_ret     = bench_ret,
        ensemble_excess    = mean_ensemble_ret - bench_ret,
        xgb_excess    = mean_xgb_ret - bench_ret,
    )

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prices",   default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--as-of",    default=None, help="YYYYMMDD; defaults to latest date")
    p.add_argument("--top-k",    type=int, default=DEFAULT_TOP_K)
    p.add_argument("--out",      default="submissions/week1.csv")
    p.add_argument("--skip-cv",  action="store_true",
                   help="Skip walk-forward CV (faster, but less rigorous)")
    p.add_argument("--no-xgb-compare", action="store_true",
                   help="Skip training baseline XGBoost during CV (faster)")
    args = p.parse_args()
 
    print(f">> Loading {args.prices}")
    prices = pd.read_parquet(args.prices)
    print(f"   {len(prices):,} rows, {prices['stock_code'].nunique()} stocks, "
          f"dates {prices['date'].min().date()} → {prices['date'].max().date()}")
 
    print(">> Building features")
    panel = build_features(prices)
    panel = panel[panel['date'] <= '2026-04-21']
     
    as_of_ts    = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
    trading_dates = np.sort(panel["date"].unique())
    as_of_idx   = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
    cutoff_idx  = max(0, as_of_idx - FORWARD_HORIZON)
    train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
    full_pool   = training_frame(panel, max_date=train_cutoff)

    all_pool_dates = np.sort(full_pool["date"].unique())
    n_pool = len(all_pool_dates)
 
    min_required = 60 + EMBARGO_DAYS + TEST_DAYS + EMBARGO_DAYS + CV_VAL_DAYS * 2
    if n_pool < min_required:
        raise RuntimeError(
            f"Only {n_pool} dates in pool; need at least {min_required}. "
            "Download more history."
        )
 
    test_start_idx  = n_pool - TEST_DAYS
    train_pool_end_idx = test_start_idx - EMBARGO_DAYS - 1
 
    test_start   = pd.Timestamp(all_pool_dates[test_start_idx])
    train_pool_end = pd.Timestamp(all_pool_dates[train_pool_end_idx])
 
    train_pool = full_pool[full_pool["date"] <= train_pool_end]
    test_df    = full_pool[full_pool["date"] >= test_start]
 
    print(f"\n>> Data split")
    print(f"   train_pool : up to {train_pool_end.date()}  "
          f"({len(np.sort(train_pool['date'].unique()))} dates, "
          f"{len(train_pool):,} rows)")
    print(f"   embargo    : {EMBARGO_DAYS} days  "
          f"(gap = no leakage from test labels into train features)")
    print(f"   test       : {test_start.date()} onward  "
          f"({len(np.sort(test_df['date'].unique()))} dates, "
          f"{len(test_df):,} rows)  ← NOT touched until step 5")
 
    if not args.skip_cv:
        print(f"\n>> Walk-forward cross-validation  "
              f"({N_CV_FOLDS} folds × {CV_VAL_DAYS}-day val windows)")
        cv_results = walk_forward_cv(
            train_pool,
            n_folds     = N_CV_FOLDS,
            cv_val_days = CV_VAL_DAYS,
            embargo     = EMBARGO_DAYS,
            compare_xgb = not args.no_xgb_compare,
        )
    else:
        print(">> Skipping CV (--skip-cv flag set)")
        cv_results = None

    cv_val_dates = np.sort(train_pool["date"].unique())
    val_start_final = pd.Timestamp(cv_val_dates[-CV_VAL_DAYS])
    train_end_final = pd.Timestamp(
        cv_val_dates[-(CV_VAL_DAYS + EMBARGO_DAYS + 1)])
 
    train_df_final = train_pool[train_pool["date"] <= train_end_final]
    val_df_final   = train_pool[train_pool["date"] >= val_start_final]
 
    print(f"\n   Final model training (for test eval):")
    print(f"     train up to {train_end_final.date()}, "
          f"early-stop val from {val_start_final.date()}")
 
    test_results = evaluate_on_test(train_df_final, val_df_final, test_df)
 
    print("\n>> Training final model on full history")
    all_pool_dates_sorted = np.sort(full_pool["date"].unique())
    final_val_start = pd.Timestamp(
        all_pool_dates_sorted[-CV_VAL_DAYS])
    final_train_end = pd.Timestamp(
        all_pool_dates_sorted[-(CV_VAL_DAYS + EMBARGO_DAYS + 1)])
    final_train = full_pool[full_pool["date"] <= final_train_end]
    final_val   = full_pool[full_pool["date"] >= final_val_start]

    lgb_model = train_lgb(final_train, final_val)
    my_xgb_model = train_my_xgb(final_train, final_val)
    xgb_model = train_xgb(final_train, final_val)
    lgb_pred = lgb_model.predict(final_val[FEATURE_COLUMNS])
    my_xgb_pred = my_xgb_model.predict(final_val[FEATURE_COLUMNS])
    xgb_pred = xgb_model.predict(final_val[FEATURE_COLUMNS])

    temp_final = pd.DataFrame({'date': final_val['date'], 'lgb': lgb_pred, 'my_xgb': my_xgb_pred})
    temp_final['lgb_rank'] = temp_final.groupby('date')['lgb'].rank(pct=True)
    temp_final['my_xgb_rank'] = temp_final.groupby('date')['my_xgb'].rank(pct=True)
    final_val_pred = (temp_final['lgb_rank'] + temp_final['my_xgb_rank']) / 2.0

    final_ic = rank_ic(final_val[TARGET_COLUMN].to_numpy(), final_val_pred,
                       final_val["date"].to_numpy())
    print(f"   Final model val rank IC: {final_ic:.4f}")
 
    print("SUMMARY FOR REPORT")
    print("=" * 55)
    if cv_results:
        print(f"Walk-forward CV ({N_CV_FOLDS} folds):")
        for i, ic in enumerate(cv_results["ensemble_ics"], 1):
            xic = cv_results["xgb_ics"][i-1] if cv_results["xgb_ics"] else float("nan")
            print(f"  Fold {i}: Ensemble IC={ic:.4f}"
                  + (f"  XGB IC={xic:.4f}" if not np.isnan(xic) else ""))
        print(f"  Mean Ensemble IC = {cv_results['mean_ensemble']:.4f}  |  "
              f"Mean XGB IC = {cv_results['mean_xgb']:.4f}")
    print(f"\nHeld-out test set ({TEST_DAYS} days from {test_start.date()}):")
    print(f"  Ensemble test IC  = {test_results['ensemble_test_ic']:.4f}")
    print(f"  XGB test IC  = {test_results['xgb_test_ic']:.4f}")
    print(f"  Ensemble daily portfolio return  = {test_results['ensemble_daily_ret']:.4%}")
    print(f"  XGB daily portfolio return  = {test_results['xgb_daily_ret']:.4%}")
    print(f"  Benchmark      = {test_results['bench_ret']:.4%}")
    print(f"  Ensemble excess over benchmark   = {test_results['ensemble_excess']:.4%}")
    print(f"  XGB excess over benchmark   = {test_results['xgb_excess']:.4%}")
    print("=" * 55)
 
 
if __name__ == "__main__":
    main()
 