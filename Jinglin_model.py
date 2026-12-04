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
        train_df[FEATURE_COLUMNS], train_df["target_5d_cs"],
        sample_weight=sample_w,
        eval_set=[(val_df[FEATURE_COLUMNS], val_df["target_5d_cs"])],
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
        random_state=114514
    )  

    dates_sorted = np.sort(train_df["date"].unique())
    date_to_rank = {d: i for i, d in enumerate(dates_sorted)}
    raw_w = train_df["date"].map(date_to_rank).values.astype(float)
    sample_w = 0.3 + 0.7 * (raw_w - raw_w.min()) / (raw_w.max() - raw_w.min())

    model.fit(
        train_df[FEATURE_COLUMNS], train_df["target_5d_cs"],
        sample_weight=sample_w,
        eval_set=[(val_df[FEATURE_COLUMNS], val_df["target_5d_cs"])],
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

    for _ in range(50):
        over = w > MAX_WEIGHT
        if not over.any():
            break
        excess = (w[over] - MAX_WEIGHT).sum()
        w[over] = MAX_WEIGHT
        free = ~over
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()

    assert abs(w.sum() - 1.0) < 1e-6, f"weights sum to {w.sum()}"
    assert (w <= MAX_WEIGHT + 1e-9).all(), "cap violated"
    assert (w > 0).sum() >= MIN_STOCKS, "too few names"
    return w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prices",   default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--as-of",    default=None, help="YYYYMMDD; defaults to latest date")
    p.add_argument("--top-k",    type=int, default=DEFAULT_TOP_K)
    p.add_argument("--out",      default="submissions/week2.csv")
    p.add_argument("--skip-cv",  action="store_true",
                   help="Skip walk-forward CV (faster, but less rigorous)")
    p.add_argument("--no-xgb-compare", action="store_true",
                   help="Skip training baseline XGBoost during CV (faster)")
    args = p.parse_args()
    prices = pd.read_parquet(args.prices)
    panel = build_features(prices)
    as_of_ts    = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
    trading_dates = np.sort(panel["date"].unique())
    as_of_idx   = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
    cutoff_idx  = max(0, as_of_idx - FORWARD_HORIZON)
    train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
    full_pool   = training_frame(panel, max_date=train_cutoff)

    full_pool = full_pool.copy()
    full_pool["target_5d_cs"] = (
    full_pool[TARGET_COLUMN]
    - full_pool.groupby("date")[TARGET_COLUMN].transform("median")
    )

    all_pool_dates_sorted = np.sort(full_pool["date"].unique())
    final_val_start = pd.Timestamp(
        all_pool_dates_sorted[-CV_VAL_DAYS])
    final_train_end = pd.Timestamp(
        all_pool_dates_sorted[-(CV_VAL_DAYS + EMBARGO_DAYS + 1)])
    final_train = full_pool[full_pool["date"] <= final_train_end]
    final_val   = full_pool[full_pool["date"] >= final_val_start]

    lgb_model = train_lgb(final_train, final_val)
    my_xgb_model = train_my_xgb(final_train, final_val)
 
    print(">> Predicting portfolio")
    pred_df = prediction_frame(panel, as_of=args.as_of)
    if pred_df.empty:
        raise RuntimeError(f"No rows for as_of={args.as_of}. Check data.")
    pred_date = pred_df["date"].iloc[0]
    print(f"   as of {pred_date.date()}, scoring {len(pred_df)} stocks")
    
    pred_df = pred_df[pred_df['volume'] > 0] # remove the halted stock on the entry day
    lgb_pred = lgb_model.predict(pred_df[FEATURE_COLUMNS])
    my_xgb_pred = my_xgb_model.predict(pred_df[FEATURE_COLUMNS])
    pred_df = pred_df.assign(score_lgb=lgb_pred, score_my_xgb=my_xgb_pred)
    pred_df["score"] = (pred_df["score_lgb"].rank(pct=True) + pred_df["score_my_xgb"].rank(pct=True)) / 2.0
    scores = pred_df.set_index("stock_code")["score"]
    weights = build_portfolio(scores, top_k=args.top_k)
 
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"stock_code": weights.index, "weight": weights.values})
    out.to_csv(out_path, index=False)
    print(f">> Wrote {len(out)} names to {out_path}")
    print(f"   weight summary: min={out['weight'].min():.4f}  "
          f"max={out['weight'].max():.4f}  sum={out['weight'].sum():.4f}")
 
if __name__ == "__main__":
    main()
