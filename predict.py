"""predict.py

Load saved classifier and regressor and run predictions on new data.

Usage:
python predict.py --model artifacts/classifier.joblib --regressor artifacts/regressor.joblib --input data/test.csv --out predictions.csv
"""
import argparse
import pandas as pd
from joblib import load
from src.features import feature_engineer
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, required=True)
    p.add_argument('--regressor', type=str, default=None)
    p.add_argument('--input', type=str, required=True)
    p.add_argument('--out', type=str, default='predictions.csv')
    return p.parse_args()

def main():
    args = parse_args()
    clf = load(args.model)
    reg = load(args.regressor) if args.regressor else None
    df = pd.read_csv(args.input)
    df = feature_engineer(df)
    feature_cols = ['visit_count','pages_viewed','avg_time_on_page','pages_per_visit','time_per_page','device_type','traffic_source','country']
    X = df[feature_cols]
    preds = clf.predict(X)
    df['pred_converted'] = preds
    try:
        proba = clf.predict_proba(X)[:,1]
        df['pred_proba'] = proba
    except Exception:
        df['pred_proba'] = None
    if reg is not None:
        mask = df['pred_converted'] == 1
        if mask.any():
            df.loc[mask, 'pred_revenue'] = reg.predict(df.loc[mask, feature_cols])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print('Predictions written to', args.out)

if __name__ == '__main__':
    main()
