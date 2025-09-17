"""train.py

Train classification (converted) and regression (revenue) models for the Clickstream project.

Usage examples:
python train.py --data data/train.csv --out_dir artifacts --tune
python train.py --synthetic --n_samples 2000 --out_dir artifacts
"""
import argparse
from pathlib import Path
import json
from joblib import dump
from sklearn.model_selection import train_test_split

from src.features import feature_engineer, build_preprocessor
from src.models import get_default_classification_pipeline, get_default_regression_pipeline, get_randomized_search, evaluate_classification, evaluate_regression
from src.utils import generate_synthetic_clickstream, setup_logging, save_joblib, timestamp

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, default=None)
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--n_samples', type=int, default=3000)
    p.add_argument('--out_dir', type=str, default='artifacts')
    p.add_argument('--class_target', type=str, default='converted')
    p.add_argument('--reg_target', type=str, default='revenue')
    p.add_argument('--tune', action='store_true')
    p.add_argument('--use_xgb', action='store_true', help='Use XGBoost if installed')
    p.add_argument('--random_state', type=int, default=42)
    return p.parse_args()

def main():
    args = parse_args()
    setup_logging()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load or generate data
    if args.synthetic or args.data is None:
        print('Generating synthetic dataset...')
        df = generate_synthetic_clickstream(n_samples=args.n_samples, random_state=args.random_state)
        df.to_csv(out_dir / 'train_synthetic.csv', index=False)
    else:
        df = __import__('pandas').read_csv(args.data)

    # basic checks
    if args.class_target not in df.columns:
        raise KeyError(f"Classification target '{args.class_target}' not found in data columns: {df.columns.tolist()}")
    if args.reg_target not in df.columns:
        raise KeyError(f"Regression target '{args.reg_target}' not found in data columns: {df.columns.tolist()}")

    # feature engineering
    df = feature_engineer(df)
    feature_cols = ['visit_count','pages_viewed','avg_time_on_page','pages_per_visit','time_per_page','device_type','traffic_source','country']
    numeric_cols = ['visit_count','pages_viewed','avg_time_on_page','pages_per_visit','time_per_page']
    categorical_cols = ['device_type','traffic_source','country']

    X = df[feature_cols]
    y = df[args.class_target]

    # classification train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.random_state, stratify=y)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    clf_pipeline = get_default_classification_pipeline(preprocessor, use_xgboost=args.use_xgb, random_state=args.random_state)

    if args.tune:
        param_dist = {
            'clf__n_estimators': [100,200,400],
            'clf__max_depth': [None,6,12],
            'clf__min_samples_split': [2,5,10]
        }
        search = get_randomized_search(clf_pipeline, param_dist, n_iter=6, cv=3, random_state=args.random_state)
        search.fit(X_train, y_train)
        clf = search.best_estimator_
        clf_search = search.best_params_
    else:
        clf_pipeline.fit(X_train, y_train)
        clf = clf_pipeline
        clf_search = None

    # evaluate classification
    y_pred = clf.predict(X_test)
    try:
        y_proba = clf.predict_proba(X_test)
    except Exception:
        y_proba = None
    class_metrics = evaluate_classification(y_test, y_pred, y_proba)
    save_joblib(clf, out_dir / 'classifier.joblib')

    # regression on converted rows only
    df_conv = df[df[args.class_target] == 1].copy()
    reg_metrics = {}
    reg_search = None
    if len(df_conv) >= 50:
        Xr = df_conv[feature_cols]
        yr = df_conv[args.reg_target]
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=args.random_state)
        preprocessor_r = build_preprocessor(numeric_cols, categorical_cols)
        reg_pipeline = get_default_regression_pipeline(preprocessor_r, use_xgboost=args.use_xgb, random_state=args.random_state)
        if args.tune:
            param_dist_r = {
                'reg__n_estimators': [100,200],
                'reg__max_depth': [6,12,None]
            }
            search_r = get_randomized_search(reg_pipeline, param_dist_r, n_iter=4, cv=3, random_state=args.random_state)
            search_r.fit(Xr_train, yr_train)
            reg = search_r.best_estimator_
            reg_search = search_r.best_params_
        else:
            reg_pipeline.fit(Xr_train, yr_train)
            reg = reg_pipeline
        yr_pred = reg.predict(Xr_test)
        reg_metrics = evaluate_regression(yr_test, yr_pred)
        save_joblib(reg, out_dir / 'regressor.joblib')
    else:
        print('Not enough converted rows for regression; skipping regression training.')

    metadata = {
        'feature_columns': feature_cols,
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols,
        'classification_metrics': class_metrics,
        'classification_search': clf_search,
        'regression_metrics': reg_metrics,
        'regression_search': reg_search,
        'trained_at': timestamp()
    }
    with open(out_dir / 'metadata.json','w') as f:
        json.dump(metadata, f, indent=2)
    print('Training complete. Artifacts saved to:', out_dir)

if __name__ == '__main__':
    main()
