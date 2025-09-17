"""src/models.py

Model training, hyperparameter search, evaluation utilities.
Supports scikit-learn RandomForest and optional XGBoost if installed.
"""
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
try:
    import xgboost as xgb  # optional
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

def evaluate_classification(y_true, y_pred, y_proba=None):
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_proba[:, 1]))
        except Exception:
            metrics['roc_auc'] = None
    return metrics

def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        'mse': float(mse),
        'rmse': float(np.sqrt(mse)),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred))
    }

def get_default_classification_pipeline(preprocessor, use_xgboost=False, random_state=42):
    """Return a Pipeline for classification. If use_xgboost is True and xgboost is available, use it."""
    if use_xgboost and XGBOOST_AVAILABLE:
        clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=1)
    else:
        clf = RandomForestClassifier(random_state=random_state, n_jobs=-1)
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', clf)
    ])
    return pipeline

def get_default_regression_pipeline(preprocessor, use_xgboost=False, random_state=42):
    if use_xgboost and XGBOOST_AVAILABLE:
        reg = xgb.XGBRegressor(random_state=random_state, n_jobs=1)
    else:
        reg = RandomForestRegressor(random_state=random_state, n_jobs=-1)
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('reg', reg)
    ])
    return pipeline

def get_randomized_search(pipeline, param_dist, n_iter=6, cv=3, random_state=42):
    return RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=n_iter, cv=cv, n_jobs=-1, random_state=random_state, verbose=1)
