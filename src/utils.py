"""src/utils.py

Utilities: synthetic data generation, persistence, logging helpers.
"""
import numpy as np
import pandas as pd
from datetime import datetime
import logging
from joblib import dump

def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format='%(asctime)s — %(levelname)s — %(message)s')

def generate_synthetic_clickstream(n_samples=3000, random_state=42):
    rng = np.random.RandomState(random_state)
    users = [f'U{100000+i}' for i in range(n_samples)]
    session_ids = [f'S{200000+i}' for i in range(n_samples)]
    visit_count = rng.poisson(2, size=n_samples) + 1
    pages_viewed = np.clip((rng.poisson(5, size=n_samples) + 1) * (visit_count // 1), 1, None)
    avg_time_on_page = np.round(rng.exponential(scale=30, size=n_samples), 2)
    device_type = rng.choice(['mobile', 'desktop', 'tablet'], size=n_samples, p=[0.6,0.3,0.1])
    traffic_source = rng.choice(['organic', 'paid', 'referral', 'email'], size=n_samples, p=[0.5,0.2,0.2,0.1])
    country = rng.choice(['IN','US','GB','DE','FR','BR','AU'], size=n_samples, p=[0.4,0.2,0.1,0.05,0.05,0.1,0.1])
    base_prob = 0.02 + (pages_viewed / (pages_viewed.max()+1)) * 0.25 + (avg_time_on_page / (avg_time_on_page.max()+1)) * 0.25
    base_prob += np.where(device_type == 'desktop', 0.05, 0.0)
    base_prob += np.where(traffic_source == 'email', 0.05, 0.0)
    base_prob = np.clip(base_prob, 0, 0.9)
    converted = (rng.rand(n_samples) < base_prob).astype(int)
    revenue = np.round(converted * (rng.exponential(scale=50, size=n_samples) + pages_viewed*2), 2)
    df = pd.DataFrame({
        'user_id': users,
        'session_id': session_ids,
        'visit_count': visit_count,
        'pages_viewed': pages_viewed,
        'avg_time_on_page': avg_time_on_page,
        'device_type': device_type,
        'traffic_source': traffic_source,
        'country': country,
        'converted': converted,
        'revenue': revenue
    })
    # introduce small missingness
    for col in ['avg_time_on_page', 'device_type', 'traffic_source']:
        mask = rng.rand(n_samples) < 0.02
        df.loc[mask, col] = np.nan
    return df

def save_joblib(obj, path):
    dump(obj, path)

def timestamp():
    return datetime.utcnow().isoformat() + 'Z'
