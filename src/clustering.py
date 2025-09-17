"""src/clustering.py

Optional unsupervised segmentation using KMeans.
"""
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def run_kmeans(X, n_clusters=4, random_state=42):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = km.fit_predict(Xs)
    return labels, km, scaler
