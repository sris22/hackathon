# ml-service/app/models/ml_model.py

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

class RoommateCompatibilityModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.kmeans = None

    def fit(self, X, n_clusters):
        X_scaled = self.scaler.fit_transform(X)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.kmeans.fit(X_scaled)
        return self.kmeans

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        if self.kmeans:
            return self.kmeans.predict(X_scaled)
        else:
            raise ValueError("Model not fit yet")
