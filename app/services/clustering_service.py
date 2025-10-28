import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import List, Dict
from ..utils.preprocessing import extract_features

class ClusteringService:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def cluster_students(self, surveys: List[Dict], n_clusters: int = None) -> Dict:
        """
        Cluster students based on their survey responses using K-Means
        """
        if len(surveys) < 2:
            return {
                'clusters': {'0': [s['student_id'] for s in surveys]},
                'cluster_info': {}
            }
        
        # Extract features
        student_ids = [s['student_id'] for s in surveys]
        features = np.array([extract_features(s['responses']) for s in surveys])
        
        # Normalize features
        features_normalized = self.scaler.fit_transform(features)
        
        # Determine optimal number of clusters if not provided
        if n_clusters is None:
            n_clusters = min(max(2, len(surveys) // 4), 10)
        
        n_clusters = min(n_clusters, len(surveys))
        
        # Perform K-Means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features_normalized)
        
        # Organize results
        clusters = {}
        for student_id, label in zip(student_ids, cluster_labels):
            label_str = str(label)
            if label_str not in clusters:
                clusters[label_str] = []
            clusters[label_str].append(student_id)
        
        # Calculate cluster characteristics
        cluster_info = {}
        for label in range(n_clusters):
            mask = cluster_labels == label
            cluster_features = features[mask]
            
            if len(cluster_features) > 0:
                cluster_info[str(label)] = {
                    'size': int(np.sum(mask)),
                    'avg_sleep_schedule': float(np.mean(cluster_features[:, 0])),
                    'avg_cleanliness': float(np.mean(cluster_features[:, 1])),
                    'avg_social': float(np.mean(cluster_features[:, 3])),
                    'smoking_percentage': float(np.mean(cluster_features[:, 4]) * 100),
                    'drinking_percentage': float(np.mean(cluster_features[:, 5]) * 100)
                }
        
        return {
            'clusters': clusters,
            'cluster_info': cluster_info
        }
