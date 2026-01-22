# """
# Clustering Module - K-Means
# KDD Phase 4: Data Mining - Clustering
# """

# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.cluster import KMeans
# from sklearn.decomposition import PCA
# from sklearn.metrics import silhouette_score, davies_bouldin_score
# import joblib

# class CandidateClusterer:
#     """K-Means Clustering for Candidate Segmentation"""
    
#     def __init__(self, n_clusters=5):
#         self.n_clusters = n_clusters
#         self.model = KMeans(
#             n_clusters=n_clusters,
#             init='k-means++',
#             n_init=10,
#             max_iter=300,
#             random_state=42,
#             n_jobs=-1
#         )
#         self.pca = PCA(n_components=2, random_state=42)
    
#     def find_optimal_k(self, X, k_range=range(2, 11)):
#         """Elbow method to find optimal K"""
#         print("Finding optimal K...")
        
#         inertias = []
#         silhouettes = []
        
#         for k in k_range:
#             kmeans = KMeans(n_clusters=k, random_state=42, n_jobs=-1)
#             kmeans.fit(X)
#             inertias.append(kmeans.inertia_)
            
#             if k > 1:
#                 sil = silhouette_score(X, kmeans.labels_)
#                 silhouettes.append(sil)
        
#         # Plot
#         fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
#         axes[0].plot(k_range, inertias, 'bo-')
#         axes[0].set_xlabel('Number of Clusters (K)')
#         axes[0].set_ylabel('Inertia (WCSS)')
#         axes[0].set_title('Elbow Method')
#         axes[0].grid(True)
        
#         axes[1].plot(list(k_range)[1:], silhouettes, 'ro-')
#         axes[1].set_xlabel('Number of Clusters (K)')
#         axes[1].set_ylabel('Silhouette Score')
#         axes[1].set_title('Silhouette Analysis')
#         axes[1].grid(True)
        
#         plt.tight_layout()
        
#         optimal_k = list(k_range)[1:][np.argmax(silhouettes)]
#         print(f"Recommended K: {optimal_k}")
        
#         return optimal_k, fig
    
#     def fit_predict(self, X):
#         """Fit K-Means and predict clusters"""
#         print(f"\nClustering with K={self.n_clusters}...")
        
#         # Convert sparse matrix if needed
#         X_dense = X.toarray() if hasattr(X, 'toarray') else X
        
#         # Fit
#         labels = self.model.fit_predict(X_dense)
        
#         # Metrics
#         silhouette = silhouette_score(X_dense, labels)
#         davies_bouldin = davies_bouldin_score(X_dense, labels)
        
#         print(f"✓ Clustering complete")
#         print(f"  Silhouette Score: {silhouette:.4f}")
#         print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
        
#         # PCA for visualization
#         X_pca = self.pca.fit_transform(X_dense)
        
#         # Cluster sizes
#         unique, counts = np.unique(labels, return_counts=True)
#         print(f"\nCluster Distribution:")
#         for cluster_id, count in zip(unique, counts):
#             print(f"  Cluster {cluster_id}: {count:,} ({count/len(labels)*100:.1f}%)")
        
#         return labels, X_pca, silhouette
    
#     def visualize(self, X_pca, labels, save_path='clustering_viz.png'):
#         """Visualize clusters in 2D"""
#         plt.figure(figsize=(12, 8))
        
#         scatter = plt.scatter(
#             X_pca[:, 0], X_pca[:, 1],
#             c=labels, cmap='viridis',
#             s=50, alpha=0.6, edgecolors='black', linewidth=0.5
#         )
        
#         # Plot centroids in PCA space
#         centroids_pca = self.pca.transform(self.model.cluster_centers_)
#         plt.scatter(
#             centroids_pca[:, 0], centroids_pca[:, 1],
#             c='red', s=300, alpha=0.8,
#             marker='*', edgecolors='black', linewidth=2,
#             label='Centroids'
#         )
        
#         plt.xlabel('Principal Component 1', fontweight='bold')
#         plt.ylabel('Principal Component 2', fontweight='bold')
#         plt.title('K-Means Clustering Visualization', fontweight='bold', fontsize=14)
#         plt.colorbar(scatter, label='Cluster')
#         plt.legend()
#         plt.grid(alpha=0.3)
#         plt.tight_layout()
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
#         return plt.gcf()
    
#     def save(self, path):
#         """Save model"""
#         joblib.dump(self.model, path)
#         print(f"✓ Clustering model saved to {path}")

























"""
Clustering Module - K-Means
KDD Phase 4: Data Mining - Clustering
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
import joblib

class CandidateClusterer: 
    """K-Means Clustering for Candidate Segmentation"""
    
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.model = KMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=10,
            max_iter=300,
            random_state=42
            # n_jobs=-1  ← REMOVED (not supported in older sklearn versions)
        )
        self.pca = PCA(n_components=2, random_state=42)
    
    def find_optimal_k(self, X, k_range=range(2, 11)):
        """Elbow method to find optimal K"""
        print("Finding optimal K...")
        
        inertias = []
        silhouettes = []
        
        for k in k_range: 
            kmeans = KMeans(n_clusters=k, random_state=42)  # ← Removed n_jobs
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
            
            if k > 1:
                sil = silhouette_score(X, kmeans.labels_)
                silhouettes.append(sil)
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(k_range, inertias, 'bo-')
        axes[0].set_xlabel('Number of Clusters (K)')
        axes[0].set_ylabel('Inertia (WCSS)')
        axes[0].set_title('Elbow Method')
        axes[0].grid(True)
        
        axes[1].plot(list(k_range), silhouettes, 'ro-')
        axes[1].set_xlabel('Number of Clusters (K)')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Analysis')
        axes[1].grid(True)
        
        plt.tight_layout()
        
        optimal_k = list(k_range)[1: ][np.argmax(silhouettes)]
        print(f"Recommended K: {optimal_k}")
        
        return optimal_k, fig
    
    def fit_predict(self, X):
        """Fit K-Means and predict clusters"""
        print(f"\nClustering with K={self.n_clusters}...")
        
        # Convert sparse matrix if needed
        X_dense = X.toarray() if hasattr(X, 'toarray') else X
        
        # Fit
        labels = self.model.fit_predict(X_dense)
        
        # Metrics
        silhouette = silhouette_score(X_dense, labels)
        davies_bouldin = davies_bouldin_score(X_dense, labels)
        
        print(f"✓ Clustering complete")
        print(f"  Silhouette Score: {silhouette:.4f}")
        print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
        
        # PCA for visualization
        X_pca = self.pca.fit_transform(X_dense)
        
        # Cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        print(f"\nCluster Distribution:")
        for cluster_id, count in zip(unique, counts):
            print(f"  Cluster {cluster_id}:  {count: ,} ({count/len(labels)*100:.1f}%)")
        
        return labels, X_pca, silhouette
    
    def visualize(self, X_pca, labels, save_path='clustering_viz.png'):
        """Visualize clusters in 2D"""
        plt.figure(figsize=(12, 8))
        
        scatter = plt.scatter(
            X_pca[:, 0], X_pca[:, 1],
            c=labels, cmap='viridis',
            s=50, alpha=0.6, edgecolors='black', linewidth=0.5
        )
        
        # Plot centroids in PCA space
        centroids_pca = self.pca.transform(self.model.cluster_centers_)
        plt.scatter(
            centroids_pca[:, 0], centroids_pca[:, 1],
            c='red', s=300, alpha=0.8,
            marker='*', edgecolors='black', linewidth=2,
            label='Centroids'
        )
        
        plt.xlabel('Principal Component 1', fontweight='bold')
        plt.ylabel('Principal Component 2', fontweight='bold')
        plt.title('K-Means Clustering Visualization', fontweight='bold', fontsize=14)
        plt.colorbar(scatter, label='Cluster')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def save(self, path):
        """Save model"""
        joblib.dump(self.model, path)
        print(f"✓ Clustering model saved to {path}")