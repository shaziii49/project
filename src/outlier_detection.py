"""
Outlier Detection Module - Isolation Forest
KDD Phase 4:  Data Mining - Anomaly Detection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

class ResumeOutlierDetector:
    """Isolation Forest for Anomaly Detection"""
    
    def __init__(self, contamination=0.1):
        self.model = IsolationForest(
            contamination=contamination,
            max_samples='auto',
            max_features=1.0,  # ← FIXED: was 1. 0
            n_estimators=100,
            random_state=42,
           
        )
        self.scaler = StandardScaler()
    
    def prepare_features(self, df):
        """Prepare numerical features for outlier detection"""
        print("Preparing features for outlier detection...")
        
        feature_cols = [
            'Experience (Years)',
            'Salary Expectation ($)',
            'Projects Count',
            'AI Score (0-100)'
        ]
        
        # Additional features if they exist
        if 'total_skills' in df.columns:
            feature_cols.append('total_skills')
        
        if 'projects_per_year' in df.columns:
            feature_cols.append('projects_per_year')
        
        available = [c for c in feature_cols if c in df.columns]
        X = df[available]. fillna(0)
        
        # Standardize
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"✓ Using {len(available)} features")
        return X_scaled, available
    
    def detect(self, X):
        """Detect outliers"""
        print(f"\nDetecting outliers (contamination={self.model.contamination})...")
        
        labels = self.model.fit_predict(X)
        scores = self.model.score_samples(X)
        
        n_outliers = (labels == -1).sum()
        n_inliers = (labels == 1).sum()
        
        print(f"✓ Detection complete")
        print(f"  Inliers: {n_inliers: ,} ({n_inliers/len(X)*100:.1f}%)")
        print(f"  Outliers: {n_outliers:,} ({n_outliers/len(X)*100:.1f}%)")
        
        return labels, scores
    
    def analyze_outliers(self, df, labels, scores, features, top_n=10):
        """Analyze top outliers"""
        print(f"\nAnalyzing top {top_n} outliers...")
        
        df_analysis = df. copy()
        df_analysis['outlier_label'] = labels
        df_analysis['anomaly_score'] = scores
        
        outliers = df_analysis[df_analysis['outlier_label'] == -1]
        outliers = outliers.nsmallest(top_n, 'anomaly_score')
        
        print("\nMost Anomalous Resumes:")
        print("="*70)
        
        for i, (idx, row) in enumerate(outliers.iterrows(), 1):
            print(f"\n{i}. Index:  {idx}")
            print(f"   Anomaly Score: {row['anomaly_score']:.4f}")
            for feat in features[: 5]: 
                if feat in row:
                    print(f"   {feat}: {row[feat]:.2f}")
        
        return outliers
    
    def visualize(self, X, labels, scores, save_path='outliers. png'):
        """Visualize outliers"""
        print("Visualizing outliers...")
        
        # PCA for 2D
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca. fit_transform(X)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Outliers vs Inliers
        colors = np.array(['red' if l == -1 else 'blue' for l in labels])
        axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        axes[0].set_xlabel('Principal Component 1', fontweight='bold')
        axes[0].set_ylabel('Principal Component 2', fontweight='bold')
        axes[0].set_title('Outlier Detection (Red=Outliers, Blue=Normal)', fontweight='bold', fontsize=12)
        axes[0].grid(alpha=0.3)
        
        # Plot 2: Anomaly scores
        scatter = axes[1].scatter(
            X_pca[:, 0], X_pca[:, 1],
            c=scores, cmap='RdYlGn_r', alpha=0.6, s=50, edgecolors='black', linewidth=0.5
        )
        axes[1].set_xlabel('Principal Component 1', fontweight='bold')
        axes[1].set_ylabel('Principal Component 2', fontweight='bold')
        axes[1].set_title('Anomaly Score Heatmap', fontweight='bold', fontsize=12)
        axes[1].grid(alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=axes[1])
        cbar.set_label('Anomaly Score', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Saved to {save_path}")
        
        return fig
    
    def save(self, path):
        """Save model"""
        joblib.dump(self, path)
        print(f"✓ Outlier detector saved to {path}")
    
    @staticmethod
    def load(path):
        """Load model"""
        return joblib.load(path)