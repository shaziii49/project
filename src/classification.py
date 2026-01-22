"""
Classification Module - Random Forest
KDD Phase 4: Data Mining - Classification
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib

class ResumeClassifier:
    """Random Forest Classifier for Resume Classification"""
    
    def __init__(self, n_estimators=100):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        self.label_encoder = LabelEncoder()
    
    def prepare_data(self, df, category_column):
        """Encode labels"""
        y = self.label_encoder.fit_transform(df[category_column])
        print(f"Encoded {len(self.label_encoder.classes_)} classes")
        return y
    
    def split_data(self, X, y, test_size=0.2):
        """Train-test split"""
        return train_test_split(X, y, test_size=test_size, 
                                random_state=42, stratify=y)
    
    def train(self, X_train, y_train):
        """Train the classifier"""
        print("\nTraining Random Forest...")
        self.model.fit(X_train, y_train)
        print("✓ Training complete")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model"""
        y_pred = self.model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        print("\nClassification Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        
        cm = confusion_matrix(y_test, y_pred)
        
        return metrics, y_pred, cm
    
    def cross_validate(self, X, y, cv=5):
        """Cross-validation"""
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='f1_weighted')
        print(f"\n{cv}-Fold CV F1-Scores: {scores}")
        print(f"Mean: {scores.mean():.4f} (±{scores.std():.4f})")
        return scores
    
    def get_feature_importance(self, feature_names, top_n=20):
        """Get feature importance"""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        top_features = [(feature_names[i], importances[i]) for i in indices]
        return top_features
    
    def save(self, path):
        """Save model"""
        joblib.dump(self.model, path)
        joblib.dump(self.label_encoder, path.replace('.pkl', '_encoder.pkl'))
        print(f"✓ Model saved to {path}")