"""
Train and save the best model for deployment
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train the best model (Logistic Regression based on MLflow results)
print("Training Logistic Regression (Best Model)...")
best_model = LogisticRegression(max_iter=200, random_state=42)
best_model.fit(X_train, y_train)

# Save the model
joblib.dump(best_model, 'best_model.pkl')
print("✓ Best model saved as 'best_model.pkl'")

# Test it
from sklearn.metrics import accuracy_score, f1_score
y_pred = best_model.predict(X_test)
print(f"\nModel Performance:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"  F1 Score: {f1_score(y_test, y_pred, average='weighted'):.4f}")
