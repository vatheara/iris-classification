"""
MLflow Experiment Tracking Script
Trains multiple models and tracks parameters and metrics with MLflow
"""

import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


def train_and_log_model(model, model_name, params, X_train, X_test, y_train, y_test):
    """
    Train a model and log parameters and metrics to MLflow
    """
    with mlflow.start_run(run_name=model_name):
        # Log parameters
        mlflow.log_params(params)
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"\n{model_name} Results:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        
        return accuracy, precision, recall, f1


def main():
    # Set MLflow experiment
    mlflow.set_experiment("Iris Classification Models")
    
    # Load dataset
    print("Loading Iris dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Model 1: Logistic Regression
    print("\n" + "="*50)
    print("Training Logistic Regression...")
    print("="*50)
    lr_model = LogisticRegression(max_iter=200, random_state=42)
    lr_params = {
        "model_type": "Logistic Regression",
        "max_iter": 200,
        "random_state": 42,
        "solver": "lbfgs"
    }
    lr_metrics = train_and_log_model(
        lr_model, "Logistic Regression", lr_params, 
        X_train, X_test, y_train, y_test
    )
    
    # Model 2: SVM
    print("\n" + "="*50)
    print("Training SVM...")
    print("="*50)
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm_params = {
        "model_type": "SVM",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "random_state": 42
    }
    svm_metrics = train_and_log_model(
        svm_model, "SVM", svm_params,
        X_train, X_test, y_train, y_test
    )
    
    # Model 3: Random Forest
    print("\n" + "="*50)
    print("Training Random Forest...")
    print("="*50)
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_params = {
        "model_type": "Random Forest",
        "n_estimators": 100,
        "max_depth": 5,
        "random_state": 42
    }
    rf_metrics = train_and_log_model(
        rf_model, "Random Forest", rf_params,
        X_train, X_test, y_train, y_test
    )
    
    # Summary
    print("\n" + "="*50)
    print("EXPERIMENT TRACKING COMPLETE")
    print("="*50)
    print("\nAll experiments have been logged to MLflow.")
    print("To view results, run: mlflow ui")
    print("Then open http://localhost:5000 in your browser")
    
    # Find best model
    models = ["Logistic Regression", "SVM", "Random Forest"]
    f1_scores = [lr_metrics[3], svm_metrics[3], rf_metrics[3]]
    best_idx = np.argmax(f1_scores)
    
    print(f"\nBest Model: {models[best_idx]} (F1 Score: {f1_scores[best_idx]:.4f})")


if __name__ == "__main__":
    main()
