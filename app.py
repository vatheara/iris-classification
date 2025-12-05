"""
FastAPI Model Deployment
Serves predictions from the trained Iris classification model
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import joblib
import numpy as np
from pathlib import Path

# Initialize FastAPI app
app = FastAPI(
    title="Iris Classification API",
    description="API for predicting Iris flower species using a trained ML model",
    version="1.0.0"
)

# Load the model
MODEL_PATH = "best_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    print(f"Warning: Model file '{MODEL_PATH}' not found. Please train and save a model first.")
    model = None

# Class names for Iris dataset
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


class IrisFeatures(BaseModel):
    """Input features for Iris prediction"""
    sepal_length: float = Field(..., description="Sepal length in cm", example=5.1)
    sepal_width: float = Field(..., description="Sepal width in cm", example=3.5)
    petal_length: float = Field(..., description="Petal length in cm", example=1.4)
    petal_width: float = Field(..., description="Petal width in cm", example=0.2)


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    prediction: str = Field(..., description="Predicted Iris species")
    prediction_index: int = Field(..., description="Predicted class index")
    confidence: float = Field(..., description="Prediction confidence score")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to Iris Classification API",
        "status": "active",
        "model_loaded": model is not None,
        "endpoints": {
            "docs": "/docs",
            "predict": "/predict",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(features: IrisFeatures):
    """
    Make a prediction for Iris species based on input features
    
    Args:
        features: IrisFeatures object containing sepal and petal measurements
    
    Returns:
        PredictionResponse with predicted species and confidence
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train and save a model first."
        )
    
    try:
        # Prepare input data
        input_data = np.array([[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]])
        
        # Make prediction
        prediction_idx = int(model.predict(input_data)[0])
        prediction_name = CLASS_NAMES[prediction_idx]
        
        # Get confidence (probability) if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(input_data)[0]
            confidence = float(probabilities[prediction_idx])
        else:
            # For models without probability estimates
            confidence = 1.0
        
        return PredictionResponse(
            prediction=prediction_name,
            prediction_index=prediction_idx,
            confidence=confidence
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/predict_batch")
async def predict_batch(features_list: List[IrisFeatures]):
    """
    Make predictions for multiple samples
    
    Args:
        features_list: List of IrisFeatures objects
    
    Returns:
        List of predictions
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train and save a model first."
        )
    
    try:
        predictions = []
        
        for features in features_list:
            input_data = np.array([[
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width
            ]])
            
            prediction_idx = int(model.predict(input_data)[0])
            prediction_name = CLASS_NAMES[prediction_idx]
            
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(input_data)[0]
                confidence = float(probabilities[prediction_idx])
            else:
                confidence = 1.0
            
            predictions.append({
                "prediction": prediction_name,
                "prediction_index": prediction_idx,
                "confidence": confidence
            })
        
        return {"predictions": predictions, "count": len(predictions)}
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
