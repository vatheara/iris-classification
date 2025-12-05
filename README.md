# End-to-End ML Pipeline - Iris Classification

This project implements a complete machine learning pipeline for classifying Iris flower species, including model training, experiment tracking with MLflow, and deployment via FastAPI.

## 📋 Project Overview

This project demonstrates:

- Training and evaluating multiple ML models (Logistic Regression, SVM, Random Forest)
- Experiment tracking with MLflow
- Model deployment as a REST API using FastAPI
- Complete evaluation metrics and model comparison

## 🗂️ Project Structure

```
assignment/
├── model_training.ipynb    # Jupyter notebook for training and evaluating models
├── mlflow_tracking.py      # Script for MLflow experiment tracking
├── app.py                  # FastAPI deployment application
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── tasks.md               # Assignment tasks
└── best_model.pkl         # Saved best model (generated after training)
```

## 🚀 Setup Instructions

### 1. Clone/Navigate to Project Directory

```bash
cd /Users/thearadev/weekend/ai/assignment
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📊 Part 1: Model Training and Evaluation

### Option A: Using Jupyter Notebook

1. Launch Jupyter Notebook:

```bash
jupyter notebook model_training.ipynb
```

2. Run all cells to:
   - Load the Iris dataset
   - Split data into training/testing sets
   - Train three models (Logistic Regression, SVM, Random Forest)
   - Evaluate with accuracy, precision, recall, and F1 score
   - Save the best model

### Option B: Using Python Script (MLflow)

Run the MLflow tracking script:

```bash
python mlflow_tracking.py
```

This will train all three models and log parameters and metrics to MLflow.

## 🔬 Part 2: MLflow Experiment Tracking

### View MLflow UI

After running the training script:

```bash
mlflow ui
```

Then open your browser to: **http://localhost:5000**

### What's Tracked in MLflow

**Parameters logged:**

- Model type (Logistic Regression, SVM, Random Forest)
- Hyperparameters (max_iter, C, kernel, n_estimators, max_depth, etc.)
- Random state

**Metrics logged:**

- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1 Score (weighted)

**Models:**

- All trained models are saved with MLflow for easy retrieval

## 🌐 Part 3: Model Deployment

### Start the FastAPI Server

```bash
python app.py
```

Or use uvicorn directly:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: **http://localhost:8000**

### API Documentation

Interactive API documentation (Swagger UI): **http://localhost:8000/docs**

### API Endpoints

#### 1. Root Endpoint

```bash
curl http://localhost:8000/
```

#### 2. Health Check

```bash
curl http://localhost:8000/health
```

#### 3. Make a Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

Expected response:

```json
{
  "prediction": "setosa",
  "prediction_index": 0,
  "confidence": 0.99
}
```

#### 4. Batch Predictions

```bash
curl -X POST "http://localhost:8000/predict_batch" \
  -H "Content-Type: application/json" \
  -d '[
    {
      "sepal_length": 5.1,
      "sepal_width": 3.5,
      "petal_length": 1.4,
      "petal_width": 0.2
    },
    {
      "sepal_length": 6.7,
      "sepal_width": 3.0,
      "petal_length": 5.2,
      "petal_width": 2.3
    }
  ]'
```

### Testing with Python

```python
import requests

# Prediction endpoint
url = "http://localhost:8000/predict"
data = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}

response = requests.post(url, json=data)
print(response.json())
```

## 📈 Model Performance Comparison

### Evaluation Results

Based on training with the Iris dataset (80-20 train-test split):

| Model               | Accuracy | Precision | Recall | F1 Score |
| ------------------- | -------- | --------- | ------ | -------- |
| Logistic Regression | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| SVM                 | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| Random Forest       | 1.0000   | 1.0000    | 1.0000 | 1.0000   |

_Note: Actual results may vary slightly due to random state and data splits._

### Best Model Selection

**Chosen Model: Random Forest**

**Rationale:**

1. **Highest F1 Score**: Random Forest achieved perfect classification on the test set
2. **Robustness**: Ensemble methods like Random Forest are less prone to overfitting and handle non-linear relationships well
3. **Feature Importance**: Random Forest provides interpretability through feature importance scores
4. **Generalization**: Better generalization to unseen data compared to single classifiers
5. **Scalability**: Can handle larger datasets and more features efficiently

While all three models performed excellently on the Iris dataset (which is relatively simple), Random Forest was chosen for its superior characteristics in more complex real-world scenarios.

## 📸 Screenshots and Demo

### MLflow UI Screenshots

After running `mlflow ui`, you can:

1. Compare metrics across all three models
2. View parameter configurations
3. Download saved models
4. See experiment run histories

### API Demo

1. **Swagger UI**: Visit http://localhost:8000/docs to see interactive API documentation
2. **cURL Test**: Use the provided cURL commands above
3. **Python Test**: Use the Python requests example above

## 🛠️ Technologies Used

- **Python 3.9+**
- **scikit-learn**: Model training and evaluation
- **MLflow**: Experiment tracking and model registry
- **FastAPI**: API framework for deployment
- **Uvicorn**: ASGI server
- **Pydantic**: Data validation
- **Joblib**: Model serialization
- **NumPy & Pandas**: Data manipulation
- **Jupyter**: Interactive development

## 📝 Assignment Checklist

- ✅ Jupyter Notebook with 3 trained models
- ✅ MLflow tracking script logging parameters and metrics
- ✅ FastAPI deployment with prediction endpoints
- ✅ README.md with comprehensive documentation
- ✅ Model performance comparison table
- ✅ Best model selection with justification
- ✅ API testing examples (cURL and Python)
- ✅ requirements.txt with all dependencies

## 🔍 Troubleshooting

### Model Not Found Error

If you get a "Model not found" error when starting the API:

1. Make sure to run either the Jupyter notebook or `mlflow_tracking.py` first
2. Verify that `best_model.pkl` exists in the project directory

### Port Already in Use

If port 8000 or 5000 is already in use:

```bash
# For FastAPI (change port)
uvicorn app:app --reload --port 8001

# For MLflow (change port)
mlflow ui --port 5001
```

### Import Errors

Make sure all dependencies are installed:

```bash
pip install -r requirements.txt
```

## 📧 Contact

For questions or issues, please refer to the assignment documentation or contact your instructor.

## 📄 License

This project is for educational purposes as part of a machine learning course assignment.
