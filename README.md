# Fraud Detection System using Machine Learning and Streamlit

## Overview

This project is an end-to-end Fraud Detection System built using Machine Learning and Streamlit.

The system analyzes financial transaction details and predicts whether a transaction is:

- Fraudulent
- Legitimate

The project includes:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Machine Learning model training
- Model evaluation
- Fraud probability prediction
- Interactive Streamlit web application

---

# Dataset

Dataset Source:

https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset

Dataset contains financial transaction records with features such as:

- Transaction type
- Transaction amount
- Sender balance
- Receiver balance
- Fraud labels

---

# Technologies Used

## Programming Language

- Python

## Libraries

- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn

---

# Machine Learning Workflow

## 1. Data Cleaning

- Checked missing values
- Checked duplicates
- Removed unnecessary identifier columns

## 2. Exploratory Data Analysis

Performed:

- Fraud distribution analysis
- Transaction type analysis
- Correlation heatmap
- Amount distribution analysis
- Fraud pattern analysis

## 3. Feature Engineering

Applied log transformation on transaction amount:

```python
np.log1p(amount)
```

This helped reduce skewness and improve model learning.

---

# Model Training

## Models Used

- Logistic Regression
- Random Forest Classifier

## Final Model

Random Forest Classifier was selected due to better fraud detection performance.

---

# Model Evaluation

Evaluation metrics used:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Special focus was given to:

- Recall
- F1-score

because fraud detection datasets are highly imbalanced.

---

# Fraud Detection Web App

The Streamlit application allows users to:

- Enter transaction details
- Predict fraud in real-time
- View fraud probability score

Features include:

- Interactive UI
- Fraud probability scoring
- Threshold-based fraud detection
- Real-time predictions

---

# Project Structure

```text
fraud_detection_project/
│
├── models/
│   └── fraud_model.pkl
│
├── notebooks/
│   └── analysis_model.ipynb
│
├── app/
|   └──app.py
├── requirements.txt
├── README.md
```

---

# Installation

Clone repository:

```bash
git clone <your-github-repo-link>
```

Move into project folder:

```bash
cd fraud_detection_project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Run Streamlit App

```bash
streamlit run app.py
```

---

# Sample Fraud Prediction Inputs

| Feature | Value |
|---|---|
| Step | 500 |
| Transaction Type | TRANSFER |
| Amount | 2500000 |
| Old Balance Origin | 2500000 |
| New Balance Origin | 0 |
| Old Balance Destination | 0 |
| New Balance Destination | 2500000 |
| Flagged Fraud | 1 |

---

# Key Learnings

- Handling imbalanced datasets
- Fraud detection using Machine Learning
- Feature engineering techniques
- Model evaluation for classification problems
- Streamlit application development
- Probability threshold tuning

---

# Future Improvements

- XGBoost implementation
- Hyperparameter tuning
- Real-time API integration
- Docker support
- Advanced fraud analytics dashboard

---

# Author

Aravind

Aspiring Data Analyst / Machine Learning Enthusiast
