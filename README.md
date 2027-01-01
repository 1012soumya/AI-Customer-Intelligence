# AI Customer Intelligence — Churn Prediction

An interactive machine-learning portfolio project that predicts customer churn risk and provides practical retention suggestions.

## Features

- Upload a customer churn CSV dataset.
- Clean and prepare data, including conversion of `TotalCharges` where present.
- Train a Random Forest classifier with preprocessing performed inside a scikit-learn pipeline.
- Evaluate using accuracy, precision, recall, F1-score, ROC-AUC and a confusion matrix.
- Score customers by churn probability and group them into low, medium and high risk.
- Generate rule-based retention suggestions.
- Download customer-level predictions as CSV.
- Display model feature importance.

## Dataset

This app supports the IBM Telco Customer Churn dataset:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Upload the CSV file in the app sidebar. The target column must be named `Churn` and contain Yes/No values (or 1/0).

## Run locally

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `README.md` to a public GitHub repository.
2. Open https://share.streamlit.io/
3. Sign in with GitHub and create a new app.
4. Select your repository, branch, and `app.py` as the main file.
5. Deploy the app.
6. Upload the dataset through the deployed app.

## Important notes

- Model metrics depend on the dataset and the train/test split.
- Accuracy alone is not sufficient for an imbalanced churn dataset; review recall, precision, F1 and ROC-AUC together.
- Retention suggestions are rule-based examples, not verified business recommendations.
- This is a portfolio demonstration and should not be used as an automated production decision system.
- No API keys or private credentials are required.
