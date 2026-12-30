import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

st.set_page_config(
    page_title="AI Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Customer Intelligence")
st.markdown(
    "An end-to-end machine-learning application for predicting customer churn "
    "and identifying customers who may need retention attention."
)

st.sidebar.header("Project controls")
uploaded_file = st.sidebar.file_uploader(
    "Upload your Telco churn CSV",
    type=["csv"],
    help="Use the IBM Telco Customer Churn dataset. The target column should be named Churn."
)

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

def prepare_data(raw_df):
    data = raw_df.copy()
    data.columns = data.columns.str.strip()

    if "Churn" not in data.columns:
        raise ValueError("The dataset must contain a 'Churn' target column.")

    # Convert TotalCharges in the IBM Telco dataset from text to numeric.
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    data = data.drop_duplicates()
    data = data.dropna(subset=["Churn"])

    # Remove identifiers from model features.
    identifier_columns = [
        col for col in data.columns
        if col.lower() in ["customerid", "customer_id", "id"]
    ]
    data = data.drop(columns=identifier_columns, errors="ignore")

    target = data["Churn"].astype(str).str.strip().str.lower()
    target = target.map({"yes": 1, "no": 0, "1": 1, "0": 0})
    valid = target.notna()
    data = data.loc[valid].copy()
    y = target.loc[valid].astype(int)
    X = data.drop(columns=["Churn"])

    # Remove columns that contain no usable values.
    X = X.dropna(axis=1, how="all")
    return X, y, data

def build_pipeline(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

def retention_recommendation(row):
    suggestions = []
    contract = str(row.get("Contract", "")).lower()
    tenure = pd.to_numeric(row.get("tenure", np.nan), errors="coerce")
    monthly = pd.to_numeric(row.get("MonthlyCharges", np.nan), errors="coerce")
    support = str(row.get("TechSupport", "")).lower()
    internet = str(row.get("InternetService", "")).lower()
    payment = str(row.get("PaymentMethod", "")).lower()

    if "month-to-month" in contract:
        suggestions.append("Offer a suitable long-term contract incentive.")
    if pd.notna(tenure) and tenure < 12:
        suggestions.append("Provide an onboarding check-in and early-tenure support.")
    if "no" in support and internet not in ["", "no", "nan"]:
        suggestions.append("Offer a technical-support plan or proactive service check.")
    if pd.notna(monthly) and monthly >= 80:
        suggestions.append("Review plan value and offer a relevant bundle or loyalty benefit.")
    if "electronic check" in payment:
        suggestions.append("Offer convenient automatic payment options.")
    if not suggestions:
        suggestions.append("Use a personalised satisfaction check-in and review recent service interactions.")
    return " ".join(suggestions)

if uploaded_file is None:
    st.info("Upload your customer churn CSV using the sidebar to begin.")
    st.markdown("### Expected dataset")
    st.write("The IBM Telco Customer Churn dataset is supported. It typically includes customer demographics, services, contract details, charges, and a `Churn` column.")
    st.markdown("[Get the dataset from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)")
    st.stop()

try:
    raw = load_data(uploaded_file)
    X, y, cleaned = prepare_data(raw)
except Exception as exc:
    st.error(f"Could not prepare the uploaded dataset: {exc}")
    st.stop()

if y.nunique() < 2:
    st.error("The Churn column must contain both churn classes (Yes and No).")
    st.stop()

st.subheader("1. Dataset overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Customer records", f"{len(cleaned):,}")
m2.metric("Input features", f"{X.shape[1]:,}")
m3.metric("Churned customers", f"{int(y.sum()):,}")
m4.metric("Churn rate", f"{y.mean() * 100:.1f}%")

with st.expander("Preview cleaned data"):
    st.dataframe(cleaned.head(20), use_container_width=True)

st.subheader("2. Train and evaluate the model")
test_size = st.sidebar.slider("Test set size (%)", 15, 35, 20) / 100
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

pipeline = build_pipeline(X_train)
with st.spinner("Training the churn prediction model..."):
    pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy", f"{accuracy:.3f}")
c2.metric("Precision", f"{precision:.3f}")
c3.metric("Recall", f"{recall:.3f}")
c4.metric("F1-score", f"{f1:.3f}")
c5.metric("ROC-AUC", f"{auc:.3f}")

st.caption("Metrics are calculated on a held-out test set. Results depend on the uploaded data and should not be treated as guaranteed business outcomes.")

left, right = st.columns(2)
with left:
    st.markdown("**Confusion matrix**")
    cm = confusion_matrix(y_test, predictions)
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1], labels=["No churn", "Churn"])
    ax.set_yticks([0, 1], labels=["No churn", "Churn"])
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.markdown("**Classification report**")
    report = classification_report(
        y_test, predictions,
        target_names=["No churn", "Churn"],
        output_dict=True,
        zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

st.subheader("3. Customer churn risk predictions")
results = X_test.copy()
results["Actual_Churn"] = y_test.map({0: "No", 1: "Yes"}).values
results["Predicted_Churn"] = pd.Series(predictions, index=X_test.index).map({0: "No", 1: "Yes"})
results["Churn_Probability"] = probabilities
results["Risk_Level"] = pd.cut(
    probabilities,
    bins=[-0.001, 0.35, 0.65, 1.001],
    labels=["Low", "Medium", "High"]
).astype(str)

original_rows = cleaned.loc[X_test.index]
results["Retention_Recommendation"] = original_rows.apply(retention_recommendation, axis=1)
results = results.sort_values("Churn_Probability", ascending=False)

high_risk = int((results["Risk_Level"] == "High").sum())
medium_risk = int((results["Risk_Level"] == "Medium").sum())
low_risk = int((results["Risk_Level"] == "Low").sum())

r1, r2, r3 = st.columns(3)
r1.metric("High-risk customers", high_risk)
r2.metric("Medium-risk customers", medium_risk)
r3.metric("Low-risk customers", low_risk)

st.dataframe(results.head(100), use_container_width=True)

csv = results.to_csv(index=True).encode("utf-8")
st.download_button(
    "⬇️ Download customer predictions (CSV)",
    data=csv,
    file_name="customer_churn_predictions.csv",
    mime="text/csv"
)

st.subheader("4. Model interpretation")
try:
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1])
    ax.set_xlabel("Random Forest feature importance")
    ax.set_title("Top 15 model features")
    st.pyplot(fig)
    plt.close(fig)
except Exception:
    st.warning("Feature importance could not be displayed for this dataset.")

st.markdown("---")
st.caption("Built with Python, Streamlit, pandas and scikit-learn. This is a portfolio demonstration, not a production decision system.")
