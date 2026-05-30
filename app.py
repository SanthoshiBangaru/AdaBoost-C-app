# ==========================================================
# ADABOOST CLASSIFIER DASHBOARD
# Breast Cancer Wisconsin Dataset
# ==========================================================

import warnings
warnings.filterwarnings("ignore")

import os
import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AdaBoost Classifier Dashboard",
    page_icon="🎯",
    layout="wide"
)

# ==========================================================
# LOAD CSS
# ==========================================================

try:
    with open("style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )
except:
    pass

# ==========================================================
# LOAD DATASET
# ==========================================================

@st.cache_data
def load_data():

    os.makedirs("data", exist_ok=True)

    dataset_path = "data/breast_cancer.csv"

    if os.path.exists(dataset_path):
        return pd.read_csv(dataset_path)

    cancer = load_breast_cancer()

    df = pd.DataFrame(
        cancer.data,
        columns=cancer.feature_names
    )

    df["target"] = cancer.target

    df.to_csv(
        dataset_path,
        index=False
    )

    return df


df = load_data()

# ==========================================================
# TITLE
# ==========================================================

st.title("🎯 AdaBoost Classifier Dashboard")

st.markdown("""
### Breast Cancer Classification using AdaBoost

This dashboard includes:

- Exploratory Data Analysis
- Hyperparameter Tuning
- Cross Validation
- Confusion Matrix
- Classification Report
- Feature Importance
- Model Comparison
- Real-Time Prediction
""")

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("⚙ Model Settings")

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2,
    0.05
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# ==========================================================
# DATA OVERVIEW
# ==========================================================

st.header("📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Missing Values", df.isnull().sum().sum())
c4.metric("Duplicates", df.duplicated().sum())

st.dataframe(df.head())

with st.expander("Dataset Statistics"):
    st.dataframe(df.describe())

# ==========================================================
# TARGET DISTRIBUTION
# ==========================================================

st.header("📈 Target Distribution")

target_names = {
    0: "Malignant",
    1: "Benign"
}

target_df = df["target"].map(target_names)

fig = px.pie(
    names=target_df,
    title="Class Distribution"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================================
# CORRELATION MATRIX
# ==========================================================

st.header("🔥 Correlation Matrix")

fig, ax = plt.subplots(
    figsize=(12, 8)
)

sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)

# ==========================================================
# FEATURE SELECTION
# ==========================================================

X = df.drop(
    "target",
    axis=1
)

y = df["target"]

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

# ==========================================================
# HYPERPARAMETER TUNING
# ==========================================================

st.header("🎯 Hyperparameter Tuning")

run_tuning = st.checkbox(
    "Run Grid Search Optimization"
)

if run_tuning:

    param_grid = {
        "n_estimators": [50, 100, 150, 200],
        "learning_rate": [0.01, 0.1, 0.5, 1.0]
    }

    base_model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=2
        ),
        random_state=random_state
    )

    grid = GridSearchCV(
        base_model,
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    with st.spinner(
        "Finding Best Parameters..."
    ):

        grid.fit(
            X_train,
            y_train
        )

        model = grid.best_estimator_

        st.success(
            f"Best Parameters: {grid.best_params_}"
        )

else:

    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=2
        ),
        n_estimators=100,
        learning_rate=0.1,
        random_state=random_state
    )

    model.fit(
        X_train,
        y_train
    )

# ==========================================================
# PREDICTIONS
# ==========================================================

y_pred = model.predict(X_test)

# ==========================================================
# CROSS VALIDATION
# ==========================================================

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

# ==========================================================
# PERFORMANCE METRICS
# ==========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

st.header("📊 Model Performance")

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric(
    "Accuracy",
    round(accuracy, 4)
)

m2.metric(
    "Precision",
    round(precision, 4)
)

m3.metric(
    "Recall",
    round(recall, 4)
)

m4.metric(
    "F1 Score",
    round(f1, 4)
)

m5.metric(
    "CV Score",
    round(cv_scores.mean(), 4)
)

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

st.header("📌 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

st.header("📋 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

st.dataframe(
    pd.DataFrame(report).transpose()
)

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

st.header("🔥 Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig = px.bar(
    importance.head(15),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 15 Important Features"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================================
# MODEL COMPARISON
# ==========================================================

st.header("⚔️ Model Comparison")

models = {
    "AdaBoost": AdaBoostClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = []

for name, mdl in models.items():

    mdl.fit(
        X_train,
        y_train
    )

    pred = mdl.predict(
        X_test
    )

    score = accuracy_score(
        y_test,
        pred
    )

    results.append(
        [name, score]
    )

compare_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy"]
)

fig = px.bar(
    compare_df,
    x="Model",
    y="Accuracy",
    text="Accuracy",
    title="Classifier Comparison"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================================
# CUSTOM PREDICTION
# ==========================================================

st.header("🩺 Predict Cancer Type")

user_inputs = {}

cols = st.columns(3)

for i, feature in enumerate(X.columns):

    with cols[i % 3]:

        user_inputs[feature] = st.number_input(
            feature,
            value=float(
                X[feature].mean()
            )
        )

input_df = pd.DataFrame(
    [user_inputs]
)

if st.button(
    "Predict"
):

    prediction = model.predict(
        input_df
    )[0]

    probability = np.max(
        model.predict_proba(
            input_df
        )
    )

    if prediction == 1:

        st.success(
            f"✅ Benign Tumor\n\nConfidence: {probability:.2%}"
        )

    else:

        st.error(
            f"⚠ Malignant Tumor Detected\n\nConfidence: {probability:.2%}"
        )

# ==========================================================
# SAVE RESULTS
# ==========================================================

st.header("⬇ Save Results")

comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

os.makedirs(
    "data",
    exist_ok=True
)

output_file = (
    "data/adaboost_classifier_predictions.csv"
)

comparison.to_csv(
    output_file,
    index=False
)

st.success(
    f"Results saved to: {output_file}"
)

with open(
    output_file,
    "rb"
) as file:

    st.download_button(
        label="Download Predictions CSV",
        data=file,
        file_name="adaboost_classifier_predictions.csv",
        mime="text/csv"
    )

st.success(
    "Dashboard Loaded Successfully ✅"
)