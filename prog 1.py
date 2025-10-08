1 — End-to-end supervised pipeline (Heart Disease classification)

# heart_pipeline.py
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

# 1) Load dataset (assumes heart.csv in working dir)
df = pd.read_csv("heart.csv")  # adapt filename/columns as needed
print("Shape:", df.shape)
print(df.head())

# 2) Quick data inspection
print(df.info())
print(df.isna().sum())

# Example: assume 'target' is the binary label (1 = disease, 0 = no disease)
TARGET = "target"

# 3) Split features into numeric and categorical (adjust names to your dataset)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.drop(TARGET).tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

print("Numeric cols:", numeric_cols)
print("Categorical cols:", cat_cols)

# 4) Train/test split (stratified to preserve class ratios)
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5) Preprocessing pipelines
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),   # robust to outliers
    ("scaler", StandardScaler())                     # many models need scaled features
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, cat_cols)
])

# 6) Baseline model: Logistic Regression
pipe_lr = Pipeline([
    ("preprocess", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

pipe_rf = Pipeline([
    ("preprocess", preprocessor),
    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
])

# 7) Train baseline models
pipe_lr.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)

# 8) Evaluate utilities
def evaluate_model(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    cm = confusion_matrix(y_test, y_pred)

    print("Accuracy:    ", acc)
    print("Precision:   ", prec)
    print("Recall:      ", rec)
    print("F1-score:    ", f1)
    if roc is not None:
        print("ROC AUC:     ", roc)
    print("Confusion matrix:\n", cm)
    print(classification_report(y_test, y_pred, zero_division=0))

print("\nLogistic Regression performance on test set:")
evaluate_model(pipe_lr, X_test, y_test)

print("\nRandom Forest performance on test set:")
evaluate_model(pipe_rf, X_test, y_test)

# 9) Hyperparameter tuning (example for Random Forest)
param_grid = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [None, 6, 10],
    "clf__min_samples_split": [2, 5]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_rf = GridSearchCV(pipe_rf, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1)
grid_rf.fit(X_train, y_train)
print("Best RF params:", grid_rf.best_params_)
print("Best RF CV ROC AUC:", grid_rf.best_score_)

# Final evaluation
best_rf = grid_rf.best_estimator_
print("\nBest Random Forest on test set:")
evaluate_model(best_rf, X_test, y_test)

# 10) Feature importance (if using tree-based model)
# We need feature names after preprocessing
# Build feature name list:
preproc = best_rf.named_steps["preprocess"]
# numeric feature names
num_feats = numeric_cols
# categorical onehot names
if cat_cols:
    # get encoder categories
    ohe = preproc.named_transformers_["cat"].named_steps["onehot"]
    cat_names = ohe.get_feature_names_out(cat_cols).tolist()
else:
    cat_names = []

feature_names = num_feats + cat_names

importances = best_rf.named_steps["clf"].feature_importances_
fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("\nTop feature importances:\n", fi.head(10))
