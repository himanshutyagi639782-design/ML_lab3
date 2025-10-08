2 — Fake news classification (text) & model comparison

# fake_news_pipeline.py
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
)

# 1) Load dataset (assumes 'fake_or_real_news.csv' or similar)
# The dataset should have columns: 'text' and 'label' (label: 'FAKE'/'REAL' or 0/1)
df = pd.read_csv("fake_or_real_news.csv")
print(df.shape)
df = df.dropna(subset=["text", "label"])
X = df["text"]
y = df["label"].map(lambda v: 1 if str(v).lower() in ["fake", "1", "true"] else 0)  # convert to 1=fake,0=real

# 2) Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3) Basic TF-IDF + classifier pipelines
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1,2),   # unigrams + bigrams often help
    max_df=0.95,
    min_df=5
)

# Logistic Regression pipeline
pipe_lr = Pipeline([
    ("tfidf", tfidf),
    ("clf", LogisticRegression(max_iter=1000, solver="saga", penalty="l2", random_state=42))
])

# Decision Tree pipeline
pipe_dt = Pipeline([
    ("tfidf", tfidf),
    ("clf", DecisionTreeClassifier(random_state=42))
])

# SVM pipeline (LinearSVC; wrap in CalibratedClassifierCV to get probabilities)
pipe_svm = Pipeline([
    ("tfidf", tfidf),
    ("clf", CalibratedClassifierCV(LinearSVC(random_state=42), cv=3))  # calibrated for proba
])

# 4) Fit models (be mindful of runtime; for large data consider sampling or increasing min_df)
print("Training Logistic Regression...")
pipe_lr.fit(X_train, y_train)
print("Training Decision Tree...")
pipe_dt.fit(X_train, y_train)
print("Training SVM (may take longer)...")
pipe_svm.fit(X_train, y_train)

# 5) Evaluate helper
def eval_and_report(model, X_test, y_test, name="Model"):
    y_pred = model.predict(X_test)
    # predict_proba may not exist; use decision_function / calibrated clf
    y_proba = None
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        try:
            y_proba = model.decision_function(X_test)
        except Exception:
            y_proba = None

    print(f"\n=== {name} Evaluation ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    if y_proba is not None:
        try:
            print("ROC AUC:", roc_auc_score(y_test, y_proba))
        except Exception:
            pass
    print("\nClassification report:\n", classification_report(y_test, y_pred, zero_division=0))

eval_and_report(pipe_lr, X_test, y_test, "Logistic Regression")
eval_and_report(pipe_dt, X_test, y_test, "Decision Tree")
eval_and_report(pipe_svm, X_test, y_test, "SVM (Linear)")

# 6) Quick grid search example (for logistic regression)
param_grid_lr = {
    "tfidf__max_df": [0.9, 0.95],
    "tfidf__ngram_range": [(1,1), (1,2)],
    "clf__C": [0.1, 1, 10]
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
gs = GridSearchCV(pipe_lr, param_grid_lr, cv=cv, scoring="f1", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)
print("Best params for LR:", gs.best_params_)
eval_and_report(gs.best_estimator_, X_test, y_test, "Tuned Logistic Regression")
