9. Compare Bagging vs Boosting with Multiple Base Learners

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Create synthetic dataset
X, y = make_classification(n_samples=500, n_features=10, n_informative=6, n_redundant=2,
                           random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features for KNN and Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Base learners
base_learners = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

# Evaluate Bagging and AdaBoost for each base learner
for name, base in base_learners.items():
    print(f"\n--- Base Learner: {name} ---")
    
    # Bagging
    bag = BaggingClassifier(base_estimator=base, n_estimators=50, random_state=42)
    if name in ["KNN", "Logistic Regression"]:
        bag.fit(X_train_scaled, y_train)
        y_pred_bag = bag.predict(X_test_scaled)
    else:
        bag.fit(X_train, y_train)
        y_pred_bag = bag.predict(X_test)
    print("Bagging Accuracy:", accuracy_score(y_test, y_pred_bag))
    
    # Boosting (AdaBoost)
    if name == "Decision Tree":
        ada = AdaBoostClassifier(base_estimator=base, n_estimators=50, learning_rate=1.0, random_state=42)
        ada.fit(X_train, y_train)
        y_pred_ada = ada.predict(X_test)
        print("AdaBoost Accuracy:", accuracy_score(y_test, y_pred_ada))
    else:
        print("AdaBoost not typically used with KNN or Logistic Regression base learners (only trees)")

