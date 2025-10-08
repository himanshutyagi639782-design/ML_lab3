11. Stacking Classifier with Logistic Regression as Meta-Learner

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1) Create dataset
X, y = make_classification(n_samples=500, n_features=10, n_informative=6,
                           n_redundant=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2) Scale features for LR and KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3) Base learners
base_learners = [
    ('dt', DecisionTreeClassifier(max_depth=3, random_state=42)),
    ('knn', KNeighborsClassifier()),
    ('lr', LogisticRegression(max_iter=1000, random_state=42))
]

# 4) Stacking classifier with Logistic Regression as meta-learner
stack = StackingClassifier(
    estimators=base_learners,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5
)
stack.fit(X_train_scaled, y_train)
y_pred_stack = stack.predict(X_test_scaled)
print("Stacking Classifier Accuracy:", accuracy_score(y_test, y_pred_stack))

# 5) Compare with Bagging (Decision Tree)
bag = BaggingClassifier(DecisionTreeClassifier(max_depth=3, random_state=42), n_estimators=50, random_state=42)
bag.fit(X_train_scaled, y_train)
y_pred_bag = bag.predict(X_test_scaled)
print("Bagging Accuracy:", accuracy_score(y_test, y_pred_bag))

# 6) Compare with AdaBoost (Decision Tree)
ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, random_state=42),
                         n_estimators=50, learning_rate=1.0, random_state=42)
ada.fit(X_train_scaled, y_train)
y_pred_ada = ada.predict(X_test_scaled)
print("AdaBoost Accuracy:", accuracy_score(y_test, y_pred_ada))
