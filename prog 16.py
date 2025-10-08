16. k-Fold Cross-Validation for Multiple Supervised Models

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Define models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='linear', random_state=42)
}

# Stratified k-fold
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Store cross-validation scores
cv_results = {}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
    cv_results[name] = scores
    print(f"{name} CV Accuracy: Mean={scores.mean():.3f}, Std={scores.std():.3f}")

# Visualize variation
plt.figure(figsize=(8,5))
plt.boxplot(cv_results.values(), labels=cv_results.keys())
plt.ylabel("Accuracy")
plt.title("k-Fold Cross-Validation Performance")
plt.show()
