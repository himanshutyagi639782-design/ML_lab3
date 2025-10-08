13. Multi-Class Classification with One-vs-One and One-vs-Rest SVM

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# One-vs-Rest (OvR)
svm_ovr = SVC(decision_function_shape='ovr', kernel='linear', random_state=42)
svm_ovr.fit(X_train_scaled, y_train)
y_pred_ovr = svm_ovr.predict(X_test_scaled)
print("OvR Accuracy:", accuracy_score(y_test, y_pred_ovr))

# Confusion matrix OvR
cm_ovr = confusion_matrix(y_test, y_pred_ovr)
ConfusionMatrixDisplay(cm_ovr, display_labels=iris.target_names).plot()
plt.title("One-vs-Rest SVM Confusion Matrix")
plt.show()

# One-vs-One (OvO)
svm_ovo = SVC(decision_function_shape='ovo', kernel='linear', random_state=42)
svm_ovo.fit(X_train_scaled, y_train)
y_pred_ovo = svm_ovo.predict(X_test_scaled)
print("OvO Accuracy:", accuracy_score(y_test, y_pred_ovo))

# Confusion matrix OvO
cm_ovo = confusion_matrix(y_test, y_pred_ovo)
ConfusionMatrixDisplay(cm_ovo, display_labels=iris.target_names).plot()
plt.title("One-vs-One SVM Confusion Matrix")
plt.show()
