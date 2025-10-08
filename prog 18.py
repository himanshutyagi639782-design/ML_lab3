18. Employee Attrition Prediction

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Example synthetic employee dataset
data = pd.DataFrame({
    'Age': [25, 30, 45, 28, 40, 35, 50, 29],
    'Salary': [50000, 60000, 90000, 52000, 85000, 70000, 95000, 58000],
    'YearsAtCompany': [1, 5, 10, 2, 8, 6, 12, 3],
    'JobSatisfaction': [3, 2, 4, 3, 5, 4, 2, 3],
    'Attrition': [1, 0, 0, 1, 0, 0, 0, 1]  # 1 = leaving, 0 = staying
})

X = data.drop('Attrition', axis=1)
y = data['Attrition']

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

# Predictions
y_pred = rf.predict(X_test_scaled)

# Evaluation
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Interpretability: Feature Importance
import matplotlib.pyplot as plt

feat_imp = pd.DataFrame({'Feature': X.columns, 'Importance': rf.feature_importances_}).sort_values(by='Importance', ascending=False)
plt.barh(feat_imp['Feature'], feat_imp['Importance'], color='skyblue')
plt.title("Feature Importance for Attrition Prediction")
plt.show()
