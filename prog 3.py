3. Ridge and Lasso Regression on a Multicollinear Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Set seed for reproducibility
np.random.seed(42)

# Generate features
n_samples = 100
X1 = np.random.randn(n_samples)
X2 = X1 + np.random.randn(n_samples) * 0.1  # highly correlated with X1
X3 = np.random.randn(n_samples)
X = np.column_stack([X1, X2, X3])

# Target variable
y = 3*X1 + 2*X2 + 1.5*X3 + np.random.randn(n_samples) * 0.5

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (important for regularization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

Step 2: Train Ridge and Lasso Regression

# Ridge regression
ridge = Ridge(alpha=1.0)  # alpha = regularization strength
ridge.fit(X_train_scaled, y_train)

# Lasso regression
lasso = Lasso(alpha=0.1)  # alpha = regularization strength
lasso.fit(X_train_scaled, y_train)

print("Ridge coefficients:", ridge.coef_)
print("Lasso coefficients:", lasso.coef_)

Step 3: Analyze effect of regularization via coefficient plots

coef_df = pd.DataFrame({
    "Feature": ["X1", "X2", "X3"],
    "Ridge": ridge.coef_,
    "Lasso": lasso.coef_
})

coef_df.set_index("Feature").plot(kind="bar", figsize=(8,5))
plt.title("Effect of Regularization on Coefficients")
plt.ylabel("Coefficient Value")
plt.show()Step 3: Analyze effect of regularization via coefficient plots
coef_df = pd.DataFrame({
    "Feature": ["X1", "X2", "X3"],
    "Ridge": ridge.coef_,
    "Lasso": lasso.coef_
})

coef_df.set_index("Feature").plot(kind="bar", figsize=(8,5))
plt.title("Effect of Regularization on Coefficients")
plt.ylabel("Coefficient Value")
plt.show()