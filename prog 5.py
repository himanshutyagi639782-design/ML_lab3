5. Feature Selection: Backward Elimination vs Lasso Regression

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import train_test_split
import statsmodels.api as sm

# Load dataset
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Add constant for intercept
X_train_sm = sm.add_constant(X_train)
X_opt = X_train_sm.copy()

# Perform backward elimination
while True:
    model = sm.OLS(y_train, X_opt).fit()
    p_values = model.pvalues
    max_pval = p_values.drop("const").max()  # ignore intercept
    if max_pval > 0.05:  # significance level
        excluded_feature = p_values.drop("const").idxmax()
        X_opt = X_opt.drop(columns=[excluded_feature])
        print(f"Dropping feature: {excluded_feature} with p-value {max_pval:.4f}")
    else:
        break

print("\nSelected features after backward elimination:")
print(X_opt.columns)


from sklearn.preprocessing import StandardScaler

# Scale features for Lasso
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Lasso regression
lasso = Lasso(alpha=0.1)  # alpha = regularization strength
lasso.fit(X_train_scaled, y_train)

# Check non-zero coefficients
coef_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": lasso.coef_
})
selected_features_lasso = coef_df[coef_df["Coefficient"] != 0]
print("\nFeatures selected by Lasso:")
print(selected_features_lasso)
