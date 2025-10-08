4. Logistic Regression with L1 and L2 Regularization

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create dataset with some redundant features
X, y = make_classification(n_samples=200, n_features=10, n_informative=5,
                           n_redundant=3, random_state=42)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


Step 2: Train Logistic Regression with L1 and L2

# L1 regularization
logreg_l1 = LogisticRegression(penalty="l1", solver="saga", max_iter=5000)
logreg_l1.fit(X_train_scaled, y_train)

# L2 regularization
logreg_l2 = LogisticRegression(penalty="l2", solver="saga", max_iter=5000)
logreg_l2.fit(X_train_scaled, y_train)

# Predictions
y_pred_l1 = logreg_l1.predict(X_test_scaled)
y_pred_l2 = logreg_l2.predict(X_test_scaled)

# Accuracy
acc_l1 = accuracy_score(y_test, y_pred_l1)
acc_l2 = accuracy_score(y_test, y_pred_l2)

print("Accuracy L1:", acc_l1)
print("Accuracy L2:", acc_l2)

# Sparsity (number of zero coefficients)
sparsity_l1 = np.sum(logreg_l1.coef_ == 0)
sparsity_l2 = np.sum(logreg_l2.coef_ == 0)
print("Sparsity L1 (zero coefficients):", sparsity_l1)
print("Sparsity L2 (zero coefficients):", sparsity_l2)


Step 3: Compare coefficients visually

coef_df = pd.DataFrame({
    "Feature": [f"X{i+1}" for i in range(X.shape[1])],
    "L1": logreg_l1.coef_.flatten(),
    "L2": logreg_l2.coef_.flatten()
})

coef_df.set_index("Feature").plot(kind="bar", figsize=(10,5))
plt.title("Logistic Regression Coefficients: L1 vs L2")
plt.ylabel("Coefficient Value")
plt.show()
