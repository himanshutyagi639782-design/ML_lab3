6. Train a Decision Tree on a Medical Dataset and Prune It

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
import matplotlib.pyplot as plt

# Diabetes regression dataset
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Full tree (no pruning)
tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)

# Plot tree
plt.figure(figsize=(20,8))
plot_tree(tree, feature_names=X.columns, filled=True, max_depth=2)
plt.title("Decision Tree (first 2 levels shown)")
plt.show()

# Evaluate
from sklearn.metrics import mean_squared_error
y_pred = tree.predict(X_test)
print("MSE (full tree):", mean_squared_error(y_test, y_pred))

# Depth-limited tree
tree_depth = DecisionTreeRegressor(max_depth=4, random_state=42)
tree_depth.fit(X_train, y_train)

y_pred_depth = tree_depth.predict(X_test)
print("MSE (max_depth=4):", mean_squared_error(y_test, y_pred_depth))


# Get effective alphas for pruning
path = tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas, impurities = path.ccp_alphas, path.impurities

# Train trees for different alphas
trees = []
for ccp_alpha in ccp_alphas:
    t = DecisionTreeRegressor(random_state=42, ccp_alpha=ccp_alpha)
    t.fit(X_train, y_train)
    trees.append(t)

# Plot MSE vs alpha
train_mse = [mean_squared_error(y_train, t.predict(X_train)) for t in trees]
test_mse = [mean_squared_error(y_test, t.predict(X_test)) for t in trees]

plt.figure(figsize=(8,5))
plt.plot(ccp_alphas, train_mse, marker='o', label='Train MSE')
plt.plot(ccp_alphas, test_mse, marker='o', label='Test MSE')
plt.xlabel("ccp_alpha")
plt.ylabel("MSE")
plt.title("Cost Complexity Pruning")
plt.legend()
plt.show()

# Choose optimal alpha (e.g., lowest test MSE)
best_alpha = ccp_alphas[np.argmin(test_mse)]
tree_pruned = DecisionTreeRegressor(random_state=42, ccp_alpha=best_alpha)
tree_pruned.fit(X_train, y_train)
print("Best ccp_alpha:", best_alpha)
print("MSE (pruned tree):", mean_squared_error(y_test, tree_pruned.predict(X_test)))
