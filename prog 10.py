10. Analyze Effect of n_estimators and learning_rate on AdaBoost

from sklearn.model_selection import GridSearchCV

# Decision Tree as base learner
base = DecisionTreeClassifier(max_depth=1, random_state=42)

# AdaBoost pipeline
ada = AdaBoostClassifier(base_estimator=base, random_state=42)

# Hyperparameter grid
param_grid = {
    "n_estimators": [10, 50, 100, 200],
    "learning_rate": [0.01, 0.1, 0.5, 1.0]
}

grid = GridSearchCV(ada, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print("Best cross-validation accuracy:", grid.best_score_)

# Evaluate on test set
best_ada = grid.best_estimator_
y_pred_test = best_ada.predict(X_test)
print("Test accuracy:", accuracy_score(y_test, y_pred_test))
