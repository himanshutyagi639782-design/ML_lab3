17. Hyperparameter Tuning Using GridSearchCV and RandomizedSearchCV

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier

# Split dataset (just for demonstration, can use full data with CV)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- Random Forest ----------------
rf = RandomForestClassifier(random_state=42)
param_grid_rf = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 3, 5, 10],
    'min_samples_split': [2, 5, 10]
}

grid_rf = GridSearchCV(rf, param_grid_rf, cv=5, scoring='accuracy', n_jobs=-1)
grid_rf.fit(X_train, y_train)
print("Best RF params:", grid_rf.best_params_)
print("RF CV Accuracy:", grid_rf.best_score_)

# ---------------- SVM ----------------
svm = SVC(random_state=42)
param_grid_svm = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto']
}

grid_svm = GridSearchCV(svm, param_grid_svm, cv=5, scoring='accuracy', n_jobs=-1)
grid_svm.fit(X_train, y_train)
print("Best SVM params:", grid_svm.best_params_)
print("SVM CV Accuracy:", grid_svm.best_score_)

# ---------------- Gradient Boosting ----------------
gb = GradientBoostingClassifier(random_state=42)
param_dist_gb = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 1.0]
}

random_gb = RandomizedSearchCV(gb, param_distributions=param_dist_gb, n_iter=10, cv=5,
                               scoring='accuracy', n_jobs=-1, random_state=42)
random_gb.fit(X_train, y_train)
print("Best GB params:", random_gb.best_params_)
print("GB CV Accuracy:", random_gb.best_score_)
