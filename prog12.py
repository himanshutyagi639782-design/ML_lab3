12. SVM with Different Kernels & Decision Boundary Visualization

import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV
import numpy as np

# 1) Create 2D classification dataset for visualization
X, y = make_classification(n_samples=300, n_features=2, n_informative=2, n_redundant=0,
                           n_clusters_per_class=1, random_state=42)

# 2) Define a function to plot decision boundaries
def plot_svm_boundary(model, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    
    plt.figure(figsize=(6,5))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:,0], X[:,1], c=y, s=40, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.title(title)
    plt.show()

# 3) Train SVMs with different kernels
kernels = ['linear', 'poly', 'rbf']
for kernel in kernels:
    if kernel == 'poly':
        model = SVC(kernel='poly', degree=3, C=1.0)
    else:
        model = SVC(kernel=kernel, C=1.0)
    model.fit(X, y)
    plot_svm_boundary(model, X, y, f"SVM with {kernel} kernel")

# 4) Grid Search for best kernel parameters
param_grid = {
    'kernel': ['linear', 'poly', 'rbf'],
    'C': [0.1, 1, 10],
    'degree': [2,3,4],   # only used for poly
    'gamma': ['scale', 'auto']  # only for rbf/poly
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X, y)
print("Best SVM parameters:", grid.best_params_)
print("Best cross-validation accuracy:", grid.best_score_)
