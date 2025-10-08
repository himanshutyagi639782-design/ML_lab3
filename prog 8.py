8. Ensemble Voting Classifier

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

# Create synthetic classification dataset
X, y = make_classification(n_samples=500, n_features=10, n_informative=6,
                           n_redundant=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features for Logistic Regression and SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Individual classifiers
clf1 = LogisticRegression(random_state=42, max_iter=1000)
clf2 = DecisionTreeClassifier(random_state=42)
clf3 = SVC(kernel='linear', probability=True, random_state=42)

# Fit individual models
clf1.fit(X_train_scaled, y_train)
clf2.fit(X_train, y_train)  # Decision Tree works fine without scaling
clf3.fit(X_train_scaled, y_train)

# Predictions & performance of individual models
print("Logistic Regression Accuracy:", accuracy_score(y_test, clf1.predict(X_test_scaled)))
print("Decision Tree Accuracy:", accuracy_score(y_test, clf2.predict(X_test)))
print("SVM Accuracy:", accuracy_score(y_test, clf3.predict(X_test_scaled)))

# Ensemble Voting Classifier (soft voting)
voting_clf = VotingClassifier(
    estimators=[('lr', clf1), ('dt', clf2), ('svm', clf3)],
    voting='soft'  # use probabilities
)
voting_clf.fit(X_train_scaled, y_train)  # all input must be scaled
y_pred_ensemble = voting_clf.predict(X_test_scaled)

# Ensemble performance
print("\nVoting Ensemble Accuracy:", accuracy_score(y_test, y_pred_ensemble))
print("\nClassification Report:\n", classification_report(y_test, y_pred_ensemble))
