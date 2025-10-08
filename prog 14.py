14. SVM for High-Dimensional Text Classification (e.g., Spam Filtering)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Example text dataset
texts = [
    "Win money now", "Hello friend", "Limited offer, click here", "Meeting at 10am",
    "You won a prize", "Lunch today?", "Free tickets available", "Are you coming?"
]
labels = [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = spam, 0 = ham

# Split data
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, random_state=42)

# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# SVM classifier
svm_text = LinearSVC()
svm_text.fit(X_train_tfidf, y_train)
y_pred = svm_text.predict(X_test_tfidf)

# Evaluation
print("Classification Report:\n", classification_report(y_test, y_pred))

# Advantages of SVM for high-dimensional text:
# - Handles sparse data efficiently (TF-IDF produces sparse matrices)
# - Maximizes margin → better generalization
# - Linear SVM often sufficient for text classification
