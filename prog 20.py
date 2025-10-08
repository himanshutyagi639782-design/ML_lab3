20. Real-Time Sentiment Classification using Streamlit

# Save this as app.py and run: streamlit run app.py
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample training data
texts = ["I love this product", "Terrible service", "Great quality", "Not worth it", "Excellent experience", "Very bad"]
labels = [1, 0, 1, 0, 1, 0]  # 1 = positive, 0 = negative

# Vectorize
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Train model
model = LogisticRegression()
model.fit(X, labels)

# Streamlit interface
st.title("Sentiment Classifier")
user_input = st.text_input("Enter your review:")

if st.button("Predict"):
    if user_input:
        user_vect = vectorizer.transform([user_input])
        prediction = model.predict(user_vect)[0]
        sentiment = "Positive" if prediction == 1 else "Negative"
        st.write(f"Sentiment: {sentiment}")
    else:
        st.write("Please enter a review.")
