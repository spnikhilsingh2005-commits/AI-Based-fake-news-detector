import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

def train():
    df = pd.read_csv("dataset.csv")
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    tfidf_vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
    tfidf_train = tfidf_vectorizer.fit_transform(X_train)
    tfidf_test = tfidf_vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(tfidf_train, y_train)

    y_pred = model.predict(tfidf_test)
    score = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {round(score * 100, 2)}%")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"]))

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf_vectorizer, f)
    print("Saved model.pkl and vectorizer.pkl successfully.")

if __name__ == "__main__":
    train()