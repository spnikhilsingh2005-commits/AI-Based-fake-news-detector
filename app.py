from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError("Run 'python train_model.py' first to generate model.pkl and vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    news_text = ""
    if request.method == "POST":
        news_text = request.form.get("news", "").strip()
        if news_text:
            transformed = vectorizer.transform([news_text])
            prediction = model.predict(transformed)[0]
    return render_template("index.html", prediction=prediction, news_text=news_text)

if __name__ == "__main__":
    app.run(debug=True)
