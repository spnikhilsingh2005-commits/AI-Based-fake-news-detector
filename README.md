# Fake News Detection using Machine Learning

A simple, beginner-friendly web application that detects whether a news headline or article is **REAL** or **FAKE** using Python, Scikit-learn (TF-IDF + PassiveAggressiveClassifier), and Flask.

## Project Structure
- `app.py` – Flask web server
- `train_model.py` – Script to train and save the ML model
- `dataset.csv` – Sample labeled news dataset
- `model.pkl` & `vectorizer.pkl` – Pre-trained model and TF-IDF vectorizer
- `templates/index.html` – Web interface
- `static/style.css` – Styling
- `requirements.txt` – Python dependencies

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Re-train the model if you update `dataset.csv`:
   ```bash
   python train_model.py
   ```
3. Start the web app:
   ```bash
   python app.py
   ```
4. Open your browser and go to `http://127.0.0.1:5000`
