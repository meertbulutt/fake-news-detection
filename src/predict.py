import joblib
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")

print("Fake News Detection Demo (q to quit)")
print("Not: Daha doğru tahmin için en az 2-3 paragraf uzunluğunda haber girmen iyi olur.\n")

while True:
    text = input("News: ")
    if text.lower() == "q":
        break

    clean = clean_text(text)
    vec = tfidf.transform([clean])
    pred = model.predict(vec)[0]

    # LinearSVC decision score (0'a yakınsa kararsız, büyükse emin)
    score = model.decision_function(vec)[0]

    label = "FAKE" if pred == 0 else "REAL"
    print(f"Prediction: {label}")
    print(f"Decision score: {score:.4f}")
    print()
