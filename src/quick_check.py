import pandas as pd
import joblib
import random

test_df = pd.read_csv("data/test.csv")

tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")

# rastgele 5 örnek seç
samples = test_df.sample(5, random_state=42)

for i, row in samples.iterrows():
    text = row["text"]
    true_label = row["label"]
    vec = tfidf.transform([text])
    pred = model.predict(vec)[0]
    print("TRUE:", true_label, "PRED:", pred)
    print(text[:250], "...\n")
