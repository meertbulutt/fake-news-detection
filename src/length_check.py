import pandas as pd
import joblib

test_df = pd.read_csv("data/test.csv")
X_test = test_df["text"].fillna("")
y_test = test_df["label"]

tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")

X_test_vec = tfidf.transform(X_test)
preds = model.predict(X_test_vec)

test_df["pred"] = preds
test_df["len_words"] = test_df["text"].apply(lambda x: len(str(x).split()))
test_df["correct"] = (test_df["pred"] == test_df["label"])

print("Ortalama uzunluk (doğru tahminler):",
      test_df[test_df["correct"]]["len_words"].mean())

print("Ortalama uzunluk (yanlış tahminler):",
      test_df[~test_df["correct"]]["len_words"].mean())
