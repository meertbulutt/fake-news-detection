import pandas as pd
import joblib

# test verisini yükle
test_df = pd.read_csv("data/test.csv")

X_test = test_df["text"].fillna("")
y_test = test_df["label"]

# model + tfidf yükle
tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")

X_test_vec = tfidf.transform(X_test)
preds = model.predict(X_test_vec)

# yanlış tahminleri bul
wrong = test_df[preds != y_test].copy()
wrong["pred"] = preds[wrong.index]   # <-- kritik düzeltme

print(f"Toplam test örneği: {len(test_df)}")
print(f"Yanlış sınıflanan örnek sayısı: {len(wrong)}")

# yanlışların ilk 10 tanesini göster
print("\n--- İlk 10 yanlış örnek ---\n")
for _, row in wrong.head(10).iterrows():
    print("TRUE:", row["label"], "PRED:", row["pred"])
    print(row["text"][:400], "...\n")
