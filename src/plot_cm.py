import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# test verisini oku
test_df = pd.read_csv("data/test.csv")
X_test = test_df["text"].fillna("")
y_test = test_df["label"]

# kaydettiğin tfidf ve en iyi modeli yükle
tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")

# vektörleştir ve tahmin al
X_vec = tfidf.transform(X_test)
preds = model.predict(X_vec)

# confusion matrix çiz
disp = ConfusionMatrixDisplay.from_predictions(y_test, preds)
plt.title("Confusion Matrix - Linear SVM")
plt.tight_layout()
plt.show()