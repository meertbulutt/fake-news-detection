import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

test_df = pd.read_csv("data/test.csv")
X_test = test_df["text"].fillna("")
y_test = test_df["label"]

tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")

X_test_vec = tfidf.transform(X_test)
preds = model.predict(X_test_vec)

disp = ConfusionMatrixDisplay.from_predictions(y_test, preds, cmap="Blues")
plt.title("Confusion Matrix - Linear SVM (Best Model)")
plt.show()
