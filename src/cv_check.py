import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

train_df = pd.read_csv("data/train.csv")
X = train_df["text"].fillna("")
y = train_df["label"]

tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
X_vec = tfidf.fit_transform(X)

model = LinearSVC()

print("5-Fold CV F1 hesaplanıyor...")
scores = cross_val_score(model, X_vec, y, cv=5, scoring="f1", n_jobs=-1)

print("F1 scores:", scores)
print("Mean F1:", scores.mean())
print("Std F1:", scores.std())
