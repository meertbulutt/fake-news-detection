import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# train verisini yükle
train_df = pd.read_csv("data/train.csv")
X = train_df["text"].fillna("")
y = train_df["label"]

print("🔧 TF-IDF hazırlanıyor...")
tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
X_vec = tfidf.fit_transform(X)

model = LinearSVC()

print("📈 Learning curve hesaplanıyor (5-fold CV)...")
train_sizes, train_scores, val_scores = learning_curve(
    model,
    X_vec,
    y,
    cv=5,
    scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 5),
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

plt.figure(figsize=(7,5))
plt.plot(train_sizes, train_mean, marker="o", label="Train F1")
plt.plot(train_sizes, val_mean, marker="o", label="Validation F1")

# belirsizlik alanı (std)
plt.fill_between(train_sizes, train_mean-train_std, train_mean+train_std, alpha=0.2)
plt.fill_between(train_sizes, val_mean-val_std, val_mean+val_std, alpha=0.2)

plt.title("Learning Curve - Linear SVM (F1-score)")
plt.xlabel("Number of training examples")
plt.ylabel("F1-score")
plt.ylim(0.9, 1.0)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
