import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

train_df = pd.read_csv("data/train.csv")
X = train_df["text"].fillna("")
y = train_df["label"]

# Pipeline: TF-IDF -> Linear SVM
pipe = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("svm", LinearSVC())
])

param_grid = {
    "tfidf__max_features": [30000, 50000, 70000],
    "tfidf__ngram_range": [(1,1), (1,2)],
    "svm__C": [0.5, 1, 2]
}

print("🔍 GridSearch başlıyor (5-fold CV, F1 scoring)...")
grid = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

grid.fit(X, y)

print("\n✅ En iyi parametreler:")
print(grid.best_params_)

print("\n✅ En iyi CV F1:")
print(grid.best_score_)
