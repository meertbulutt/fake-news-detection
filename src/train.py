import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

def load_splits(train_path="data/train.csv", test_path="data/test.csv"):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df["text"].fillna("")
    y_train = train_df["label"]

    X_test = test_df["text"].fillna("")
    y_test = test_df["label"]

    return X_train, X_test, y_train, y_test


def main():
    print("📌 Train/Test yükleniyor...")
    X_train, X_test, y_train, y_test = load_splits()

    print("🔧 TF-IDF vektörleştirme...")
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000),
        "LinearSVM": LinearSVC(),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "NaiveBayes": MultinomialNB()
    }

    results = []
    best_f1 = -1
    best_model = None
    best_name = None

    print("\n🚀 Modeller eğitiliyor ve değerlendiriliyor...\n")

    for name, model in models.items():
        print(f"▶️ {name} eğitiliyor...")
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        results.append((name, acc, prec, rec, f1))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, preds))
        print("Classification Report:")
        print(classification_report(y_test, preds, digits=4))
        print("-" * 60)

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    results_df = pd.DataFrame(
        results, columns=["model", "accuracy", "precision", "recall", "f1"]
    ).sort_values("f1", ascending=False)

    print("\n📊 Model karşılaştırma tablosu:")
    print(results_df)

    print(f"\n✅ En iyi model: {best_name} | F1={best_f1:.4f}")

    print("💾 Modeller kaydediliyor...")
    joblib.dump(tfidf, "models/tfidf.pkl")
    joblib.dump(best_model, "models/best_model.pkl")
    print("✔️ Kaydedildi: models/tfidf.pkl ve models/best_model.pkl")


if __name__ == "__main__":
    main()
