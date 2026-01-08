import pandas as pd
import re
from sklearn.model_selection import train_test_split
import os

def load_data(fake_path="data/Fake.csv", true_path="data/True.csv"):
    print("🔍 Veriler yükleniyor...")

    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)

    # Label: fake=0, true=1
    fake["label"] = 0
    true["label"] = 1

    df = pd.concat([fake, true], axis=0).reset_index(drop=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"📌 Toplam haber sayısı: {len(df)}")
    print("📌 Sütunlar:", list(df.columns))
    return df


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # url remove
    text = re.sub(r"[^a-zA-Z ]", " ", text)            # letters only
    text = re.sub(r"\s+", " ", text)                   # extra spaces
    return text.strip()


def preprocess_data(df):
    print("🧹 Metinler temizleniyor...")

    # title varsa title+text birleştir
    if "title" in df.columns:
        df["text"] = df["title"].fillna("") + " " + df["text"].fillna("")
    else:
        df["text"] = df["text"].fillna("")

    df["clean_text"] = df["text"].apply(clean_text)

    print("✂️ Veriler train/test olarak ayrılıyor...")
    X = df["clean_text"]
    y = df["label"]

    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


def save_splits(X_train, X_test, y_train, y_test, out_dir="data"):
    print("💾 Train/Test CSV'leri kaydediliyor...")

    os.makedirs(out_dir, exist_ok=True)

    train_df = pd.DataFrame({"text": X_train, "label": y_train})
    test_df = pd.DataFrame({"text": X_test, "label": y_test})

    train_df.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    print("✔️ Dosyalar kaydedildi:")
    print(f" - {out_dir}/train.csv")
    print(f" - {out_dir}/test.csv")


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    save_splits(X_train, X_test, y_train, y_test)

    print("🎉 Preprocess tamamlandı!")
    print(f"Train size: {len(X_train)} - Test size: {len(X_test)}")


