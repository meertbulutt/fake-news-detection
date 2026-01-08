import joblib
import numpy as np

# Modelleri yükle
tfidf = joblib.load("models/tfidf.pkl")
model = joblib.load("models/best_model.pkl")  # LinearSVM (LinearSVC)

# TF-IDF feature isimleri
feature_names = np.array(tfidf.get_feature_names_out())

# LinearSVC coef_ -> hangi kelime hangi sınıfa itiyor
coefs = model.coef_[0]


# En güçlü 20 fake ve 20 real kelime
top_fake_idx = np.argsort(coefs)[:20]      # negatif taraf → Fake
top_real_idx = np.argsort(coefs)[-20:]     # pozitif taraf → Real

top_fake_words = feature_names[top_fake_idx]
top_real_words = feature_names[top_real_idx]

print("\n🚨 FAKE yönüne en çok iten kelimeler:")
print(top_fake_words)

print("\n✅ REAL yönüne en çok iten kelimeler:")
print(top_real_words)
