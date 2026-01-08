import pandas as pd
import matplotlib.pyplot as plt

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

counts = [len(fake), len(true)]
labels = ["Fake", "Real"]

plt.figure(figsize=(5,4))
plt.bar(labels, counts)
plt.title("Fake vs Real Dağılımı")
plt.ylabel("Haber Sayısı")
plt.tight_layout()
plt.show()
