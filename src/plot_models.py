import matplotlib.pyplot as plt
import pandas as pd

results = pd.DataFrame({
    "model": ["LinearSVM", "RandomForest", "LogisticRegression", "NaiveBayes"],
    "accuracy":  [0.996993, 0.995880, 0.989866, 0.956459],
    "precision": [0.997197, 0.995104, 0.987899, 0.951101],
    "recall":    [0.996499, 0.996265, 0.990896, 0.957983],
    "f1":        [0.996848, 0.995684, 0.989395, 0.954530],
})

fig, ax = plt.subplots(figsize=(10,4))

x = range(len(results["model"]))
w = 0.2

ax.bar([i - 1.5*w for i in x], results["accuracy"],  width=w, label="Accuracy")
ax.bar([i - 0.5*w for i in x], results["precision"], width=w, label="Precision")
ax.bar([i + 0.5*w for i in x], results["recall"],    width=w, label="Recall")
ax.bar([i + 1.5*w for i in x], results["f1"],        width=w, label="F1")

ax.set_xticks(list(x))
ax.set_xticklabels(results["model"], rotation=15)
ax.set_ylim(0.9, 1.0)
ax.set_title("Model Metrics Comparison")
ax.legend()

plt.tight_layout()
plt.show()
