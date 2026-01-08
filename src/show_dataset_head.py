import pandas as pd

pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 140)

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

fake["label"] = 0
true["label"] = 1
df = pd.concat([fake, true], axis=0).reset_index(drop=True)

print("Dataset shape:", df.shape)
print(df[["title","text","subject","date","label"]].head(5))
