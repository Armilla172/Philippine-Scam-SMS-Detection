
import pandas as pd

# Load the original Kaggle dataset
df = pd.read_csv("SPAM_SMS.csv")

# Keep only the SMS text
df = df[["text"]].copy()

# Remove empty messages
df = df.dropna(subset=["text"])

# Remove duplicate messages
df = df.drop_duplicates(subset=["text"])

# Assign label 1 because this is the spam SMS dataset
df["label"] = 1

# Save a separate labeled dataset
df.to_csv("spam_labeled.csv", index=False)

print("DATASET PREPARATION COMPLETE!")
print("Total spam messages:", len(df))
print("\nLabel distribution:")
print(df["label"].value_counts())
print("\nFirst 5 messages:")
print(df.head())
