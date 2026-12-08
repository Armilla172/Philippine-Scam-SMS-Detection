
import pandas as pd
from pathlib import Path

# ==========================================
# COMBINE SPAM AND LEGITIMATE SMS DATASETS
# ==========================================

# Load both datasets
spam = pd.read_csv("data/processed/spam_labeled.csv")
legit = pd.read_csv("data/synthetic/LEGIT_SMS.csv")

# Check required columns
required_columns = {"text", "label"}

for name, dataset in [("Spam", spam), ("Legitimate", legit)]:
    if not required_columns.issubset(dataset.columns):
        raise ValueError(
            f"{name} dataset must contain text and label columns."
        )

# Keep only required columns
spam = spam[["text", "label"]].copy()
legit = legit[["text", "label"]].copy()

# Remove empty messages
spam = spam.dropna(subset=["text"])
legit = legit.dropna(subset=["text"])

# Ensure labels are correct
spam["label"] = 1
legit["label"] = 0

# Standardize text and deduplicate within each dataset before sampling
spam["text"] = spam["text"].astype(str).str.strip()
legit["text"] = legit["text"].astype(str).str.strip()
spam = spam[spam["text"] != ""].drop_duplicates(subset=["text"])
legit = legit[legit["text"] != ""].drop_duplicates(subset=["text"])

# Remove any texts that appear in both classes
overlapping_texts = set(spam["text"]).intersection(set(legit["text"]))
if overlapping_texts:
    print("WARNING: Some messages appear in both datasets:", len(overlapping_texts))
    spam = spam[~spam["text"].isin(overlapping_texts)]
    legit = legit[~legit["text"].isin(overlapping_texts)]

# Limit each class to 100 messages (200 total) to keep the dataset compact for ML
SAMPLES_PER_CLASS = 100
spam = spam.sample(n=min(SAMPLES_PER_CLASS, len(spam)), random_state=42)
legit = legit.sample(n=min(SAMPLES_PER_CLASS, len(legit)), random_state=42)

# Combine both datasets
combined = pd.concat([spam, legit], ignore_index=True)

# Shuffle dataset
combined = combined.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save combined dataset
output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "combined_sms_dataset.csv"

combined.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

# Display results
print("\n===================================")
print("DATASET COMBINATION SUCCESSFUL!")
print("===================================")

print("Spam messages:", (combined["label"] == 1).sum())
print("Legitimate messages:", (combined["label"] == 0).sum())
print("Total messages:", len(combined))
print("Duplicate messages removed:", len(spam) + len(legit) - len(combined))

print("\nLabel distribution:")
print(combined["label"].value_counts().sort_index())

print("\nSaved file:")
print(output_file)

print("\nFirst 5 combined messages:")
print(combined.head().to_string(index=False))
