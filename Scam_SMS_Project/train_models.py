
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed/combined_sms_dataset.csv")

df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str)

X = df["text"]
y = df["label"].astype(int)

print("TOTAL DATASET:", len(df))
print("\nCLASS DISTRIBUTION:")
print(y.value_counts())

# ==========================================
# STEP 2: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING MESSAGES:", len(X_train))
print("TESTING MESSAGES:", len(X_test))

# ==========================================
# STEP 3: CREATE MODELS
# ==========================================

models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000
        )),
        ("classifier", MultinomialNB())
    ]),

    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])
}

# ==========================================
# STEP 4: TRAIN AND EVALUATE
# ==========================================

results = []

Path("models").mkdir(exist_ok=True)

for name, model in models.items():

    print("\n===================================")
    print("TRAINING:", name)
    print("===================================")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1-Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Spam"],
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, Path("models") / filename)

# ==========================================
# STEP 5: SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\n===================================")
print("MODEL COMPARISON")
print("===================================")

print(results_df.to_string(index=False))

print("\nTRAINING COMPLETED!")
print("Models saved inside the models folder.")
