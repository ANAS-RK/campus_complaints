from pathlib import Path

import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")
# 1. Load the CSV from the same folder as this script.
csv_path = Path(__file__).with_name("campus_complaints_11300_crosscategory.csv")

if not csv_path.is_file():
    raise SystemExit(f"CSV file not found: {csv_path}")

df = pd.read_csv(csv_path)
labeled = df.loc[df["category"] != "Other"].copy()

# 2. Generate sentence embeddings on the CPU.
print(f"Generating embeddings for {len(labeled):,} complaints...")

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
embeddings = embedder.encode(
    labeled["description"].tolist(),
    batch_size=16,
    normalize_embeddings=True,
    show_progress_bar=True,
)
categories = labeled["category"]

# 3. Split the data, then train and evaluate the classifier.
X_train, X_test, y_train, y_test = train_test_split(
    embeddings,
    categories,
    test_size=0.20,
    random_state=42,
    stratify=categories,
)

clf = LogisticRegression(max_iter=1000, C=5.0)
clf.fit(X_train, y_train)

predictions = clf.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(y_test, predictions, zero_division=0))

# 4. Refit on all labeled complaints for new predictions.
clf.fit(embeddings, categories)

#multinomial Logistic Regression model(due to existence of multiple categories with no natural order)
def predict_category(text, threshold=0.30):
    vector = embedder.encode([text], normalize_embeddings=True)
    probabilities = clf.predict_proba(vector)[0] # Softmax happens inside this call(converting values of each class/category to probabilities)
    best_index = probabilities.argmax() # Finds the highest probability's index(get the index of the class/category with the highest probability)
    score = float(probabilities[best_index])

    category = "Other" if score < threshold else str(clf.classes_[best_index])
    return category, round(score, 2)

errors = (y_test.to_numpy() != predictions).sum()
print(f"Correct predictions: {len(y_test) - errors}/{len(y_test)}")
print(f"Errors: {errors}")
# example = "My exam fee was deducted, but the portal still shows unpaid."
# category, score = predict_category(example)

# print(f"\nNew complaint: {example}")
# print(f"Suggested category: {category}")
# print(f"Top model score: {score:.2f}")
# Export the exact fitted classifier and sentence embedder for Flask.
model_dir = Path(__file__).parent / "backend" / "models"
model_dir.mkdir(parents=True, exist_ok=True)
embedder.save(str(model_dir / "embedder"))
joblib.dump({"classifier": clf, "threshold": 0.30}, model_dir / "logistic_regression.pkl")
print("Saved Logistic Regression and sentence embedder:", model_dir)
