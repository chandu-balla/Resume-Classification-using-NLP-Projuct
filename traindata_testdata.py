import pandas as pd
import pickle
import re
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. TEXT CLEANING FUNCTION
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)     # remove URLs
    text = re.sub(r"\S+@\S+", " ", text)     # remove emails
    text = re.sub(r"[^a-zA-Z ]", " ", text)  # keep only alphabets
    text = re.sub(r"\s+", " ", text)         # remove extra spaces
    return text.strip()

print("Loading and preparing dataset...")
df = pd.read_csv("dataset (2).csv")

# Clean rows and text
df = df.dropna(subset=["text", "label"])
df = df.drop_duplicates(subset=["text"])
df["text"] = df["text"].apply(clean_text)

# Remove categories with only 1 resume to allow splitting
label_counts = df["label"].value_counts()
valid_labels = label_counts[label_counts >= 2].index
df = df[df["label"].isin(valid_labels)]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 2. CREATE A COMBINED PIPELINE
# This binds the vectorizer and the model together into a single object!
resume_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=15000, ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))
])

print("Training combined model pipeline...")
resume_pipeline.fit(X_train, y_train)

# 3. SAVE THE ENTIRE PIPELINE AS A SINGLE FILE
with open("resume_pipeline.pkl", "wb") as f:
    pickle.dump(resume_pipeline, f)

print("\n==============================================")
print("SUCCESS: Saved combined 'resume_pipeline.pkl'!")
print("==============================================")
