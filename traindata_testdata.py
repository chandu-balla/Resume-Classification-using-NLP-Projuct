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

print("Loading dataset...")
df = pd.read_csv("dataset (2).csv")

# Clean dataset
df = df.dropna(subset=["text", "label"])
df = df.drop_duplicates(subset=["text"])
df["text"] = df["text"].apply(clean_text)

# Filter out categories with less than 2 resumes
label_counts = df["label"].value_counts()
valid_labels = label_counts[label_counts >= 2].index
df = df[df["label"].isin(valid_labels)]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 2. BIND VECTORIZER AND MODEL INTO A SINGLE PIPELINE
resume_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=15000, ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))
])

print("Training the unified model pipeline...")
resume_pipeline.fit(X_train, y_train)

# 3. SAVE THE SINGLE COMBINED PIPELINE FILE
with open("resume_pipeline.pkl", "wb") as f:
    pickle.dump(resume_pipeline, f)

print("\n=======================================================")
print("SUCCESS: 'resume_pipeline.pkl' created successfully!")
print("=======================================================")
