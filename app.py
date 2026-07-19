import streamlit as st
import pandas as pd
import re
import pickle
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Safely handle document parser imports
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import docx
except ImportError:
    docx = None

# ==========================================
# 1. TEXT CLEANING FUNCTION
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)     # remove URLs
    text = re.sub(r"\S+@\S+", " ", text)     # remove emails
    text = re.sub(r"[^a-zA-Z ]", " ", text)  # keep only alphabets
    text = re.sub(r"\s+", " ", text)         # remove extra spaces
    return text.strip()

# Predefined Technical Skills Matrix
SKILLS_LIST = [
    'Python', 'Java', 'C', 'C++', 'C#', 'JavaScript', 'PHP', 'R', 'HTML', 'CSS',
    'Bootstrap', 'React', 'Angular', 'Vue', 'Node.js', 'Express', 'SQL', 'MySQL',
    'PostgreSQL', 'MongoDB', 'SQLite', 'Machine Learning', 'Deep Learning',
    'Artificial Intelligence', 'Data Science', 'Pandas', 'NumPy', 'Scikit-learn',
    'TensorFlow', 'Keras', 'PyTorch', 'Power BI', 'Tableau', 'Excel', 'Matplotlib',
    'Seaborn', 'AWS', 'Azure', 'Google Cloud', 'Docker', 'Kubernetes', 'Flask',
    'Django', 'FastAPI', 'Git', 'GitHub', 'Linux', 'REST API', 'JSON', 'NLP'
]

def extract_skills(text):
    text_lower = text.lower()
    extracted = [skill for skill in SKILLS_LIST if skill.lower() in text_lower]
    return sorted(list(set(extracted)))

# Document Text Parsers
def extract_text_from_pdf(pdf_file):
    if pdfplumber is None: return "Error: pdfplumber package missing."
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text: text += page_text + "\n"
    except Exception as e: return f"Error reading PDF: {str(e)}"
    return text

def extract_text_from_docx(docx_file):
    if docx is None: return "Error: python-docx package missing."
    try:
        doc = docx.Document(docx_file)
        return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e: return f"Error reading DOCX: {str(e)}"

# ==========================================
# 2. MOBILE PRESENTATION INTERFACE CONFIG
# ==========================================
st.set_page_config(page_title="AI Resume Hub", layout="centered")

st.title("📄 Zero-Setup AI Resume Classifier")
st.markdown("This application builds and updates dynamically from your dataset to prevent file-loading errors on mobile screens.")
st.markdown("---")

# ==========================================
# 3. ON-THE-FLY IN-MEMORY TRAINING ENGINE
# ==========================================
@st.cache_resource
def train_and_cache_pipeline():
    try:
        # Read your training CSV dataset directly
        df = pd.read_csv("dataset (2).csv")
        df = df.dropna(subset=["text", "label"])
        df = df.drop_duplicates(subset=["text"])
        df["text"] = df["text"].apply(clean_text)
        
        # Filter sparse categories
        label_counts = df["label"].value_counts()
        valid_labels = label_counts[label_counts >= 2].index
        df = df[df["label"].isin(valid_labels)]
        
        # Create and Train Model Pipeline immediately in computer RAM
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=15000, ngram_range=(1, 2))),
            ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))
        ])
        pipeline.fit(df["text"], df["label"])
        return pipeline, "Success"
    except Exception as e:
        return None, str(e)

# Run the lightning training sequence automatically once at startup
with st.spinner("Initializing AI Brain from 'dataset (2).csv'... Please hold..."):
    pipeline, status_message = train_and_cache_pipeline()

# ==========================================
# 4. APP SCREEN PRESENTATION FLOW
# ==========================================
st.subheader("📤 Upload Document")
uploaded_file = st.file_uploader("Accepts PDF and DOCX formats", type=["pdf", "docx"])

if uploaded_file is not None:
    with st.spinner("Extracting content structure..."):
        if uploaded_file.type == "application/pdf":
            raw_text = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            raw_text = extract_text_from_docx(uploaded_file)
        else:
            st.error("Unsupported file format.")
            raw_text = None

    if raw_text and not raw_text.startswith("Error"):
        cleaned_text = clean_text(raw_text)
        extracted_skills = extract_skills(raw_text)

        st.markdown("---")
        st.subheader("🎯 Predicted Job Profile")
        
        if pipeline is not None:
            # Predict straight using the active dynamically generated memory model
            prediction = pipeline.predict([cleaned_text])
            st.success(f"**Predicted Role:** {prediction[0].upper()}")
        else:
            st.error(f"⚠️ Dataset Error: Could not read 'dataset (2).csv'. Technical details: {status_message}")

        st.subheader("🛠️ Extracted Technical Skills")
        if extracted_skills:
            st.write(", ".join([f"`{skill}`" for skill in extracted_skills]))
        else:
            st.info("No matching structural technical keywords found.")

        with st.expander("📝 View Extracted Raw Text"):
            st.text_area("Snippet (First 1500 characters)", raw_text[:1500] + "\n...", height=200)

    elif raw_text and raw_text.startswith("Error"):
        st.error(raw_text)
