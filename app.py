import streamlit as st
import pandas as pd
import pickle
import os
import re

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
# 1. TEXT CLEANING FUNCTION (Matches Training)
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)     # remove urls
    text = re.sub(r"\S+@\S+", " ", text)     # remove emails
    text = re.sub(r"[^a-zA-Z ]", " ", text)  # keep only alphabets
    text = re.sub(r"\s+", " ", text)         # remove extra spaces
    return text.strip()

# ==========================================
# 2. SKILLS EXTRACTOR CONFIGURATION
# ==========================================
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
    extracted = []
    for skill in SKILLS_LIST:
        if skill.lower() in text_lower:
            extracted.append(skill)
    return sorted(list(set(extracted)))

# ==========================================
# 3. ROBUST DOCUMENT PARSERS
# ==========================================
def extract_text_from_pdf(pdf_file):
    if pdfplumber is None:
        return "Error: pdfplumber package missing on server."
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        return f"Error reading PDF: {str(e)}"
    return text

def extract_text_from_docx(docx_file):
    if docx is None:
        return "Error: python-docx package missing on server."
    try:
        doc = docx.Document(docx_file)
        text = [para.text for para in doc.paragraphs]
        return "\n".join(text)
    except Exception as e:
        return f"Error reading DOCX: {str(e)}"

# ==========================================
# 4. STREAMLIT CONFIGURATION (Mobile Optimized)
# ==========================================
# Changing layout to "centered" makes it fit beautifully on narrow smartphone screens
st.set_page_config(page_title="AI Resume Intelligence Hub", layout="centered")

st.title("📄 AI Resume Categorizer")
st.markdown("Upload any resume PDF or DOCX file to instantly analyze skills and predict the professional job role.")
st.markdown("---")

# Load separate model and vectorizer files saved from your training notebook
@st.cache_resource
def load_ml_components():
    if os.path.exists('model.pkl') and os.path.exists('vectorizer.pkl'):
        try:
            with open('model.pkl', 'rb') as f_model:
                trained_model = pickle.load(f_model)
            with open('vectorizer.pkl', 'rb') as f_vec:
                vectorizer = pickle.load(f_vec)
            return trained_model, vectorizer
        except Exception:
            return None, None
    return None, None

model, vectorizer = load_ml_components()

# Simple vertical layout structure (Best practice for seamless mobile responsiveness)
st.subheader("📤 Upload Document")
uploaded_file = st.file_uploader("Accepts PDF and DOCX formats", type=["pdf", "docx"])

if uploaded_file is not None:
    with st.spinner("Processing document contents..."):
        if uploaded_file.type == "application/pdf":
            raw_resume_text = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            raw_resume_text = extract_text_from_docx(uploaded_file)
        else:
            st.error("Unsupported file format.")
            raw_resume_text = None

    if raw_resume_text and not raw_resume_text.startswith("Error"):
        cleaned_resume_text = clean_text(raw_resume_text)
        extracted_skills = extract_skills(raw_resume_text)

        st.markdown("---")
        st.subheader("🎯 Classification Profile")
        
        # Checking loaded components safely
        if model is not None and vectorizer is not None:
            # 1. Transform raw cleaned text into numbers using the exact loaded vectorizer 
            vectorized_input = vectorizer.transform([cleaned_resume_text])
            # 2. Make prediction using the model 
            prediction = model.predict(vectorized_input)
            
            st.success(f"**Predicted Job Role:** {prediction[0].upper()}")
        else:
            st.warning("⚠️ ML Pipeline Offline: 'model.pkl' or 'vectorizer.pkl' files are missing from this directory.")

        st.subheader("🛠️ Professional Technical Skills")
        if extracted_skills:
            st.write(", ".join([f"`{skill}`" for skill in extracted_skills]))
        else:
            st.info("No standardized keywords matched the predefined skills criteria matrix.")

        # Collapsible text views are ideal on mobile to save screen space
        with st.expander("📝 View Parsed Raw Text Snippet"):
            st.text_area("Parsed Content View (First 1500 chars)", raw_resume_text[:1500] + "\n...", height=200)

    elif raw_resume_text and raw_resume_text.startswith("Error"):
        st.error(raw_resume_text)
