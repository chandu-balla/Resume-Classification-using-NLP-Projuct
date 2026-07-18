import streamlit as st
import pandas as pd
import pickle
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Safely handle document parser imports to prevent server-side crashes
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
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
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
# 3. IOC EXTRACTION REGEX
# ==========================================
IP_PATTERN = r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'
HASH_PATTERN = r'\b[a-fA-F0-9]{32}\b|\b[a-fA-F0-9]{40}\b|\b[a-fA-F0-9]{64}\b'
DOMAIN_PATTERN = r'\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,6}\b'
URL_PATTERN = r'https?://(?:[-\w.]|(?:%[\da-fA-F0-9]{2}))+'

def extract_iocs(raw_text):
    iocs = {
        "IP Addresses": list(set(re.findall(IP_PATTERN, raw_text))),
        "File Hashes": list(set(re.findall(HASH_PATTERN, raw_text))),
        "Domains": list(set(re.findall(DOMAIN_PATTERN, raw_text.lower()))),
        "URLs": list(set(re.findall(URL_PATTERN, raw_text.lower())))
    }
    iocs["Domains"] = [d for d in iocs["Domains"] if not d.endswith(('gmail.com', 'outlook.com', 'yahoo.com', 'hotmail.com', 'linkedin.com'))]
    return iocs

# ==========================================
# 4. ROBUST MULTI-FORMAT DOCUMENT PARSERS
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
    except KeyError:
        # --- AUTOMATIC FALLBACK TRICK ---
        # If it's not a real docx structure, try reading it as raw text!
        try:
            docx_file.seek(0) # Reset file pointer to the beginning
            return docx_file.read().decode("utf-8")
        except UnicodeDecodeError:
            try:
                docx_file.seek(0)
                return docx_file.read().decode("latin-1")
            except Exception:
                return "Error reading DOCX: The uploaded file structure is corrupt. Please open the document on your PC, click 'Save As' to make a genuine .docx file, and re-upload."
    except Exception as e:
        return f"Error reading DOCX: {str(e)}"

def extract_text_from_txt(txt_file):
    try:
        return txt_file.read().decode("utf-8")
    except UnicodeDecodeError:
        try:
            return txt_file.read().decode("latin-1")
        except Exception as e:
            return f"Error reading Text file: {str(e)}"
    except Exception as e:
        return f"Error reading Text file: {str(e)}"

# ==========================================
# 5. STREAMLIT INTERFACE SETUP
# ==========================================
st.set_page_config(page_title="Resume classification using nlp", layout="wide")

st.title("📄 Resume classification using NLP")
st.markdown("Drop a candidate profile below to predict job role, parse standalone skills, and harvest security forensic artifacts.")
st.markdown("---")

# BULLETPROOF LOAD METHOD: Tries pickle, falls back to training live seamlessly!
@st.cache_resource
def load_saved_pipeline():
    # Attempt 1: Load file if version matches perfectly
    if os.path.exists('resume_pipeline.pkl'):
        try:
            with open('resume_pipeline.pkl', 'rb') as f:
                return pickle.load(f)
        except Exception:
            pass 
            
    # Attempt 2: Auto-Train Live on Server using the repository CSV file
    if os.path.exists('dataset (2).csv'):
        try:
            df = pd.read_csv('dataset (2).csv')
            
            # --- SMART COLUMN MATCHING ---
            text_col = None
            for col in ['Resume_text', 'Resume', 'resume', 'resume_text', 'text', 'Text']:
                if col in df.columns:
                    text_col = col
                    break
            
            cat_col = None
            for col in ['Category', 'category', 'Label', 'label', 'class', 'Class']:
                if col in df.columns:
                    cat_col = col
                    break

            if text_col is None or cat_col is None:
                text_col = df.columns[0]
                cat_col = df.columns[1]
            # ------------------------------
            
            X = df[text_col].apply(clean_text)
            y = df[cat_col]
            
            live_pipeline = Pipeline([
                ('vectorizer', TfidfVectorizer(stop_words='english', max_features=5000)),
                ('classifier', LogisticRegression(max_iter=1000))
            ])
            live_pipeline.fit(X, y)
            return live_pipeline
        except Exception as e:
            st.error(f"Live engine compilation failed: {e}")
            return None
    return None

pipeline = load_saved_pipeline()

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📤 Upload Document")
    uploaded_file = st.file_uploader("Accepts PDF, DOCX, and TXT formats", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    with st.spinner("Processing document contents..."):
        if uploaded_file.type == "application/pdf":
            raw_resume_text = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            raw_resume_text = extract_text_from_docx(uploaded_file)
        elif uploaded_file.type == "text/plain":
            raw_resume_text = extract_text_from_txt(uploaded_file)
        else:
            st.error("Unsupported file format.")
            raw_resume_text = None

    if raw_resume_text and not raw_resume_text.startswith("Error"):
        cleaned_resume_text = clean_text(raw_resume_text)
        extracted_skills = extract_skills(raw_resume_text)
        found_artifacts = extract_iocs(raw_resume_text)

        with col1:
            st.subheader("🎯 Classification Profile")
            if pipeline is not None:
                prediction = pipeline.predict([cleaned_resume_text])
                st.success(f"**Predicted Job Role:** {prediction[0].upper()}")
            else:
                st.error("❌ Machine Learning Engine completely offline.")

            st.subheader("🛠️ Professional Technical Skills")
            if extracted_skills:
                st.write(", ".join([f"`{skill}`" for skill in extracted_skills]))
            else:
                st.info("No standardized keywords matched the predefined skills criteria matrix.")

            st.subheader("📝 Raw Text Snippet")
            st.text_area("Parsed Content View (First 1500 chars)", raw_resume_text[:1500] + "\n...", height=250)

        with col2:
            st.subheader("🛡️ Extracted Forensic IOCs")
            st.caption("Identified Indicators of Compromise listed inside candidate project summaries or certifications.")

            has_data = False
            for category, values in found_artifacts.items():
                if values:
                    has_data = True
                    st.success(f"🟢 {category} Found ({len(values)})")
                    st.json(values)

            if not has_data:
                st.info("Clear: No structural IP Addresses, structural Hashing strings, or external URLs caught inside this resume text profile.")
    elif raw_resume_text and raw_resume_text.startswith("Error"):
        st.error(raw_resume_text)
