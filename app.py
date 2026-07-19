import streamlit as st
import pandas as pd
import pickle
import os
import re

# Safely handle document parser imports to avoid crash triggers
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import docx
except ImportError:
    docx = None

# ==========================================
# 1. FIXED TEXT CLEANING & SKILL EXTRACTION
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)     # remove urls
    text = re.sub(r"\S+@\S+", " ", text)     # remove emails
    text = re.sub(r"[^a-zA-Z ]", " ", text)  # keep only alphabets
    text = re.sub(r"\s+", " ", text)         # remove extra spaces
    return text.strip()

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
        # \b word boundaries prevent matching 'c' or 'r' inside words like 'contact' or 'brown'
        pattern = r'\b' + re.escape(skill.lower()) + r'\b'
        if re.search(pattern, text_lower):
            extracted.append(skill)
    return sorted(list(set(extracted)))

# ==========================================
# 2. DOCUMENT PARSERS
# ==========================================
def parse_file_content(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        if pdfplumber is None:
            return "Error: pdfplumber package missing on server."
        text = ""
        try:
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        except Exception as e:
            return f"Error reading PDF: {str(e)}"
            
    elif uploaded_file.name.lower().endswith(".docx"):
        if docx is None:
            return "Error: python-docx package missing on server."
        try:
            doc = docx.Document(uploaded_file)
            return "\n".join([para.text for para in doc.paragraphs])
        except Exception as e:
            return f"Error reading DOCX: {str(e)}"
    else:
        return "Error: Unsupported file format."

# ==========================================
# 3. BACKUP IN-MEMORY TRAINING ENGINE
# ==========================================
@st.cache_resource
def load_or_train_pipeline():
    # Attempt 1: Load pre-built pipeline
    if os.path.exists('resume_pipeline.pkl'):
        try:
            with open('resume_pipeline.pkl', 'rb') as f:
                return pickle.load(f), "Loaded existing 'resume_pipeline.pkl'"
        except Exception:
            pass

    # Attempt 2: Fallback to training automatically from dataset csv
    if os.path.exists('dataset (2).csv'):
        try:
            from sklearn.pipeline import Pipeline
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            
            df = pd.read_csv("dataset (2).csv")
            df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
            df["text"] = df["text"].apply(clean_text)
            
            label_counts = df["label"].value_counts()
            valid_labels = label_counts[label_counts >= 2].index
            df = df[df["label"].isin(valid_labels)]
            
            pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=15000, ngram_range=(1,2))),
                ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))
            ])
            pipeline.fit(df["text"], df["label"])
            return pipeline, "Trained live in-memory using 'dataset (2).csv'"
        except Exception as e:
            return None, f"Fallback dataset training failed: {str(e)}"
            
    return None, "No pipeline file or dataset CSV discovered in current path."

# ==========================================
# 4. STREAMLIT CONFIGURATION (Mobile Centered)
# ==========================================
st.set_page_config(page_title="AI Resume Intelligence Hub", layout="centered")

st.title("💼 RoleRadar AI: Automated Resume Classification and Technical Skill Mapping Using NLP")
st.markdown("Instantly classify independent profiles, extract matching skills, and run batch reports.")
st.markdown("---")

pipeline, pipeline_status = load_or_train_pipeline()

# Layout Mode Selection Switch
app_mode = st.radio("🛠️ Select Analysis Mode:", ["👤 Single Scan", "🗂️ Batch Folder Processing"], horizontal=True)

# ------------------------------------------
# MODE A: SINGLE RESUME SCAN
# ------------------------------------------
if app_mode == "👤 Single Scan":
    st.subheader("📤 Upload Document")
    uploaded_file = st.file_uploader("Drop a PDF or DOCX format profile below", type=["pdf", "docx"], key="single")

    if uploaded_file is not None:
        with st.spinner("⚡ Processing document contents..."):
            raw_resume_text = parse_file_content(uploaded_file)

        if raw_resume_text and not raw_resume_text.startswith("Error"):
            cleaned_resume_text = clean_text(raw_resume_text)
            extracted_skills = extract_skills(raw_resume_text)

            st.markdown("---")
            st.subheader("🎯 Predicted Job Domain")
            if pipeline is not None:
                prediction = pipeline.predict([cleaned_resume_text])
                st.success(f"🤖 **Predicted Role:** {prediction[0].upper()}")
            else:
                st.error(f"⚠️ Prediction Engine Offline: {pipeline_status}")

            st.subheader("🛠️ Professional Technical Skills")
            if extracted_skills:
                # Displays clean modern tag strings
                st.write(", ".join([f"`{skill}`" for skill in extracted_skills]))
            else:
                st.info("ℹ️ No standardized system keywords identified inside this file context.")

            with st.expander("📝 View Parsed Text Snippet"):
                st.text_area("Content View (First 1500 characters)", raw_resume_text[:1500] + "\n...", height=200)
        elif raw_resume_text and raw_resume_text.startswith("Error"):
            st.error(raw_resume_text)

# ------------------------------------------
# MODE B: BATCH FOLDER PROCESSING
# ------------------------------------------
else:
    st.subheader("📂 Batch Process Multiple Resumes")
    st.markdown("Select and upload multiple files at once to generate an aggregate predictive report matrix.")
    
    uploaded_files = st.file_uploader("Upload resumes together", type=["pdf", "docx"], accept_multiple_files=True, key="batch")

    if uploaded_files:
        st.write(f"### 📋 Total Files Queued: {len(uploaded_files)}")
        results = []
        
        with st.spinner("⚙️ Analyzing files in parallel batch..."):
            for file in uploaded_files:
                raw_text = parse_file_content(file)
                
                if raw_text and not raw_text.startswith("Error"):
                    cleaned_text = clean_text(raw_text)
                    skills = extract_skills(raw_text)
                    
                    if pipeline is not None:
                        pred = pipeline.predict([cleaned_text])[0].upper()
                    else:
                        pred = "OFFLINE"
                        
                    results.append({
                        "📄 File Name": file.name,
                        "🎯 Predicted Job Role": pred,
                        "🛠️ Skills Found": ", ".join(skills) if skills else "None"
                    })
                else:
                    results.append({
                        "📄 File Name": file.name,
                        "🎯 Predicted Job Role": "ERROR READING CONTENT",
                        "🛠️ Skills Found": "N/A"
                    })
        
        st.markdown("---")
        st.subheader("📊 Folder Analysis Matrix")
        df_results = pd.DataFrame(results)
        st.dataframe(df_results, use_container_width=True)
        
        # Download Dataframe summary report
        csv_data = df_results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Results CSV Report",
            data=csv_data,
            file_name="resume_batch_predictions.csv",
            mime="text/csv"
        )
