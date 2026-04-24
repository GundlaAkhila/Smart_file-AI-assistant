import streamlit as st
import os
import time
import hashlib
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai
from dotenv import load_dotenv

# Load env
load_dotenv()

# =========================
# SESSION STATE
# =========================
if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("GOOGLE_API_KEY", "")

if "db" not in st.session_state:
    st.session_state.db = None

if "cache" not in st.session_state:
    st.session_state.cache = {}

# =========================
# API CONFIG
# =========================
def call_gemini(prompt):
    try:
        if not st.session_state.api_key:
            st.error("API key missing")
            return None

        genai.configure(api_key=st.session_state.api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        st.error(f"API Error: {e}")
        return None

# =========================
# EMBEDDINGS
# =========================
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# =========================
# UI
# =========================
st.title("📂 Smart File AI Assistant")

# Sidebar API key
with st.sidebar:
    st.header("⚙️ Configuration")

    api_key_input = st.text_input(
        "Enter your Google Gemini API Key",
        type="password",
        value=st.session_state.api_key
    )

    if api_key_input:
        st.session_state.api_key = api_key_input

        try:
            genai.configure(api_key=api_key_input)
            st.success("✅ API Key configured successfully")
        except Exception as e:
            st.error(f"❌ Invalid API Key: {str(e)}")
    else:
        st.warning("⚠️ Please enter API key to continue")
# =========================
# FILE UPLOAD
# =========================
uploaded_files = st.file_uploader("Upload files", type=["pdf", "txt"], accept_multiple_files=True)

if uploaded_files:
    docs = []

    for file in uploaded_files:
        path = os.path.join("data", file.name)
        os.makedirs("data", exist_ok=True)

        with open(path, "wb") as f:
            f.write(file.read())

        if file.name.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path)

        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = get_embeddings()

    st.session_state.db = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    st.success("Files processed successfully")

# =========================
# QUESTION ANSWER
# =========================
st.subheader("💬 Ask Questions")

query = st.text_input("Enter question")

if st.button("Search"):
    if query:
        if st.session_state.db is None:
            st.warning("Upload files first")
        else:
            results = st.session_state.db.similarity_search(query, k=3)

            if results:
                context = "\n".join([r.page_content for r in results])

                prompt = f"""
Answer using context only.

Context:
{context}

Question: {query}
"""

                answer = call_gemini(prompt)

                st.markdown("### Answer")
                st.write(answer)
            else:
                st.info("No results found")