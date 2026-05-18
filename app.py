"""
Ask My PDF Bot - Student Friendly RAG Chatbot

Features included:
1. Upload PDF and Word files
2. Extract document text page-wise
3. Split text into small chunks
4. Convert chunks into embeddings
5. Store/search embeddings using FAISS
6. Answer questions using only uploaded documents
7. Show source citations: file name + page number
8. Maintain chat history
9. Show CPU/RAM usage
10. Optional Gemini AI answer generation
11. Optional voice input and text-to-speech
"""

import os
from typing import List, Dict

from PyPDF2 import PdfReader
import faiss
import numpy as np
import psutil
import streamlit as st
from docx import Document
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer

# Optional libraries for AI answer and voice
try:
    import google.generativeai as genai
except Exception:
    genai = None

try:
    import speech_recognition as sr
    import pyttsx3
except Exception:
    sr = None
    pyttsx3 = None


# -----------------------------
# Basic settings
# -----------------------------
load_dotenv()
st.set_page_config(page_title="Ask My PDF Bot", page_icon="📄", layout="wide")

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4


# -----------------------------
# Helper functions
# -----------------------------


def extract_text_from_pdf(file) -> List[Dict]:
    """Extracts text from each PDF page."""
    pages = []
    file.seek(0)
    reader = PdfReader(file)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({
                "file_name": file.name,
                "page_number": page_number,
                "text": text
            })
    return pages


def extract_text_from_docx(file) -> List[Dict]:
    """Extracts text from Word document. Page number is shown as 1 because DOCX has no fixed pages."""
    document = Document(file)
    text = "\n".join([para.text for para in document.paragraphs if para.text.strip()])
    if text.strip():
        return [{"file_name": file.name, "page_number": 1, "text": text}]
    return []


def split_text_into_chunks(pages: List[Dict]) -> List[Dict]:
    """Splits long text into smaller overlapping chunks."""
    chunks = []

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]

            chunks.append({
                "file_name": page["file_name"],
                "page_number": page["page_number"],
                "text": chunk_text
            })

            start = end - CHUNK_OVERLAP

    return chunks


def build_faiss_index(chunks: List[Dict]):
    """Creates FAISS vector index from document chunks."""
    texts = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    embeddings = tfidf_matrix.toarray().astype("float32")

    # Normalize vectors so FAISS can use cosine similarity style search
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index, vectorizer


def search_relevant_chunks(question: str, index, vectorizer, chunks: List[Dict]) -> List[Dict]:
    """Finds document chunks that are most related to the user's question."""
    question_tfidf = vectorizer.transform([question]).toarray().astype("float32")
    faiss.normalize_L2(question_tfidf)

    scores, positions = index.search(question_tfidf, TOP_K)

    results = []
    for score, pos in zip(scores[0], positions[0]):
        if pos != -1:
            result = chunks[pos].copy()
            result["score"] = float(score)
            results.append(result)

    return results


def create_context(relevant_chunks: List[Dict]) -> str:
    """Combines retrieved chunks into one context for the AI model."""
    context_parts = []
    for i, chunk in enumerate(relevant_chunks, start=1):
        context_parts.append(
            f"Source {i}: {chunk['file_name']} - Page {chunk['page_number']}\n{chunk['text']}"
        )
    return "\n\n".join(context_parts)


def answer_with_gemini(question: str, relevant_chunks: List[Dict]) -> str:
    """Generates answer using Gemini. It is strictly instructed to answer only from context."""
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or genai is None:
        return answer_without_api(relevant_chunks)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    context = create_context(relevant_chunks)

    prompt = f"""
You are Ask My PDF Bot.
Answer the question ONLY using the given document context.
If the answer is not present in the context, say:
"I could not find this information in the uploaded documents."

Document Context:
{context}

Question: {question}

Give a clear student-friendly answer.
"""

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as error:
        return f"Gemini answer failed, so showing document-based result instead.\n\n{answer_without_api(relevant_chunks)}\n\nError: {error}"


def answer_without_api(relevant_chunks: List[Dict]) -> str:
    """Fallback answer when Gemini API key is not provided."""
    if not relevant_chunks:
        return "I could not find this information in the uploaded documents."

    answer = "I found these relevant points in your uploaded documents:\n\n"
    for i, chunk in enumerate(relevant_chunks, start=1):
        short_text = chunk["text"].replace("\n", " ")[:700]
        answer += f"{i}. {short_text}...\n\n"

    return answer


def show_citations(relevant_chunks: List[Dict]):
    """Displays source file and page number."""
    st.markdown("### 📌 Sources / Citations")
    shown = set()

    for chunk in relevant_chunks:
        source = (chunk["file_name"], chunk["page_number"])
        if source not in shown:
            st.write(f"- **{chunk['file_name']}**, Page **{chunk['page_number']}**")
            shown.add(source)


def speak_text(text: str):
    """Reads answer aloud using pyttsx3."""
    if pyttsx3 is None:
        st.warning("Text-to-speech library is not installed properly.")
        return

    engine = pyttsx3.init()
    engine.say(text[:1200])
    engine.runAndWait()


def listen_to_voice() -> str:
    """Takes voice input from microphone and converts it into text."""
    if sr is None:
        return ""

    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Listening... please speak your question.")
        audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)

    try:
        return recognizer.recognize_google(audio)
    except Exception:
        return ""


# -----------------------------
# Session storage
# -----------------------------
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------
# UI Design
# -----------------------------
st.title("📄 Ask My PDF Bot - RAG Chatbot")
st.write("Upload PDFs/Word files and ask questions. The bot answers only from uploaded documents with citations.")

with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or Word files",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if st.button("Process Documents"):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            all_pages = []
            with st.spinner("Reading and indexing documents..."):
                for file in uploaded_files:
                    if file.name.lower().endswith(".pdf"):
                        all_pages.extend(extract_text_from_pdf(file))
                    elif file.name.lower().endswith(".docx"):
                        all_pages.extend(extract_text_from_docx(file))

                st.session_state.chunks = split_text_into_chunks(all_pages)
                st.session_state.index, st.session_state.vectorizer = build_faiss_index(st.session_state.chunks)

            st.success(f"Processed {len(uploaded_files)} file(s) and created {len(st.session_state.chunks)} text chunks.")

    st.divider()
    st.header("📊 System Monitor")
    st.write(f"CPU Usage: {psutil.cpu_percent()}%")
    st.write(f"RAM Usage: {psutil.virtual_memory().percent}%")

    st.divider()
    st.header("🎤 Voice Options")
    st.caption("Voice is optional. Use text chat if microphone setup causes errors.")
    use_voice = st.checkbox("Use voice input")
    read_aloud = st.checkbox("Read answer aloud")


# Show chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Voice question button
voice_question = ""
if 'use_voice' in locals() and use_voice:
    if st.button("🎙️ Ask using microphone"):
        voice_question = listen_to_voice()
        if voice_question:
            st.success(f"You asked: {voice_question}")
        else:
            st.warning("Could not understand voice. Please type your question.")

# Text question input
text_question = st.chat_input("Ask a question about your uploaded documents...")
question = voice_question or text_question

if question:
    if st.session_state.index is None:
        st.warning("Please upload and process documents first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and preparing answer..."):
                relevant_chunks = search_relevant_chunks(
                    question,
                    st.session_state.index,
                    st.session_state.vectorizer,
                    st.session_state.chunks,
                )
                answer = answer_with_gemini(question, relevant_chunks)

            st.write(answer)
            show_citations(relevant_chunks)

            if 'read_aloud' in locals() and read_aloud:
                speak_text(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
