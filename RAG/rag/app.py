import os
import pickle
import faiss
import numpy as np
import streamlit as st
import google.generativeai as genai

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# -----------------------------
# ENV
# -----------------------------
load_dotenv()

genai.configure(
    api_key=os.getenv("AIzaSyCcWiXjqlYVeXDkEapg_fb1s0yKrj12jtk")
)

llm = genai.GenerativeModel(
    "gemini-1.5-flash"
)

# -----------------------------
# UI
# -----------------------------
st.set_page_config(
    page_title="Enterprise RAG System",
    page_icon="🧠"
)

st.title("🧠 Enterprise Document Q&A")

# -----------------------------
# LOAD RESOURCES
# -----------------------------
@st.cache_resource
def load_resources():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    index = faiss.read_index(
        "vectorstore/faiss_index.bin"
    )

    with open(
        "vectorstore/docs.pkl",
        "rb"
    ) as f:

        docs = pickle.load(f)

    return model, index, docs

model, index, docs = load_resources()

# -----------------------------
# RETRIEVAL
# -----------------------------
def retrieve(question, top_k=3):

    q_embedding = model.encode([question])

    q_embedding = np.array(
        q_embedding
    ).astype("float32")

    distances, indices = index.search(
        q_embedding,
        top_k
    )

    results = []

    for idx in indices[0]:

        results.append(docs[idx])

    return results

# -----------------------------
# GENERATION
# -----------------------------
def generate_answer(question, retrieved_docs):

    context = "\n\n".join([
        doc["content"]
        for doc in retrieved_docs
    ])

    prompt = f"""
You are an enterprise AI assistant.

Answer ONLY from the provided context.

If answer is not available,
say:
"I could not find the answer in the documents."

Context:
{context}

Question:
{question}
"""

    response = llm.generate_content(
        prompt
    )

    return response.text

# -----------------------------
# CHAT
# -----------------------------
question = st.text_input(
    "💬 Ask a question"
)

if question:

    with st.spinner("Searching documents..."):

        retrieved_docs = retrieve(question)

        answer = generate_answer(
            question,
            retrieved_docs
        )

        st.subheader("📌 Answer")
        st.write(answer)

        st.subheader("📚 Sources")

        for doc in retrieved_docs:

            st.markdown(
                f"**Source:** {doc['source']}"
            )

            st.write(doc["content"])