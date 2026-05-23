import os
import pickle
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pypdf import PdfReader
from docx import Document

UPLOAD_FOLDER = "uploads"

all_docs = []

# -----------------------------
# READ FILES
# -----------------------------
for file in os.listdir(UPLOAD_FOLDER):

    path = os.path.join(
        UPLOAD_FOLDER,
        file
    )

    text = ""

    # PDF
    if file.endswith(".pdf"):

        reader = PdfReader(path)

        for page in reader.pages:
            text += page.extract_text() + "\n"

    # DOCX
    elif file.endswith(".docx"):

        doc = Document(path)

        for para in doc.paragraphs:
            text += para.text + "\n"

    # TXT
    elif file.endswith(".txt"):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

    # Store document
    if text.strip():

        all_docs.append({
            "source": file,
            "text": text
        })

# -----------------------------
# CHUNKING
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = []

for doc in all_docs:

    split_texts = splitter.split_text(
        doc["text"]
    )

    for chunk in split_texts:

        chunks.append({
            "source": doc["source"],
            "content": chunk
        })

print(f"Total chunks: {len(chunks)}")

# -----------------------------
# EMBEDDINGS
# -----------------------------
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

texts = [
    chunk["content"]
    for chunk in chunks
]

embeddings = model.encode(texts)

embeddings = np.array(
    embeddings
).astype("float32")

# -----------------------------
# FAISS
# -----------------------------
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# Create vectorstore folder
os.makedirs(
    "vectorstore",
    exist_ok=True
)

# Save FAISS index
faiss.write_index(
    index,
    "vectorstore/faiss_index.bin"
)

# Save chunk metadata
with open(
    "vectorstore/docs.pkl",
    "wb"
) as f:

    pickle.dump(chunks, f)

print("✅ Vector store created!")