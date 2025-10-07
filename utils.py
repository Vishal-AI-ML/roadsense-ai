import os
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from PyPDF2 import PdfReader

# ---- Global model configuration ----
GEN_MODEL = "google/flan-t5-small"  # lightweight model
_generator = None

# ---- Load model safely ----
def get_generator():
    """
    Returns a Hugging Face pipeline generator.
    Model downloads via your HF account login or HF_TOKEN env variable.
    """
    global _generator
    if _generator is None:
        print("⏳ Loading model... please wait (first time only)")
        _generator = pipeline(
            "text2text-generation",
            model=GEN_MODEL,
            tokenizer=GEN_MODEL,
            device=-1  # CPU
        )
        print("✅ Model loaded successfully!")
    return _generator

# ---- Load PDFs with non-empty text ----
def load_pdfs_from_folder(folder_path):
    """
    Scans a folder and extracts text from all PDFs.
    Skips PDFs with no extractable text.
    """
    docs = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            path = os.path.join(folder_path, filename)
            reader = PdfReader(path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text += page_text
            if text.strip():
                docs.append({"title": filename, "content": text})
            else:
                print(f"⚠️ PDF '{filename}' is empty or contains no extractable text.")
    return docs

# ---- Build TF-IDF index ----
def build_index(docs):
    contents = [d["content"] for d in docs if d["content"].strip()]
    if not contents:
        raise ValueError("No valid text found in PDFs to build the index.")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vectorizer.fit_transform(contents)
    return vectorizer, matrix

# ---- Retrieve relevant chunks ----
def retrieve_context(question, docs, vectorizer, matrix, top_k=3):
    q_vec = vectorizer.transform([question])
    scores = (matrix @ q_vec.T).toarray().ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]
    top_docs = [docs[i] for i in top_indices]
    context = "\n\n".join([d["content"][:2000] for d in top_docs])
    return context

# ---- Main Q&A logic ----
def query_with_context(question, vectorizer, docs, matrix, top_k=3):
    context = retrieve_context(question, docs, vectorizer, matrix, top_k)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    generator = get_generator()
    result = generator(prompt, max_length=300, num_return_sequences=1)
    answer = result[0]["generated_text"]
    return answer, context
