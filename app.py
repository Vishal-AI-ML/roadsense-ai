import streamlit as st
import os
from utils import load_pdfs_from_folder, build_index, query_with_context

st.set_page_config(page_title="RoadSense AI", page_icon="🤖")
st.title("RoadSense AI — Document QA Assistant")
st.markdown("Upload PDFs and ask questions. Answers are generated using a lightweight model.")

# ---- Load documents ----
st.header("📄 Load Documents")
docs = load_pdfs_from_folder("sample_docs")

if len(docs) == 0:
    st.warning("No valid text found in PDFs. Please upload PDFs with extractable text.")
else:
    st.success(f"Loaded {len(docs)} PDF(s).")
    for d in docs:
        st.write(f"- {d['title']}")

    # ---- Build vector index ----
    try:
        vectorizer, matrix = build_index(docs)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # ---- Ask questions ----
    st.header("❓ Ask a Question")
    question = st.text_input("Enter your question here:")

    if question:
        with st.spinner("🔎 Retrieving context and generating answer..."):
            answer, used_context = query_with_context(question, vectorizer, docs, matrix, top_k=3)
        st.header("🧠 Answer")
        st.write(answer)

        with st.expander("📚 Context used"):
            st.write(used_context[:5000] + ("..." if len(used_context) > 5000 else ""))
