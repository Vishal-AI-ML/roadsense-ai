from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import uvicorn
from utils import load_pdf_text, chunk_text, build_faiss_index, query_with_context, summarize_text
import tempfile

app = FastAPI(title="RoadSense AI API")

@app.post("/query")
async def query_pdf(question: str = Form(...), pdf: UploadFile = File(...)):
    # Save PDF temporarily
    suffix = "." + pdf.filename.split(".")[-1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        content = await pdf.read()
        f.write(content)
        tmp_path = f.name

    raw_text = load_pdf_text(tmp_path)
    chunks = chunk_text(raw_text, chunk_size=1000, overlap=200)
    index, docs = build_faiss_index(chunks)
    answer, used_context = query_with_context(question, index, docs, top_k=4)

    return JSONResponse(
        content={
            "question": question,
            "answer": answer,
            "retrieved_context": used_context,
        }
    )

@app.post("/summarize")
async def summarize(pdf: UploadFile = File(...)):
    suffix = "." + pdf.filename.split(".")[-1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        content = await pdf.read()
        f.write(content)
        tmp_path = f.name

    raw_text = load_pdf_text(tmp_path)
    summary = summarize_text(raw_text)
    return JSONResponse(content={"summary": summary})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
