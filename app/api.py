from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from .rag import RAGStore
from .utils import pdf_to_text
from transformers import pipeline
import tempfile


app = FastAPI()
app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)


store = RAGStore()
model = pipeline("text-generation", model="distilgpt2")


@app.post('/upload')
async def upload(file: UploadFile = File(...)):
    suffix = file.filename.split('.')[-1].lower()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.'+suffix)
    content = await file.read()
    tmp.write(content)
    tmp.flush()


    if suffix == 'pdf':
        text = pdf_to_text(tmp.name)
    else:
        text = content.decode('utf-8')


    store.ingest_texts([text])
    return {"status": "ok", "chunks": len(store.docs)}


@app.get('/ask')
def ask(q: str):
    if store.index is None:
        return {"error": "Upload a document first"}


    context = store.query(q)
    prompt = f"Context:\n{context}\nQuestion: {q}\nAnswer:"
    out = model(prompt, max_length=150)
    return {"answer": out[0]['generated_text']}