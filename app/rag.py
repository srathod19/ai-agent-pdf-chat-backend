from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
class RAGStore:
    def __init__(self):
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.index = None
        self.docs = []
    def ingest_texts(self, texts: List[str]):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = []
        for t in texts:
            chunks.extend(splitter.split_text(t))
        self.docs = chunks
        embeddings = self.embedder.encode(chunks, convert_to_numpy=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))
    def query(self, q: str, k: int = 3):
        q_emb = self.embedder.encode([q], convert_to_numpy=True)
        D, I = self.index.search(q_emb, k)
        return [self.docs[i] for i in I[0]]