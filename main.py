from backend.embeddings.documents_embedder import DocumentsEmbedder
from backend.embeddings.documents_indexer import DocumentsIndexer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.v1.search import router as search_router

app = FastAPI(title="Location QA Bot", version="0.1.0", port=8000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"message": "Root router"}

def main():
    pass
    # print("Hello from location-qa-bot!")
    # documents_embedder = DocumentsEmbedder(docs_dir="./backend/scrapping/docs")
    # documents_indexer = DocumentsIndexer(documents_embedder)
    # # documents_indexer.index_documents() Documents are already indexed
    # print(documents_indexer.query_documents("What is the capital of France?"))
