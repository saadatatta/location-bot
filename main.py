from backend.embeddings.documents_embedder import DocumentsEmbedder
from backend.embeddings.documents_indexer import DocumentsIndexer

def main():
    print("Hello from location-qa-bot!")
    documents_embedder = DocumentsEmbedder(docs_dir="./backend/scrapping/docs")
    documents_indexer = DocumentsIndexer(documents_embedder)
    # documents_indexer.index_documents() Documents are already indexed
    print(documents_indexer.query_documents("What is the capital of France?"))


if __name__ == "__main__":
    main()
