from .documents_embedder import DocumentsEmbedder
import chromadb
import uuid

class DocumentsIndexer:
  def __init__(self, documents_embedder: DocumentsEmbedder):
    self.documents_embedder = documents_embedder
    self.db_client = self.init_db_client()
    self.db_collection = self.init_db_collection()

  def init_db_client(self):
    return chromadb.Client()

  def init_db_collection(self):
    return self.db_client.get_or_create_collection(name = "location_qa_bot_documents")
  
  def index_documents(self):
    splitted_docs = self.documents_embedder.split_docs()
    documents = [doc.page_content for doc in splitted_docs]
    docs_ids = [str(uuid.uuid4()) for doc in splitted_docs]
    docs_metadata = [{"source": doc.metadata["source"]} for doc in splitted_docs]
    docs_embeddings = self.documents_embedder.embed_documents()

    self.db_collection.add(
      documents=documents,
      ids=docs_ids,
      metadatas=docs_metadata,
      embeddings=docs_embeddings
    )

  def query_documents(self, query_text: str, n_results: int = 5) -> list[dict]:
    query_embedding = self.documents_embedder.embedding_model.embed_query(query_text)
    return self.db_collection.query(
      query_embeddings=query_embedding,
      n_results=n_results,
      include=["documents", "metadatas"]
    )

    
    
