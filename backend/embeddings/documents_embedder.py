from langchain_community.document_loaders import TextLoader
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os

class DocumentsEmbedder:
  def __init__(self, docs_dir: str):
    self.docs_dir = docs_dir
    self.docs = self.load_docs()
    self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    self.init_embeddings_model()

  def init_embeddings_model(self):
    model_name = "sentence-transformers/all-mpnet-base-v2"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': False}
    self.embedding_model = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs, show_progress=True)
  
  def load_docs(self):
    docs = []
    for file in os.listdir(self.docs_dir):
      if file.endswith('.txt'):
        loader = TextLoader(os.path.join(self.docs_dir, file))
        docs.extend(loader.load())
    return docs
  
  def split_docs(self):
    if hasattr(self, '_splitted_docs'):
      return self._splitted_docs
    self._splitted_docs = self.text_splitter.split_documents(self.docs)
    return self._splitted_docs
  
  def embed_documents(self):
    splitted_docs = [doc.page_content for doc in self.split_docs()]
    return self.embedding_model.embed_documents(texts=splitted_docs)
