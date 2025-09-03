from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

load_dotenv()

class LLMModel:

  LLM_MODEL = "llama-3.3-70b-versatile"
  llm = ChatGroq(model=LLM_MODEL, api_key=os.getenv("GROQ_API_KEY"))


if __name__ == "__main__":
  # Test model invocation
  llm = LLMModel()
  print(llm.llm.invoke("Hello, how are you?"))
  