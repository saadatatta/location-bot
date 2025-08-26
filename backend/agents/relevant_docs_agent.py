from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import InjectedState
from backend.llm.reactive_agent import ReactiveAgent
from typing_extensions import TypedDict
from backend.embeddings.documents_embedder import DocumentsEmbedder
from backend.embeddings.documents_indexer import DocumentsIndexer
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from typing import Annotated
from langchain_core.messages import BaseMessage
from pydantic import BaseModel
from backend.llm.llm_model import LLMModel

class RelevantAPICall(BaseModel):
  api_name: str
  base_url: str
  endpoint: str
  method: str
  required_params: list[str]
  example_call: str

class RelevantDocsState(TypedDict):
  messages: Annotated[list[BaseMessage], add_messages]
  query: str
  relevant_docs: list[str]
  api_calls: list[RelevantAPICall]

class RelevantDocsAgent:

  @tool
  def extract_relevant_docs(query: str,) -> list[str]:
    """
    Extracts the list of relevant documents from the documents indexer.
    Args:
      query: str - The search query
      state: RelevantDocsState - The current state of the agent (annotated with InjectedState)
    Returns:
      list[str]: List of relevant documents
    """
    documents_embedder = DocumentsEmbedder(docs_dir="./backend/scrapping/docs")
    documents_indexer = DocumentsIndexer(documents_embedder)
    print("Extracting relevant docs...")
    print(f"Query: {query}")
    relevant_docs = documents_indexer.query_documents(query)
    return {"relevant_docs": relevant_docs}

  def extract_api_calls(self, state: RelevantDocsState) -> list[RelevantAPICall]:
    """
    Extracts the list of locationIQ api calls from the documents.
    Args:
      state: RelevantDocsState - The current state of the agent
    Returns:
      list[RelevantAPICall]: List of api calls
    """

    structured_llm = LLMModel.llm.with_structured_output(RelevantAPICall)
    docs_text = "\n\n".join(state["relevant_docs"])
    system_prompt = """
    You are an assistant that extracts clean API call details from documentation snippets.

    Your task:
    - Read the retrieved LocationIQ API documentation.
    - Identify the API endpoint (URL).
    - List all required query parameters.
    - If the snippet contains an example request, include it.
    - Output the result as a structured JSON list of RelevantAPICall.
    """
    api_calls: list[RelevantAPICall] = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Query: {state['query']}\n\nDocs:\n{docs_text}")
    ])
    return {"api_calls": api_calls}


  def __init__(self):
    system_prompt = SystemMessage(content="""
    You are an expert assistant that helps decide which LocationIQ API should be used to answer user queries. 
    You have access to a tool called `extract_relevant_docs` that retrieves documentation snippets from a vector database.

    Your task:
    - Analyze the user's query carefully.
    - Determine the intent (e.g., address → coordinates, coordinates → address, nearby places, autocomplete, etc.).
    - Call `extract_relevant_docs` with the query to retrieve only the most relevant LocationIQ API documentation snippets.
    - From the retrieved docs, extract the API endpoints, required parameters, and example usage if available.
    - If multiple APIs could apply, choose the one that best matches the user's intent.

    Examples:
    - Query: "Where is Walton Lahore located?" → This is Forward Geocoding (address → coordinates).
    - Query: "What's at 40.748817,-73.985428?" → This is Reverse Geocoding (coordinates → address).
    - Query: "Find restaurants near Times Square" → This is Nearby Places API.
    - Query: "Suggest addresses starting with 'Time'" → This is Autocomplete API.

    Always return your reasoning along with the selected API docs.
    """)
    tools = [self.extract_relevant_docs]
    self.tool_node = ToolNode(tools)
    self.reactive_agent = ReactiveAgent(tools, system_prompt).reactive_agent
    self.graph = self.initialize_graph()

  def initialize_graph(self):
    graph = StateGraph(RelevantDocsState)
    graph.add_node("llm", self.reactive_agent)
    graph.add_node("tools", self.tool_node)
    graph.add_node("extract_api_calls", self.extract_api_calls)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", self.should_continue_with_tools, {
      "tools": "tools",
      "extract_api_calls": "extract_api_calls"
    })
    graph.add_edge("tools", "llm")
    graph.add_edge("extract_api_calls", END)
    
    return graph.compile()
  
  def should_continue_with_tools(self, state: RelevantDocsState) -> str:
    """Determine whether to continue to tools or extract api calls"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
      return "tools"
    else:
      return "extract_api_calls"
  
  def visualize_graph(self):
    self.graph.get_graph().draw_mermaid_png(output_file_path="backend/agents/relevant_docs_agent.png")

  def run(self, query: str):
    # Initialize state with proper message format
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "relevant_docs": []
    }
    return self.graph.invoke(initial_state)

if __name__ == "__main__":
    agent = RelevantDocsAgent()
    # agent.visualize_graph()
    result = agent.run("What is API for forward geocoding?")
    print(result["api_calls"])
