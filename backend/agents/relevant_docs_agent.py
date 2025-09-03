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
import requests
from pydantic import BaseModel
from typing import Any
import os

class RelevantAPICall(BaseModel):
  api_name: str
  base_url: str
  endpoint: str
  method: str
  required_params: dict[str, str]
  example_call: str

class APIResult(BaseModel):
  api_name: str
  result: Any  # Accept any type (dict, list, etc.)

class APIResultsList(BaseModel):
  results: list[APIResult]

class RelevantAPICallsList(BaseModel):
  api_calls: list[RelevantAPICall]

class RelevantDocsState(TypedDict):
  messages: Annotated[list[BaseMessage], add_messages]
  query: str
  relevant_docs: list[str]
  api_calls: list[RelevantAPICall]
  api_results: list[APIResult]

class RelevantDocsAgent:

  @tool
  def extract_relevant_docs(query: str,) -> list[str]:
    """
    Extracts the list of most relevant documents from the documents indexer.
    Args:
      query: str - The search query
      state: RelevantDocsState - The current state of the agent (annotated with InjectedState)
    Returns:
      list[str]: List of most relevant documents which can be used to answer the query. If no such documents are found, return an empty list.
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

    structured_llm = LLMModel.llm.with_structured_output(RelevantAPICallsList)
    docs_text = "\n\n".join(state["relevant_docs"])
    system_prompt = """
    You are an assistant that extracts clean API call details from documentation snippets.

    Your task:
    - Read the retrieved LocationIQ API documentation.
    - Identify the API endpoint (URL).
    - Extract required query parameters as a dictionary where keys are parameter names and values are example values. If no such parameters are found, return an empty dictionary.
    - If the snippet contains an example request, include it.
    - Output the result as a structured JSON with api_calls field containing list of RelevantAPICall.
    - If no such api calls are found, return an empty list. If multiple api calls are found, return all of them.
    - Do not make up any api calls. If you are not sure, retry at least 3 times.
    
    For required_params, use a dictionary format like:
    {
        "q": "example search query",
        "format": "json",
        "key": "YOUR_API_KEY"
    }
    """
    result = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Query: {state['query']}\n\nDocs:\n{docs_text}")
    ])
    return {"api_calls": result.api_calls}
  
  def call_api(self, state: RelevantDocsState) -> dict:
    """
    Calls the API and returns the result.
    Args:
      state: RelevantDocsState - The current state of the agent
    Returns:
      dict: The result of the API call
    """
    
    api_calls = state["api_calls"]
    api_results = []
    
    for api_call in api_calls:
      try:
        # Build the URL with parameters
        params = api_call.required_params.copy()
        # Replace placeholder API key with actual key
        if 'key' in params and params['key'] == 'YOUR_API_KEY':
          params['key'] = os.getenv('LOCATIONIQ_API_KEY')
        
        # Make the API request
        url = f"{api_call.base_url}{api_call.endpoint}"
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        # Create API result
        api_result = APIResult(
          api_name=api_call.api_name,
          result=response.json()
        )
        api_results.append(api_result)
        
      except Exception as e:
        # Create error result
        api_result = APIResult(
          api_name=api_call.api_name,
          result={"error": str(e)}
        )
        api_results.append(api_result)
    
    return {"api_results": api_results}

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
    graph.add_node("call_api", self.call_api)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", self.should_continue_with_tools, {
      "tools": "tools",
      "extract_api_calls": "extract_api_calls"
    })
    graph.add_edge("tools", "llm")
    graph.add_edge("extract_api_calls", "call_api")
    graph.add_edge("call_api", END)
    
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
    result = agent.run("What shopping malls are near gulberg lahore?")
    print(result["api_results"])
