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
from typing import Annotated, Literal
from langchain_core.messages import BaseMessage
from pydantic import BaseModel
from backend.llm.llm_model import LLMModel
import requests
from pydantic import BaseModel
from typing import Any
import os
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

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

class ValidationResult(BaseModel):
  validation_passed: Literal["yes", "no"]

class RelevantDocsState(TypedDict):
  messages: Annotated[list[BaseMessage], add_messages]
  query: str
  relevant_docs: list[str]
  api_calls: list[RelevantAPICall]
  api_results: list[APIResult]
  retry_count: int
  validation_passed: bool

class RelevantDocsAgent:

  @tool
  def extract_relevant_docs(query: str) -> list[str]:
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

  @tool
  def search_locationiq_docs(query: str) -> list[str]:
    """
    Searches for LocationIQ API documentation using Tavily search when local docs are insufficient.
    Args:
      query: str - The search query for LocationIQ API documentation
    Returns:
      list[str]: List of relevant LocationIQ API documentation snippets from web search
    """
    try:
      search = TavilySearch(max_results=5)
      search_query = f"LocationIQ API {query} documentation endpoint parameters"
      results = search.invoke(search_query)
      
      # Extract content from search results
      docs_content = []
      for result in results['results']:
        if 'content' in result:
          docs_content.append(result['content'])
        elif 'snippet' in result:
          docs_content.append(result['snippet'])
      
      print(f"Tavily search results: {results}")
      
      print(f"Tavily search found {len(docs_content)} relevant documentation snippets")
      return {"relevant_docs": docs_content}
    except Exception as e:
      print(f"Tavily search failed: {e}")
      return {"relevant_docs": []}

  def extract_api_calls(self, state: RelevantDocsState) -> list[RelevantAPICall]:
    """
    Extracts the list of locationIQ api calls from the documents.
    Args:
      state: RelevantDocsState - The current state of the agent
    Returns:
      list[RelevantAPICall]: List of api calls
    """

    # Check if we have sufficient local docs, if not, try Tavily search
    local_docs = state["relevant_docs"]
    if len(local_docs) == 0 or all(len(doc.strip()) < 50 for doc in local_docs):
      print("Local docs insufficient, searching with Tavily...")
      tavily_results = self.search_locationiq_docs(state['query'])
      web_docs = tavily_results.get("relevant_docs", [])
      all_docs = local_docs + web_docs
    else:
      all_docs = local_docs

    structured_llm = LLMModel.llm.with_structured_output(RelevantAPICallsList)
    docs_text = "\n\n".join(all_docs)
    system_prompt = """
    You are an assistant that extracts clean and valid API call details from documentation snippets.

    Your task:
    - Read the retrieved LocationIQ API documentation.
    - Identify the validAPI endpoint (URL).
    - Extract required query parameters as a dictionary where keys are parameter names and values are example values. If no such parameters are found, return an empty dictionary.
    - If the snippet contains an example request, include it.
    - Output the result as a structured JSON with api_calls field containing list of RelevantAPICall.
    - If no such api calls are found, return an empty list. If multiple api calls are found, return all of them.
    - Do not make up any api calls endpoints or query parameters. If you are not sure, retry at least 3 times.
    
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
    return {"api_calls": result.api_calls, "relevant_docs": all_docs}
  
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

  def validate_api_results(self, state: RelevantDocsState) -> dict:
    """
    Validates API results and determines if retry is needed.
    Args:
      state: RelevantDocsState - The current state of the agent
    Returns:
      dict: Updated state with validation result and retry decision
    """
    api_results = state["api_results"]
    retry_count = state.get("retry_count", 0)
    
    # Check if any API calls resulted in errors
    has_errors = False
    error_details = []
    
    for api_result in api_results:
      if isinstance(api_result.result, dict) and "error" in api_result.result:
        has_errors = True
        error_details.append(f"{api_result.api_name}: {api_result.result['error']}")
    
    # If there are errors and we haven't exceeded retry limit, try again
    if has_errors and retry_count < 3:
      print(f"API validation failed (attempt {retry_count + 1}/3). Errors: {error_details}")
      print("Retrying with improved API call extraction...")
      
      # First, try to get better documentation using Tavily search
      print("Searching for better LocationIQ documentation using Tavily...")
      tavily_results = self.search_locationiq_docs(state['query'])
      web_docs = tavily_results.get("relevant_docs", [])
      
      # Combine local docs with web docs for better coverage
      all_docs = state["relevant_docs"] + web_docs
      
      # Use LLM to analyze errors and improve API call extraction
      structured_llm = LLMModel.llm.with_structured_output(RelevantAPICallsList)
      docs_text = "\n\n".join(all_docs)
      
      system_prompt = """
      You are an assistant that extracts clean and valid API call details from documentation snippets.
      The previous API calls resulted in errors. You need to fix the API call parameters.

      Your task:
      - Read the retrieved LocationIQ API documentation carefully (including both local and web-sourced docs).
      - Analyze the previous errors and identify what went wrong.
      - Extract the correct API endpoint (URL) and required parameters.
      - Pay special attention to parameter names, values, and URL structure.
      - Ensure all required parameters are included with correct values.
      - If the snippet contains an example request, use it as a reference.
      - Output the result as a structured JSON with api_calls field containing list of RelevantAPICall.
      - If no such api calls are found, return an empty list.
      
      Common issues to check:
      - Wrong parameter names (e.g., 'q' vs 'query')
      - Missing required parameters
      - Incorrect URL structure
      - Wrong HTTP method
      
      For required_params, use a dictionary format like:
      {
          "q": "example search query",
          "format": "json",
          "key": "YOUR_API_KEY"
      }
      """
      
      # Include error details in the prompt
      error_text = "\n".join(error_details)
      
      result = structured_llm.invoke([
          SystemMessage(content=system_prompt),
          HumanMessage(content=f"Query: {state['query']}\n\nPrevious Errors:\n{error_text}\n\nDocs:\n{docs_text}")
      ])
      
      return {
          "api_calls": result.api_calls,
          "retry_count": retry_count + 1,
          "validation_passed": False,
          "relevant_docs": all_docs  # Update docs with web-sourced content
      }
    else:
      if has_errors:
        print(f"API validation failed after {retry_count} attempts. Final errors: {error_details}")
      else:
        print("API validation passed successfully!")
      
      return {
          "validation_passed": True,
          "retry_count": retry_count
      }

  def validate_api_calls(self, state: RelevantDocsState) -> dict:
    """
    Validates API calls and determines if they are well grounded in the documentation. Answers only yes or no.
    Args:
      state: RelevantDocsState - The current state of the agent
    Returns:
      dict: Updated state with validation result and retry decision
    """
    retry_count = state.get("retry_count", 0)
    api_calls = state["api_calls"]
    system_prompt = """
    You are responsible for validating the API calls. Look at the API calls and the documentation and determine if the API calls are well grounded in the documentation.
    Respond with only yes or no.
    """
    structured_llm = LLMModel.llm.with_structured_output(ValidationResult)
    result = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"API calls: {api_calls}\n\nDocumentation: {state['relevant_docs']}")
    ])

    return {"validation_passed": result.validation_passed == "yes", "retry_count": retry_count + 1}
  
  def __init__(self):
    system_prompt = SystemMessage(content="""
    You are an expert assistant that helps user in location intelligence questions.
    You have access to two tools:
    1. `extract_relevant_docs` - retrieves documentation snippets from a local vector database
    2. `search_locationiq_docs` - searches for LocationIQ API documentation using web search when local docs are insufficient                    

    Your task:
    - Analyze the user's query carefully.
    - Determine the intent (e.g., address, coordinates, nearby places, autocomplete, etc.).
    - Breakdown the query into smaller sub-queries if necessary. For example, for nearby type query, first find the coordinates of the location and then call the nearby places api.
    - First try `extract_relevant_docs` with the query to retrieve relevant LocationIQ API documentation snippets from local database.
    - From the retrieved docs, extract the API endpoints, required parameters, and example usage if available.
    - If multiple APIs could apply, return all of them.
    """)
    tools = [self.extract_relevant_docs, self.search_locationiq_docs]
    self.tool_node = ToolNode(tools)
    self.reactive_agent = ReactiveAgent(tools, system_prompt).reactive_agent
    self.graph = self.initialize_graph()

  def initialize_graph(self):
    graph = StateGraph(RelevantDocsState)
    graph.add_node("llm", self.reactive_agent)
    graph.add_node("tools", self.tool_node)
    graph.add_node("extract_api_calls", self.extract_api_calls)
    graph.add_node("validate_api_calls", self.validate_api_calls)
    graph.add_node("call_api", self.call_api)
    graph.add_node("validate_api_results", self.validate_api_results)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", self.should_continue_with_tools, {
      "tools": "tools",
      "extract_api_calls": "extract_api_calls"
    })
    graph.add_edge("tools", "llm")
    graph.add_edge("extract_api_calls", "validate_api_calls")
    graph.add_conditional_edges("validate_api_calls", self.should_retry_or_end, {
      "retry": "extract_api_calls",
      "end": END
    })
    # graph.add_edge("validate_api_calls", "call_api")
    # graph.add_edge("call_api", "validate_api_results")
    # graph.add_conditional_edges("validate_api_results", self.should_retry_or_end, {
    #   "retry": "extract_api_calls",
    #   "end": END
    # })
    
    return graph.compile()
  
  def should_continue_with_tools(self, state: RelevantDocsState) -> str:
    """Determine whether to continue to tools or extract api calls"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
      return "tools"
    else:
      return "extract_api_calls"
  
  def should_retry_or_end(self, state: RelevantDocsState) -> str:
    """Determine whether to retry API call extraction or end the process"""
    # Check if validation passed or if we've exceeded retry limit
    validation_passed = state.get("validation_passed", False)
    retry_count = state.get("retry_count", 0)
    
    if validation_passed or retry_count >= 3:
      return "end"
    else:
      return "retry"
  
  def visualize_graph(self):
    self.graph.get_graph().draw_mermaid_png(output_file_path="backend/agents/relevant_docs_agent.png")

  def run(self, query: str):
    # Initialize state with proper message format
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "relevant_docs": [],
        "retry_count": 0
    }
    return self.graph.invoke(initial_state)

if __name__ == "__main__":
    agent = RelevantDocsAgent()
    # agent.visualize_graph()
    result = agent.run("What shopping malls are near gulberg lahore?")
    print(result["api_results"])
