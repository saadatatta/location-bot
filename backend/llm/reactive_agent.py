from langgraph.prebuilt import create_react_agent
from .llm_model import LLMModel
from langchain_core.tools import Tool

class ReactiveAgent:
  def __init__(self, tools: list[Tool], system_prompt: str):
    self.reactive_agent = create_react_agent(LLMModel.llm, tools=tools, prompt=system_prompt)
